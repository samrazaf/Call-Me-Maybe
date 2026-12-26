"""Turn a user prompt into a validated function call with the LLM.

Two short constrained generations are used, to keep every model call fast:

1. The model sees all functions and writes ``{"name": "<function>"``, where
   only the defined function names are allowed.
2. The model sees only the chosen function and writes its parameters
   object, where every value is constrained by the parameter's JSON type.
"""

import json
import sys
from typing import Any

from llm_sdk import Small_LLM_Model

from .decoder import JsonDecoder
from .validator import FunctionCall, FunctionDefinition, ParameterDefinition
from .token_validator import TokenTable


RETURN_VALUES: dict[str, Any] = {
    "number": 0.0,
    "integer": 0,
    "boolean": False,
    "string": "",
    "object": {},
    "array": [],
    "null": None,
}


PARAMETER_EXAMPLES = (
    "Examples with other functions:\n"
    "fn_count_matches(text: string, pattern: string), request: How many "
    "uppercase letters are in 'Hello World'? -> "
    '{"text": "Hello World", "pattern": "[A-Z]"}\n'
    "fn_join_words(words: string, separator: string), request: Join "
    "'red green blue' with dashes -> "
    '{"words": "red green blue", "separator": "-"}'
)


def _clean(text: str) -> str:
    """Stop user text from being read as chat-control tokens.

    Args:
        text: Text to put inside the prompt.

    Returns:
        The text with "<|" sequences broken up.
    """
    return text.replace("<|", "< |")


def _signature(function: FunctionDefinition) -> str:
    """Describe a function on one line for the prompt.

    Args:
        function: Function to describe.

    Returns:
        A line such as ``fn_add(a: number, b: number): Add two numbers.``
    """
    parameters = ", ".join(
        f"{name}: {definition.type}"
        for name, definition in function.parameters.items()
    )
    return _clean(
        f"{function.name}({parameters}): {function.description}"
    )


def _new_prompt(system: str, user: str) -> str:
    """Build a chat prompt that ends where the assistant answer starts.

    The empty think block tells Qwen3 to answer without reasoning first.

    Args:
        system: Instructions for the model.
        user: The user request.

    Returns:
        The full prompt text.
    """
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{_clean(user)}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def select_function(
    prompt: str,
    functions: list[FunctionDefinition],
    model: Small_LLM_Model,
    table: TokenTable,
) -> FunctionDefinition:
    """Let the model pick the function, constrained to the defined names.

    Args:
        prompt: User request to interpret.
        functions: Function definitions available for selection.
        model: Model used to score tokens.
        table: Token texts and token groups.

    Returns:
        The selected function definition.
    """
    system = (
        "Turn the user request into a call to one of these functions:\n"
        + "\n".join(f"- {_signature(f)}" for f in functions)
        + "\nReply with JSON."
    )
    decoder = JsonDecoder(
        model=model,
        table=table,
        ids=model.encode(_new_prompt(system, prompt))[0].tolist(),
    )
    decoder.force('{"name": "')
    index = decoder.take_valid_token(
        [json.dumps(function.name)[1:] for function in functions]
    )
    return functions[index]


def _value(
    decoding: JsonDecoder,
    definition: ParameterDefinition,
    after: str,
    max_string_tokens: int,
) -> None:
    """Generate one parameter value, then the text that follows it.

    Args:
        decoding: Decoder positioned right after the parameter's colon.
        definition: Schema of the parameter.
        after: Text that must follow the value.
        max_string_tokens: Most tokens allowed in a string value.
    """
    choices = definition.enum or definition.values
    if choices:
        decoding.take_valid_token(
            [f" {json.dumps(c)}{after}" for c in choices])
    elif definition.type in {"number", "integer"}:
        decoding.number(after, integer=definition.type == "integer")
    elif definition.type == "string":
        decoding.string(after, max_string_tokens)
    elif definition.type == "boolean":
        decoding.take_valid_token([f" true{after}", f" false{after}"])
    else:
        empty = json.dumps(RETURN_VALUES[definition.type])
        decoding.force(f" {empty}{after}")


def generate_parameters(
    prompt: str,
    function: FunctionDefinition,
    model: Small_LLM_Model,
    table: TokenTable,
) -> dict[str, Any]:
    """Let the model write the parameters object under schema constraints.

    Keys, braces and separators come from the schema; the model writes the
    values. The generated text is then parsed as JSON.

    Args:
        prompt: User request to take the values from.
        function: Function whose parameters must be filled in.
        model: Model used to score tokens.
        table: Token texts and token groups.

    Returns:
        The parameter values, with numbers as floats.

    Raises:
        ValueError: If the generated text is not a JSON object.
    """
    system = (
        "Turn the user request into a call to this function:\n"
        f"{_signature(function)}\n"
        "Reply with the JSON arguments. Copy names, numbers and quoted "
        "text from the request exactly. When the request describes a "
        "value instead of giving it, write the actual value.\n"
        + PARAMETER_EXAMPLES
    )
    decoder = JsonDecoder(
        model=model,
        table=table,
        ids=model.encode(_new_prompt(system, prompt))[0].tolist(),
    )
    max_string_tokens = len(model.encode(prompt)[0]) + 8
    keys = [f"{json.dumps(name)}:" for name in function.parameters]
    if not keys:
        decoder.force("{}")
    else:
        decoder.force("{" + keys[0])
        definitions = list(function.parameters.values())
        for index, definition in enumerate(definitions):
            last = index == len(definitions) - 1
            after = "}" if last else f", {keys[index + 1]}"
            _value(decoder, definition, after, max_string_tokens)

    parameters = json.loads(decoder.text)
    if not isinstance(parameters, dict):
        raise ValueError("Generated parameters are not a JSON object")
    for name, definition in function.parameters.items():
        value = parameters.get(name)
        if definition.type == "number" and isinstance(value, int):
            parameters[name] = float(value)
    return parameters


def _validate_call(call: FunctionCall, function: FunctionDefinition) -> None:
    """Validate a function call's parameter keys, types, and allowed values.

    Args:
        call: Function call to validate.
        function: Definition specifying the required parameters and
            constraints.

    Raises:
        ValueError: If the call does not satisfy the function definition.
    """
    if set(call.parameters) != set(function.parameters):
        raise ValueError(f"Invalid parameter keys for {function.name!r}")
    for name, definition in function.parameters.items():
        value = call.parameters[name]
        valid = {
            "number": (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
            ),
            "integer": isinstance(value, int) and not isinstance(value, bool),
            "boolean": isinstance(value, bool),
            "string": isinstance(value, str),
            "object": isinstance(value, dict),
            "array": isinstance(value, list),
            "null": value is None,
        }[definition.type]
        if not valid:
            raise ValueError(
                f"Invalid {definition.type} value for parameter {name!r}"
            )
        choices = definition.enum or definition.values
        if choices and value not in choices:
            raise ValueError(f"Invalid enum value for parameter {name!r}")


def _valid_return(function: FunctionDefinition) -> dict[str, Any]:
    """Build a schema-valid call to a function with placeholder values.

    Args:
        function: Definition to call.

    Returns:
        A mapping with the function name and placeholder parameter values:
        the first allowed choice, or an empty value of the right type.
    """
    call = FunctionCall(
        name=function.name,
        parameters={
            name: (definition.enum or definition.values or [
                RETURN_VALUES[definition.type]
            ])[0]
            for name, definition in function.parameters.items()
        },
    )
    _validate_call(call, function)
    return call.model_dump()


def build_function(
    prompt: str,
    *,
    functions: list[FunctionDefinition],
    model: Small_LLM_Model,
    table: TokenTable,
) -> dict[str, Any]:
    """Build and validate a function call for a user prompt.

    Args:
        prompt: Non-empty user request to interpret.
        functions: Function definitions to choose from.
        model: Model used to score tokens.
        table: Token texts and token groups.

    Returns:
        A mapping with the selected function name and its parameters.

    Raises:
        ValueError: If the prompt is empty.
    """
    if not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    function = select_function(prompt, functions, model, table)
    try:
        call = FunctionCall(
            name=function.name,
            parameters=generate_parameters(prompt, function, model, table),
        )
        _validate_call(call, function)
    except ValueError as error:
        print(
            f"Could not generate parameters for {function.name!r}: {error}; "
            "using fallback values",
            file=sys.stderr,
            flush=True,
        )
        return _valid_return(function)
    return call.model_dump()
