"""Define and validate schemas for function definitions and calls."""

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError


JsonType = Literal[
    "string",
    "number",
    "integer",
    "boolean",
    "object",
    "array",
    "null",
]


class ParameterDefinition(BaseModel):
    """Schema for a single function parameter.

    Attributes:
        type: JSON type accepted for the parameter.
        enum: Optional enumerated choices.
        values: Optional alternate list of allowed values.
    """

    model_config = ConfigDict(extra="ignore")

    type: JsonType
    enum: list[Any] = Field(default_factory=list)
    values: list[Any] = Field(default_factory=list)


class FunctionDefinition(BaseModel):
    """Schema describing a callable function and its parameters.

    Attributes:
        name: Function name.
        description: Human-readable purpose of the function.
        parameters: Parameter schemas keyed by parameter name.
        returns: Optional schema for the function's return value.
    """

    model_config = ConfigDict(extra="ignore")

    name: str
    description: str
    parameters: dict[str, ParameterDefinition]
    returns: ParameterDefinition


class FunctionCall(BaseModel):
    """A selected function name together with its parameter values.

    Attributes:
        name: Name of the selected function.
        parameters: Values supplied for the function's parameters.
    """

    name: str
    parameters: dict[str, Any]


class PromptEntry(BaseModel):
    """One entry of the prompt input file.

    Attributes:
        prompt: Natural-language request to turn into a function call.
    """

    model_config = ConfigDict(extra="ignore")

    prompt: str


def load_prompts(data: Any) -> tuple[list[str], list[str]]:
    """Validate parsed prompt-file content and collect its prompts.

    Args:
        data: Parsed JSON content of the prompt input file.

    Returns:
        The valid prompts, and one warning message per skipped entry.

    Raises:
        ValueError: If the content is not a JSON array.
    """
    if not isinstance(data, list):
        raise ValueError(
            f"expected a JSON array of objects, got {type(data).__name__}"
        )
    prompts: list[str] = []
    warnings: list[str] = []
    for index, item in enumerate(data, start=1):
        try:
            prompts.append(PromptEntry.model_validate(item).prompt)
        except ValidationError:
            warnings.append(
                f"Skipping entry {index}: expected an object with a "
                "string \"prompt\" key"
            )
    return prompts, warnings


def validate_unique_function_names(
    functions: list[FunctionDefinition],
) -> None:
    """Reject function definitions that reuse a function name."""
    names: set[str] = set()
    for function in functions:
        if function.name in names:
            raise ValueError(f"Duplicate function name: {function.name!r}")
        names.add(function.name)


def load_function_definitions(
    functions_definition: str | Path,
) -> list[FunctionDefinition]:
    """Load and validate function definitions from a JSON file.

    Args:
        functions_definition: Path to the JSON file containing definitions.

    Returns:
        Validated function definitions from the file.

    Raises:
        ValueError: If the file is not a non-empty JSON array or reuses a
            function name.
    """
    with Path(functions_definition).open(encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, list) or not data:
        raise ValueError("expected a non-empty JSON array of functions")
    functions = [FunctionDefinition.model_validate(item) for item in data]
    validate_unique_function_names(functions)
    return functions
