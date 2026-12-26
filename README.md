*This project has been created as part of the 42 curriculum by samrazaf.*

# call me maybe

## Description

This project turns a natural-language request into a structured function call, using the small `Qwen/Qwen3-0.6B` model. It does not answer the question: it says which function to call and with which arguments.

```
"What is the sum of 2 and 3?"
  -> {"name": "fn_add_numbers", "parameters": {"a": 2.0, "b": 3.0}}
```

A small model often fails to write valid JSON from a prompt alone. The program therefore uses **constrained decoding**: at each generation step, only the tokens that keep the output valid can be chosen.

## Instructions

Requirements: Python 3.10 or later and [uv](https://docs.astral.sh/uv/). The model is downloaded from Hugging Face on first use.

```bash
uv sync
uv run python -m src
```

| Option | Default |
|---|---|
| `--functions_definition` | `data/input/functions_definition.json` |
| `--input` | `data/input/function_calling_tests.json` |
| `--output` | `data/output/function_calling_results.json` |

### Using the Makefile

```bash
make install
make run
```

| Rule | Action |
|---|---|
| `make install` | Install the dependencies with `uv sync` |
| `make run` | Run the program |
| `make debug` | Run the program in the Python debugger (`pdb`) |
| `make clean` | Remove `__pycache__`, `.mypy_cache`, `.pytest_cache` and `.pyc` files |
| `make lint` | Run `flake8` and `mypy` with the flags required by the subject |
| `make lint-strict` | Run `flake8` and `mypy --strict` |

The file paths used by `run` and `debug` can be changed with variables:

```bash
make run INPUT=data/input/other_tests.json OUTPUT=data/output/other_results.json
```

The variables are `FUNCTIONS`, `INPUT` and `OUTPUT`.

If `/goinfre` exists, the Makefile puts the uv cache, the Hugging Face models and the temporary files in `/goinfre/$USER`, to save space in the home directory. These settings only apply to commands run through `make`.

## Example usage

```bash
uv run python -m src \
  --functions_definition data/input/functions_definition.json \
  --input data/input/function_calling_tests.json \
  --output data/output/function_calls.json
```

Input:

```json
[{"prompt": "Greet shrek"}]
```

Output:

```json
[
{
  "prompt": "Greet shrek",
  "name": "fn_greet",
  "parameters": {
    "name": "shrek"
  }
}
]
```

## Algorithm explanation

### Token table

The model returns one score (logit) per token ID. To know whether a token is allowed, the program needs its text. At startup, `token_validator.py` decodes the vocabulary once and groups the tokens: number tokens, plain string tokens, escape tokens, and tokens containing a quote or a backslash.

### Constrained step

1. Compute the set of allowed tokens for the current position.
2. Ask the model for the logits.
3. Set every other token to negative infinity.
4. Append the best remaining token (greedy choice).

When only one token is allowed, it is appended without calling the model.

### Constraints by value type

| Value | Method | Constraint |
|---|---|---|
| Braces, keys, separators | `force` | Written directly |
| Function name, enum, boolean | `take_valid_token` | Must be one of the listed options |
| Number, integer | `number` | Finite-state automaton following the JSON number grammar |
| String | `string` | No control characters, valid escapes, controlled closing quote |
| Object, array, null | `force` | Empty value (`{}`, `[]`) or `null` |

### Two-pass generation

1. **Function selection:** the model sees every function, and can only write one of their names.
2. **Parameter generation:** the model sees only the chosen function and fills in its values.

The result is then parsed with `json.loads` and checked against the function definition.

## Design decisions

- **Two short prompts** instead of one long prompt, to limit the length of each model call.
- **Structure written by the program**, so the model only decides the function name and the values.
- **Pydantic classes** to validate function definitions, prompts and calls.
- **Fallback values:** if parameter generation or validation raises a `ValueError`, a schema-valid call with placeholder values is returned and a message is printed on stderr.
- **Incremental writing:** each result is written as soon as it is ready, and the closing bracket is written in a `finally` block.
- **Protected chat format:** `<|` sequences in user text are broken up so that they are not read as control tokens.

### Project layout

| File | Role |
|---|---|
| `src/__main__.py` | Entry point, top-level error handling |
| `src/main.py` | Arguments, input files, output file |
| `src/validator.py` | Schemas and file validation |
| `src/token_validator.py` | Token table |
| `src/generate.py` | Prompts, function selection, parameters |
| `src/decoder.py` | Constrained decoding |

## Performance analysis

### Accuracy

On the 11 test prompts, 10 results are correct (91%), above the 90% target. The remaining error:

| Prompt | Obtained | Expected |
|---|---|---|
| Replace all vowels ... with asterisks | `"asterisk"` | `"*"` |

The model copies the word from the request instead of writing the symbol. The output stays valid JSON and matches the schema.

### Speed

Total run time: **3 min** for 11 prompts, model loading included (target: under 5 minutes), with a peak memory use of about 5 GB. The main costs are the model calls, which process the whole token sequence each time, and the filtering of candidate tokens for numbers and strings.

### Reliability

The decoder constrains the JSON structure and value types. Fallback values keep the output usable after a generation error, but they are not a correct answer to the request. A valid output can also contain a wrong value.

### Known limitations

- Objects and arrays are always empty.
- A string is limited to the number of tokens in the request plus 8.
- A number is limited to 24 generation steps.

## Challenges faced

| Challenge | Solution |
|---|---|
| The model only scores token IDs | Decode each token once and build a token table |
| A number has no closing character | An automaton tracks where the number may end |
| A token can contain a quote plus following text | Scan it and accept it only if the rest matches the expected text |
| Characters can be split across several tokens | Decode all generated tokens together |
| The model writes `asterisk` instead of `*` | Not solved yet |
| The model reversed a string itself | Tell it in the prompt not to apply the operation |

The last two points depend on the model and must be checked after each prompt change.

## Testing strategy

The implementation was checked by running the test prompts and comparing each function name and parameter with the expected values. For regular expression calls, what matters is the text obtained after applying the substitution, since several expressions can be correct.

Edge cases to cover: missing file, invalid JSON, empty prompt, empty list of functions, duplicate function names, large numbers, quotes and backslashes in strings, and functions not present in the examples.

## Resources

- [JSON grammar](https://www.json.org/json-en.html)
- [RFC 8259: the JSON format](https://www.rfc-editor.org/rfc/rfc8259)
- [Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B)
- [Efficient Guided Generation for Large Language Models](https://arxiv.org/abs/2307.09702)
- [Neural Machine Translation of Rare Words with Subword Units (BPE)](https://arxiv.org/abs/1508.07909)
- [Pydantic documentation](https://docs.pydantic.dev/)
- [NumPy documentation](https://numpy.org/doc/)

### Use of AI

An AI assistant was used to:

- suggest changes to the parameter prompt in `generate.py`;
- write a first draft of this README.

