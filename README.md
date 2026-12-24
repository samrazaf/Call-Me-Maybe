*This project has been created as part of the 42 curriculum by samrazaf.*

# Call Me Maybe

## Description

Call Me Maybe is a function-calling system built around the provided Qwen/Qwen3-0.6B model and constrained decoding.

The goal is to transform natural-language requests into structured function calls while guaranteeing valid JSON output and schema compliance.


## Instructions

### Requirements

- Python 3.10 or newer
- [uv](https://docs.astral.sh/uv/)
- Internet access and disk space for the first download of the model

## Installation

### Standard installation

From the project root, install the dependencies:

```bash
make install
```
or

```bash
uv sync
```

This creates the virtual environment at `.venv/` in the project root and
installs the local `llm_sdk/` package into it, together with `numpy` and
`pydantic`.


### Installation in Goinfre

For 42 environments with limited home-directory storage, the Makefile
detects `/goinfre` automatically and sets these variables for every rule.
On a machine without `/goinfre`, the default locations are used. To do the
same by hand before calling `uv` directly:

```bash
export UV_CACHE_DIR="/goinfre/$USER/.cache/uv"
export HF_HOME="/goinfre/$USER/.huggingface"
export TMPDIR="/goinfre/$USER/tmp"

mkdir -p "$UV_CACHE_DIR" "$HF_HOME" "$TMPDIR"
```


This stores:

- uv cache in Goinfre
- HuggingFace model cache in Goinfre
- temporary files in Goinfre

## Usage

```bash
uv run python -m src
```

or, with the Makefile:

```bash
make run      # run on data/input/ and write data/output/
make lint     # flake8 + mypy with the required flags
make clean    # remove caches
```

Custom paths:

```bash
uv run python -m src     --functions_definition data/input/functions_definition.json     --input data/input/function_calling_tests.json     --output data/output/function_calling_results.json
```

The program loads `Qwen/Qwen3-0.6B` on the CPU once per run and reuses it for
all prompts.

## Algorithm Explanation

The model writes the JSON itself, one token at a time. At every step the
decoder computes which tokens keep the output valid JSON **and** valid for
the schema, sets the logits of all other tokens to negative infinity, and
keeps the highest-scoring token (greedy, deterministic).

### 1. Token table (`src/fn_tokens.py`)

At startup the decoder asks the model for the text of every token with the
public `decode([token_id])` method (the number of tokens is the length of one
logits vector). This takes under a second and avoids having to undo the
byte-level encoding of the vocab file (where, for example, `Ġ` stands for a
space). Special tokens (`<|endoftext|>`, `<|im_end|>`, `<think>`, ...) come
after the normal vocabulary, starting at the ID that `encode("<|endoftext|>")`
returns; they get an empty text and are never allowed. The
tokens are then sorted once into groups:

- **plain string tokens**: no quote, no backslash, no control character; they
  are always valid inside a JSON string;
- **escape tokens**: plain tokens that may follow a backslash (`n`, `t`, ...);
- **special string tokens**: tokens containing a quote or a backslash, which
  are checked one by one against the current string state;
- **number tokens**: only digits, `-`, `+`, `.`, `e`, with an optional
  leading space.

### 2. Two constrained generations per prompt (`src/fn_function_call.py`)

1. **Function selection.** The prompt lists every function with its typed
   parameters and description. The decoder forces `{"name": "` and then only
   allows tokens that continue one of the defined names. The model makes a
   real choice only where names differ; once one name is left, its remaining
   tokens are appended without a model call.
2. **Parameters.** A second, shorter prompt shows only the chosen function.
   The decoder forces everything the schema already fixes (braces, keys,
   colons, commas) and lets the model write each value under its type's rule:

| Type | Constraint |
|---|---|
| `number` / `integer` | An automaton for the JSON number grammar `-?(0\|[1-9][0-9]*)(.[0-9]+)?([eE][+-]?[0-9]{1,2})?` (no fraction or exponent for integers). The number can only end in a complete state, by choosing a token that starts the following text (`,` or `}`). |
| `string` | Plain tokens are always allowed. Quote and backslash tokens are checked so escapes stay valid (`\\`, `\"`, `\n`, ...), and a closing quote may only be followed by the start of the following text. A length limit based on the prompt guarantees the string ends. |
| `boolean` | Exactly ` true` or ` false`. |
| `enum` / `values` | Exactly one of the allowed JSON values. |
| `null`, `object`, `array` | Written directly (`null`, `{}`, `[]`); nested arguments are not generated. |

3. **Parsing and validation.** The generated text is parsed with `json.loads`
   (it always parses, by construction), numbers are stored as floats for
   `number` parameters, and the call is validated against the definition
   (keys, types, allowed values) before being written.

The model chooses everything: the function and every value. No rules look at
the words of the request.

## Design Decisions

- **The model writes the JSON.** Earlier versions extracted candidate values
  with string rules and only let the model choose among them. That could not
  produce values absent from the request (a regex, a full name with spaces)
  and depended on the example prompts, so it was replaced by full
  token-level generation.
- **Two short prompts instead of one long one.** The SDK recomputes the whole
  context on every call (about 0.25 s plus 5 ms per context token on CPU), so
  the parameter prompt only describes the chosen function.
- **Forced text costs nothing.** Text known in advance is appended without
  calling the model, and a step with only one allowed token skips the call.
- **Chat format.** Prompts use Qwen's chat tokens with an empty think block,
  so the model answers directly. `<|` in user text is broken up, so a prompt
  cannot inject chat-control tokens.
- **Generic examples.** The parameter prompt includes two short examples with
  made-up functions (unrelated to the input files) that show how a described
  value becomes an actual value ("uppercase letters" -> `[A-Z]`).
- **Natural tokens.** Numbers may start with a space token such as ` -`, the
  way the tokenizer naturally writes them; forcing a lone space first made
  the model drop minus signs.
- **Pydantic everywhere.** Definitions, prompt entries, calls, the token table
  and the decoder state are pydantic models.
- **Fallbacks.** If a prompt cannot be processed, a schema-valid call with
  placeholder values is written (and reported on stderr), so the output file
  always stays valid.
- **Startup interruption.** Heavy model imports are deferred until startup,
  allowing an interrupt during model import or loading to be reported without
  a traceback.

## Performance Analysis

Measured on CPU (8 cores), model loading included:

| Test set | Prompts | Correct | Time |
|---|---|---|---|
| Provided `function_calling_tests.json` | 11 | 10/11 (miss: `asterisk` instead of `*`) | 2 min 35 s |
| Custom set (5 new functions: integer, boolean, 3 parameters, negative and scientific numbers, multi-word names) | 7 | 5/7 (misses: `underscore` instead of `_`; "Greet" with no name given) | about 1 min 15 s |

- **Valid JSON: 100%.** Every output is produced by the constrained decoder
  and parsed before being written; type and key checks run on every call.
- **Speed.** The cost is one model call per generated token where more than
  one token is allowed. Short values take a few seconds; long strings (such
  as a full sentence to copy) take 20-30 seconds.
- **Known misses.** The 0.6B model sometimes keeps a symbol's name instead of
  the symbol ("asterisks" -> `asterisk` instead of `*`). Very long numbers are
  limited to 24 tokens and to float precision for `number` parameters.

## Challenges Faced

- **Token texts.** Vocab entries are not plain text (`Ġ` is a space), so the
  token texts come from the model's `decode` instead. Some tokens hold only
  half of an accented letter or emoji and decode to `�` on their own; they are
  still allowed in strings, and the final text is built by decoding all the
  generated tokens together, so those characters come out whole.
- **Tokens that cross JSON boundaries.** Tokens such as `",` or `"}` close a
  string and start the next part at once; the decoder accepts them only when
  the part after the quote matches the text the schema expects next.
- **Escapes.** A backslash changes the meaning of the next token, so the
  string check keeps an "escaped" state between tokens.
- **Speed without a KV cache.** Every call reprocesses the whole prompt, which
  led to the two-prompt design and to skipping forced steps.
- **Tokenization side effects.** Forcing a space before numbers made the model
  lose minus signs; allowing the natural ` -` token fixed it.

## Testing Strategy

- The provided prompts and a custom set of new functions and prompts, checked
  by hand against the expected calls.
- Unit checks of the number automaton (`007`, `2.`, `1e999` rejected; `-3.5`,
  `1e3` accepted) and of the string scanner (escapes, closing tokens).
- Edge cases: empty strings, escaped quotes, accented letters, a 20-digit
  number, a prompt with no argument value.
- Malformed input: missing files, invalid JSON, a non-list file, entries
  without a `"prompt"` key, empty function list, and Ctrl+C during a run (the
  output stays valid JSON).
- `make lint` and `mypy --strict`.

## Example

Input:

```text
What is the sum of 2 and 3?
```

Output:

```json
{
  "prompt": "What is the sum of 2 and 3?",
  "name": "fn_add_numbers",
  "parameters": {
    "a": 2.0,
    "b": 3.0
  }
}
```

## Resources

- [Python documentation](https://docs.python.org/3/)
- [Hugging Face Transformers documentation](https://huggingface.co/docs/transformers/)
- [Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B)
- [PyTorch documentation](https://pytorch.org/docs/stable/)
- [Pydantic documentation](https://docs.pydantic.dev/)
- [NumPy documentation](https://numpy.org/doc/)

Transformers and PyTorch are listed for background reading only: the project
code in `src/` never imports them. They are used solely inside the provided
`llm_sdk` package.

## AI Usage

AI was used for architecture discussions, constrained decoding design (including the token-level JSON decoder in `src/fn_decoder.py` and `src/fn_tokens.py`), schema validation discussions, testing ideas, debugging guidance, and documentation drafting. All generated suggestions were reviewed, tested, and understood before being incorporated.
