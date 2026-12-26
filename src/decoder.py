"""Generate JSON token by token, masking every token that breaks the schema.

At each step the model scores all tokens. Tokens that would make the output
invalid JSON, or break the expected type, get a logit of negative infinity,
and the best remaining token is kept. Text that is fully known in advance
(braces, keys, separators) is appended directly without asking the model.
"""

from typing import Any

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from llm_sdk import Small_LLM_Model

from .token_validator import ESCAPE_CHARACTERS, TokenTable


DIGITS = frozenset("0123456789")
NUMBER_ACCEPTING = frozenset({"zero", "int", "frac", "exp1", "exp2"})


def _number_transition(
    state: str, character: str, integer: bool
) -> str | None:
    """Advance the JSON number automaton by one character.

    It starts in "lead", where one optional space is accepted, so the
    tokenizer's natural " -" or " 4" tokens can be used. Then it follows
    the JSON grammar
    ``-?(0|[1-9][0-9]*)(.[0-9]+)?([eE][+-]?[0-9]{1,2})?``; the exponent is
    capped at two digits so the value always stays a finite float.

    Args:
        state: Current automaton state.
        character: Next character.
        integer: Whether only integers are allowed (no fraction, exponent).

    Returns:
        The next state, or None if the character is not allowed here.
    """
    if state == "lead":
        if character == " ":
            return "start"
        state = "start"
    digit = character in DIGITS
    if state == "start" and character == "-":
        return "minus"
    if state in {"start", "minus"} and digit:
        return "zero" if character == "0" else "int"
    if state == "int" and digit:
        return "int"
    if state == "dot" and digit or state == "frac" and digit:
        return "frac"
    if state == "exp_start" and digit or state == "exp_sign" and digit:
        return "exp1"
    if state == "exp1" and digit:
        return "exp2"
    if integer:
        return None
    if state in {"zero", "int"} and character == ".":
        return "dot"
    if state in {"zero", "int", "frac"} and character in "eE":
        return "exp_start"
    if state == "exp_start" and character in "+-":
        return "exp_sign"
    return None


def _advance_number(state: str, text: str, integer: bool) -> str | None:
    """Run every character of a token through the number automaton.

    Args:
        state: State before the token.
        text: Token text.
        integer: Whether only integers are allowed.

    Returns:
        The state after the token, or None if the token is not allowed.
    """
    current: str | None = state
    for character in text:
        if current is None:
            return None
        current = _number_transition(current, character, integer)
    return current


def _scan_string(
    escaped: bool,
    text: str,
    after: str,
) -> tuple[bool, int | None] | None:
    """Check a token containing a quote or backslash inside a JSON string.

    Args:
        escaped: Whether the previous character was an unpaired backslash.
        text: Token text.
        after: Text that must follow the closing quote.

    Returns:
        None if the token is not allowed. Otherwise a pair: the new escape
        state, and None while the string stays open, or, if the token closes
        the string, how many characters of ``after`` it already contains.
    """
    for index, character in enumerate(text):
        if escaped:
            if character not in ESCAPE_CHARACTERS:
                return None
            escaped = False
        elif character == "\\":
            escaped = True
        elif character == '"':
            rest = text[index + 1:]
            return (False, len(rest)) if after.startswith(rest) else None
        elif ord(character) < 0x20:
            return None
    return escaped, None


class JsonDecoder(BaseModel):
    """Constrained decoder that appends JSON text after a prompt.

    Attributes:
        model: Model used to score the next token.
        table: Token texts and token groups.
        ids: Prompt token IDs followed by every token added so far.
        start: Number of prompt tokens; the output begins after them.
        model_calls: Number of times the model was asked for logits.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    model: Small_LLM_Model
    table: TokenTable
    ids: list[int]
    start: int = 0
    model_calls: int = 0

    def model_post_init(self, context: Any, /) -> None:
        """Remember where the prompt ends.

        Args:
            context: Pydantic validation context (unused).
        """
        self.start = len(self.ids)

    @property
    def text(self) -> str:
        """Return the text added after the prompt.

        The tokens are decoded together, so characters split over two
        tokens (accents, emoji) come out whole.

        Returns:
            The decoded output.
        """
        return self.model.decode(self.ids[self.start:])

    def _append(self, token_id: int) -> None:
        """Add one token to the output.

        Args:
            token_id: Token to add.
        """
        self.ids.append(token_id)

    def step(self, allowed: NDArray[np.int64]) -> int:
        """Pick the best allowed next token and append it.

        When a single token is allowed, it is appended without a model call.

        Args:
            allowed: Token IDs that keep the output valid.

        Returns:
            The chosen token ID.

        Raises:
            ValueError: If no token is allowed.
        """
        if allowed.size == 0:
            raise ValueError("No valid token can continue the output")
        if allowed.size == 1:
            token_id = int(allowed[0])
        else:
            logits = np.asarray(
                self.model.get_logits_from_input_ids(self.ids),
                dtype=np.float64,
            )
            self.model_calls += 1
            masked = np.full(logits.shape, -np.inf)
            masked[allowed] = logits[allowed]
            token_id = int(np.argmax(masked))
        self._append(token_id)
        return token_id

    def force(self, text: str) -> None:
        """Append text that is known in advance, without a model call.

        Args:
            text: Text to append.
        """
        if not text:
            return
        self.ids.extend(self.model.encode(text)[0].tolist())

    def take_valid_token(self, options: list[str]) -> int:
        """Generate exactly one of several texts.

        The model only decides at tokens where the options differ; once one
        option is left, its remaining tokens are appended directly.

        Args:
            options: Texts to choose from.

        Returns:
            The index of the chosen option.

        Raises:
            ValueError: If no option is given.
        """
        if not options:
            raise ValueError("No option to choose from")
        sequences = [self.model.encode(o)[0].tolist() for o in options]
        remaining = list(range(len(sequences)))
        position = 0
        while True:
            complete = [i for i in remaining if len(sequences[i]) == position]
            if complete:
                return complete[0]
            if len(remaining) == 1:
                index = remaining[0]
                for token_id in sequences[index][position:]:
                    self._append(token_id)
                return index
            allowed = np.array(
                sorted({sequences[i][position] for i in remaining}),
                dtype=np.int64,
            )
            token_id = self.step(allowed)
            remaining = [
                i for i in remaining if sequences[i][position] == token_id
            ]
            position += 1

    def _after_prefix_ids(self, after: str) -> dict[int, int]:
        """Find tokens that spell a non-empty prefix of ``after``.

        Args:
            after: Text that must follow the current value.

        Returns:
            A mapping from token ID to the number of characters it covers.
        """
        found: dict[int, int] = {}
        for length in range(1, len(after) + 1):
            token_id = self.table.ids_by_text.get(after[:length])
            if token_id is not None:
                found[token_id] = length
        return found

    def number(self, after: str, integer: bool, max_tokens: int = 24) -> None:
        """Generate an optional space, a JSON number, then ``after``.

        The number may only end at a valid point, by choosing a token that
        starts the following text (such as "," or "}").

        Args:
            after: Text that must follow the number.
            integer: Whether only integers are allowed.
            max_tokens: Most number tokens to generate.
        """
        state = "lead"
        endings = self._after_prefix_ids(after)
        for _ in range(max_tokens):
            moves: dict[int, str] = {}
            for token_id in self.table.number_ids:
                next_state = _advance_number(
                    state, self.table.token_texts[token_id], integer
                )
                if next_state is not None:
                    moves[token_id] = next_state
            can_end = state in NUMBER_ACCEPTING
            allowed = list(moves) + (list(endings) if can_end else [])
            if not allowed:
                break
            token_id = self.step(np.array(allowed, dtype=np.int64))
            if token_id in moves:
                state = moves[token_id]
            else:
                self.force(after[endings[token_id]:])
                return
        if state not in NUMBER_ACCEPTING:
            self.force("0")
        self.force(after)

    def string(self, after: str, max_tokens: int) -> None:
        """Generate a space, a JSON string with its quotes, then ``after``.

        Plain tokens are always allowed inside the string. Tokens with a
        quote or a backslash are checked so escapes stay valid, and so a
        closing quote is only followed by the start of ``after``.

        Args:
            after: Text that must follow the closing quote.
            max_tokens: Most tokens to generate before closing the string.
        """
        self.force(' "')
        escaped = False
        for _ in range(max_tokens):
            special: dict[int, tuple[bool, int | None]] = {}
            for token_id in self.table.special_string_ids:
                result = _scan_string(
                    escaped, self.table.token_texts[token_id], after
                )
                if result is not None:
                    special[token_id] = result
            base = (
                self.table.escape_string_ids
                if escaped
                else self.table.plain_string_ids
            )
            token_id = self.step(
                np.array(base + list(special), dtype=np.int64)
            )
            if token_id not in special:
                escaped = False
                continue
            escaped, consumed = special[token_id]
            if consumed is not None:
                self.force(after[consumed:])
                return
        self.force(("\\" if escaped else "") + '"' + after)
