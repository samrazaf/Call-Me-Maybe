"""Find out what text each token stands for, using the model's decode.

The model only gives scores per token ID. To decide whether a token is
allowed (is it a digit? does it contain a quote?), the decoder needs the
text of every token. This module asks the model to decode each token once
and sorts the tokens into a few groups, so each decoding step stays fast.
"""

from pydantic import BaseModel, ConfigDict

from llm_sdk import Small_LLM_Model


NUMBER_CHARACTERS = frozenset("0123456789+-.eE")
ESCAPE_CHARACTERS = frozenset('"\\/bfnrt')
PARTIAL_CHARACTER = "�"


class TokenTable(BaseModel):
    """The text of every token, and the token groups used by the decoder.

    Attributes:
        token_texts: Text of each token, indexed by token ID. Empty for
            special tokens such as ``<|im_end|>``.
        ids_by_text: The reverse lookup: token text to token ID, for tokens
            that hold whole characters.
        plain_string_ids: Tokens always safe inside a JSON string
            (no quote, no backslash).
        escape_string_ids: Plain tokens that may come right after a
            backslash, because they start with an escape letter.
        special_string_ids: Tokens with a quote or a backslash; the decoder
            checks them one by one.
        number_ids: Tokens made only of number characters, optionally after
            one leading space.
    """

    model_config = ConfigDict(frozen=True)

    token_texts: list[str]
    ids_by_text: dict[str, int]
    plain_string_ids: list[int]
    escape_string_ids: list[int]
    special_string_ids: list[int]
    number_ids: list[int]


def _is_valid_in_string(text: str) -> bool:
    """Tell whether a token may appear inside a JSON string at all.

    Args:
        text: Token text.

    Returns:
        False for empty tokens and tokens with control characters (such as
        a raw newline), which JSON strings cannot contain.
    """
    return bool(text) and all(ord(character) >= 0x20 for character in text)


def _is_number_piece(text: str) -> bool:
    """Tell whether a token only holds number characters.

    Args:
        text: Token text.

    Returns:
        True for tokens such as "4", ".5", " -" or a lone " ". One leading
        space is accepted because the tokenizer often writes numbers that
        way; the number automaton decides where it is really allowed.
    """
    if not text:
        return False
    if text.startswith(" "):
        text = text[1:]
    return all(character in NUMBER_CHARACTERS for character in text)


def load_token_table(model: Small_LLM_Model) -> TokenTable:
    """Decode every token once and sort it into its groups.

    Args:
        model: Model whose tokens are described.

    Returns:
        The token texts and token groups.

    Raises:
        ValueError: If the model reports no tokens.
    """
    vocab_size = len(model.get_logits_from_input_ids([0]))
    if vocab_size == 0:
        raise ValueError("The model reported an empty vocabulary")

    first_special = model.encode("<|endoftext|>")[0].tolist()
    vocab_end = first_special[0] if len(first_special) == 1 else vocab_size
    texts = [model.decode([token_id]) for token_id in range(vocab_end)]
    texts += [""] * (vocab_size - len(texts))

    plain: list[int] = []
    escape: list[int] = []
    special: list[int] = []
    number: list[int] = []
    ids_by_text: dict[str, int] = {}
    for token_id, text in enumerate(texts):
        if text and PARTIAL_CHARACTER not in text:
            ids_by_text.setdefault(text, token_id)
        if _is_number_piece(text):
            number.append(token_id)
        if not _is_valid_in_string(text):
            continue
        if '"' in text or "\\" in text:
            special.append(token_id)
        else:
            plain.append(token_id)
            if text[0] in ESCAPE_CHARACTERS:
                escape.append(token_id)

    return TokenTable(
        token_texts=texts,
        ids_by_text=ids_by_text,
        plain_string_ids=plain,
        escape_string_ids=escape,
        special_string_ids=special,
        number_ids=number,
    )
