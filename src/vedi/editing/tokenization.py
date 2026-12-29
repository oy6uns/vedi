"""Exact token <-> byte-span offsets for the Dream byte-level BPE tokenizer.

`DreamTokenizer` is a slow (pure-python) GPT-2-style byte-level BPE tokenizer, so
`return_offsets_mapping` raises `NotImplementedError`. Byte-level BPE is lossless
and non-normalizing: the concatenation of the token pieces' *bytes* is exactly the
input's UTF-8 bytes. So accumulating per-token byte lengths gives exact offsets.

`byte_offsets` asserts that identity rather than trusting it, because every
downstream alignment guarantee rests on it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence


@dataclass(frozen=True)
class TokenizedText:
    """A tokenized string with exact per-token byte spans.

    `spans[i] == (start, end)` are byte offsets into `raw` such that
    `raw[start:end]` is the exact bytes token `ids[i]` stands for, and the spans
    tile `raw` contiguously from 0 to `len(raw)`.
    """

    text: str
    raw: bytes
    ids: tuple[int, ...]
    spans: tuple[tuple[int, int], ...]

    def __len__(self) -> int:
        return len(self.ids)

    def token_index_covering(self, byte_pos: int) -> int:
        """Index of the token whose span contains `byte_pos` (bisect on starts)."""
        lo, hi = 0, len(self.spans)
        while lo < hi:
            mid = (lo + hi) // 2
            if self.spans[mid][0] <= byte_pos:
                lo = mid + 1
            else:
                hi = mid
        return max(0, lo - 1)

    def snap_to_token_start(self, byte_pos: int) -> int:
        """Smallest token index whose span starts at or after `byte_pos`.

        Used to turn an AST statement's byte range into a whole-token range: a
        token is owned by the segment containing the token's *first* byte, so a
        token that straddles a statement boundary stays with the earlier segment.
        """
        lo, hi = 0, len(self.spans)
        while lo < hi:
            mid = (lo + hi) // 2
            if self.spans[mid][0] < byte_pos:
                lo = mid + 1
            else:
                hi = mid
        return lo


def byte_offsets(tokenizer: Any, text: str) -> TokenizedText:
    """Tokenize `text` and return exact per-token byte spans.

    Raises `ValueError` if the byte-level identity does not hold, which would
    mean the tokenizer normalizes its input and no exact char alignment exists.
    """
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    return byte_offsets_for_ids(tokenizer, text, ids)


def byte_offsets_for_ids(
    tokenizer: Any, text: str, ids: Sequence[int]
) -> TokenizedText:
    """Same as `byte_offsets` but for an already-computed id sequence."""
    byte_decoder = getattr(tokenizer, "byte_decoder", None)
    if byte_decoder is None:
        raise ValueError(
            "tokenizer has no byte_decoder; byte-level BPE offsets are "
            "unavailable and no exact token/char alignment can be built."
        )
    pieces = []
    for token in tokenizer.convert_ids_to_tokens(list(ids)):
        try:
            pieces.append(bytes(byte_decoder[ch] for ch in token))
        except KeyError as exc:  # a special / added token has no byte preimage
            raise ValueError(
                f"token {token!r} is not byte-level decodable "
                f"(missing byte_decoder entry {exc}); special tokens must be "
                "stripped before offset computation."
            ) from exc

    raw = text.encode("utf-8")
    if b"".join(pieces) != raw:
        raise ValueError(
            "byte-level BPE identity violated: the concatenated token bytes "
            f"({len(b''.join(pieces))} B) differ from the input's UTF-8 bytes "
            f"({len(raw)} B). Exact offsets are not derivable for this text."
        )

    spans, cursor = [], 0
    for piece in pieces:
        spans.append((cursor, cursor + len(piece)))
        cursor += len(piece)

    return TokenizedText(
        text=text, raw=raw, ids=tuple(int(i) for i in ids), spans=tuple(spans)
    )


__all__ = ["TokenizedText", "byte_offsets", "byte_offsets_for_ids"]
