"""Byte-level tokenizer.

A token is one raw byte (0..255). Text is encoded to UTF-8 bytes; decoding
turns bytes back into a string. The vocabulary is fixed at 256 symbols, so it
never depends on the training split.
"""


class ByteTokenizer:
    """Map bytes <-> integer ids in 0..255."""

    def __init__(self, vocab=None):
        # vocab is kept as a 0..255 list so checkpoints can store it as JSON-like data.
        self.vocab = list(range(256)) if vocab is None else list(vocab)

    def __len__(self):
        return len(self.vocab)

    def encode(self, data):
        """Encode str/bytes/bytearray into a list of byte ids."""
        if isinstance(data, str):
            data = data.encode("utf-8")
        elif isinstance(data, (list, tuple)):
            return [int(x) for x in data]
        return list(data)

    def decode(self, ids):
        """Decode byte ids back into a string (invalid UTF-8 becomes U+FFFD)."""
        return bytes(int(index) for index in ids).decode("utf-8", errors="replace")
