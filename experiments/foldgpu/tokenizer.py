"""One vocabulary for both text and protein, so the model is genuinely shared.

Ids 0-32 are ESM-2's alphabet verbatim (esm2_t6_8M_UR50D config.json:
mask_token_id 32, pad_token_id 1). Keeping that block identical means a residue
gets the same id in the shared model as in the frozen ESM-2 arm, which makes
the two arms' inputs directly comparable and lets a sanity check feed the same
ids to both embeddings.

Text is byte level: byte b -> 33 + b. No BPE, so nothing about the text
tokenizer can drift between arms and the vocabulary stays small enough that the
embedding table does not dominate a ~8M parameter model.
"""

import numpy as np

CLS, PAD, EOS, UNK = 0, 1, 2, 3
MASK = 32

# ESM-2's 33-symbol alphabet, in its published order.
ESM2_ALPHABET = ["<cls>", "<pad>", "<eos>", "<unk>"] + list("LAGVSERTIDPKQNFYMHWCXBUZO.-") + ["<null_1>", "<mask>"]
assert len(ESM2_ALPHABET) == 33
assert ESM2_ALPHABET[MASK] == "<mask>" and ESM2_ALPHABET[PAD] == "<pad>"

AA_TO_ID = {symbol: index for index, symbol in enumerate(ESM2_ALPHABET) if len(symbol) == 1}
CANONICAL = "ACDEFGHIKLMNPQRSTVWY"

BYTES_BASE = 33          # byte b -> 33 + b, ids 33..288
TEXT_START = 289         # domain markers, so a shared model can tell the two apart
PROT_START = 290
VOCAB_SIZE = 291


def encode_protein(sequence, max_len=None):
    """One id per residue, bracketed by a domain marker and <eos>."""
    ids = [PROT_START]
    for residue in sequence:
        ids.append(AA_TO_ID.get(residue, AA_TO_ID["X"]))
    ids.append(EOS)
    if max_len is not None:
        ids = ids[:max_len]
    return np.asarray(ids, dtype=np.int64)


def encode_text(data, max_len=None):
    if isinstance(data, str):
        data = data.encode("utf-8")
    ids = [TEXT_START] + [BYTES_BASE + b for b in data] + [EOS]
    if max_len is not None:
        ids = ids[:max_len]
    return np.asarray(ids, dtype=np.int64)


def decode_protein(ids):
    symbols = []
    for i in ids:
        i = int(i)
        if i in (PROT_START, TEXT_START, EOS):
            continue
        if 0 <= i < 33 and len(ESM2_ALPHABET[i]) == 1:
            symbols.append(ESM2_ALPHABET[i])
    return "".join(symbols)


def decode_text(ids):
    out = bytearray()
    for i in ids:
        i = int(i)
        if i in (TEXT_START, PROT_START, EOS):
            continue
        if BYTES_BASE <= i < BYTES_BASE + 256:
            out.append(i - BYTES_BASE)
    return out.decode("utf-8", errors="replace")


def is_protein(ids, position):
    """Which domain a position belongs to, by scanning back to the nearest marker."""
    for i in range(int(position), -1, -1):
        t = int(ids[i])
        if t == PROT_START:
            return True
        if t == TEXT_START:
            return False
    raise ValueError("no domain marker before this position")



if __name__ == "__main__":
    seq = "MSTNPKPQRKTLV"
    ids = encode_protein(seq)
    assert decode_protein(ids) == seq, (decode_protein(ids), seq)
    assert int(ids[0]) == PROT_START and int(ids[-1]) == EOS
    assert int(ids[1]) == AA_TO_ID["M"] == 20
    print(f"protein {seq} -> {ids.tolist()[:6]}... -> {decode_protein(ids)}")

    text = "Once upon a time, a little robot went to the park."
    tids = encode_text(text)
    assert decode_text(tids) == text
    assert int(tids[0]) == TEXT_START
    print(f"text len {len(text)} -> {len(tids)} ids -> roundtrip ok")

    mixed = np.concatenate([tids, ids])
    assert not is_protein(mixed, len(tids) - 1)
    assert is_protein(mixed, len(mixed) - 2)
    print(f"domain markers distinguish the halves: ok")

    unknown = encode_protein("MSTJ")
    assert int(unknown[4]) == AA_TO_ID["X"], "non-standard residue must map to X"
    print(f"non-standard residue J -> X id {AA_TO_ID['X']}")

    assert VOCAB_SIZE == max(TEXT_START, PROT_START) + 1
    print(f"vocab size {VOCAB_SIZE}; canonical residues {len(CANONICAL)}; bytes {BYTES_BASE}..{BYTES_BASE + 255}")
    print(f"ESM-2 aligned block 0-32: {'<cls> <pad> <eos> <unk> L A G V S E R T I D P K Q N F Y M H W C X B U Z O . - <null_1> <mask>'}")
