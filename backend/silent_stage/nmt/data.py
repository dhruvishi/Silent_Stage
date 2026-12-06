"""Vocabulary and dataset loading for English -> ASL gloss pairs."""

from __future__ import annotations

import csv
import re
from collections import Counter
from pathlib import Path

PAD, BOS, EOS, UNK = "<pad>", "<bos>", "<eos>", "<unk>"
SPECIALS = [PAD, BOS, EOS, UNK]


def tokenize_english(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?|[?!]", text.lower().replace("’", "'"))


def tokenize_gloss(text: str) -> list[str]:
    return text.strip().split()


class Vocab:
    def __init__(self, tokens: list[str]):
        self.itos = list(tokens)
        self.stoi = {t: i for i, t in enumerate(self.itos)}

    @classmethod
    def build(cls, sequences, min_freq: int = 1, max_size: int | None = None) -> "Vocab":
        counts = Counter(tok for seq in sequences for tok in seq)
        common = [t for t, c in counts.most_common(max_size) if c >= min_freq and t not in SPECIALS]
        return cls(SPECIALS + common)

    def __len__(self) -> int:
        return len(self.itos)

    @property
    def pad(self) -> int:
        return self.stoi[PAD]

    @property
    def bos(self) -> int:
        return self.stoi[BOS]

    @property
    def eos(self) -> int:
        return self.stoi[EOS]

    def encode(self, tokens: list[str], max_len: int) -> list[int]:
        unk = self.stoi[UNK]
        ids = [self.stoi.get(t, unk) for t in tokens[: max_len - 2]]
        return [self.bos, *ids, self.eos]

    def decode(self, ids) -> list[str]:
        out = []
        for i in ids:
            tok = self.itos[int(i)]
            if tok == EOS:
                break
            if tok not in (PAD, BOS):
                out.append(tok)
        return out


def load_tsv(path: str | Path) -> list[tuple[str, str]]:
    """Read ``english<TAB>gloss`` pairs. A header row is skipped if present."""
    pairs = []
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.reader(fh, delimiter="\t"):
            if len(row) < 2 or not row[0].strip() or not row[1].strip():
                continue
            if row[0].strip().lower() in {"english", "text"} and row[1].strip().lower() == "gloss":
                continue
            pairs.append((row[0].strip(), row[1].strip()))
    return pairs


def load_aslg_pc12() -> list[tuple[str, str]]:
    """Download ASLG-PC12 (~87k English/ASL-gloss pairs) from the Hugging Face Hub."""
    from datasets import load_dataset  # optional dependency

    ds = load_dataset("achrafothman/aslg_pc12", split="train")
    return [(row["text"].strip(), row["gloss"].strip()) for row in ds if row["text"] and row["gloss"]]
