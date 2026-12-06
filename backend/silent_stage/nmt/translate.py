"""Load a trained checkpoint and translate English sentences to ASL gloss."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

from .data import Vocab, tokenize_english
from .model import GlossTransformer


class TransformerGlosser:
    name = "transformer"

    def __init__(self, checkpoint: str | Path, device: str | None = None):
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.src_vocab = Vocab(ckpt["src_itos"])
        self.tgt_vocab = Vocab(ckpt["tgt_itos"])
        self.max_len = int(ckpt.get("max_len", 64))
        self.model = GlossTransformer(**ckpt["config"]).to(self.device)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()

    def gloss(self, sentence: str) -> list[str]:
        ids = self.src_vocab.encode(tokenize_english(sentence), self.max_len)
        src = torch.tensor([ids], dtype=torch.long, device=self.device)
        out = self.model.greedy_decode(src, self.tgt_vocab.bos, self.tgt_vocab.eos, self.max_len)
        return self.tgt_vocab.decode(out[0].tolist())


if __name__ == "__main__":
    glosser = TransformerGlosser(sys.argv[1])
    for line in sys.argv[2:] or sys.stdin:
        print(" ".join(glosser.gloss(line)))
