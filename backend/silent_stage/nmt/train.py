"""Train the English -> ASL gloss Transformer.

Examples
--------
Quick smoke test on the bundled sample (40 pairs, seconds on a CPU)::

    python -m silent_stage.nmt.train --data data/parallel/sample.tsv --epochs 60

Full training on ASLG-PC12 (needs ``pip install datasets``; a GPU helps)::

    python -m silent_stage.nmt.train --aslg-pc12 --epochs 15

The checkpoint is written to ``models/gloss_transformer.pt``. The API picks
it up automatically on the next start.
"""

from __future__ import annotations

import argparse
import math
import random
import time
from collections import Counter
from pathlib import Path

import torch
from torch import nn

from .data import Vocab, load_aslg_pc12, load_tsv, tokenize_english, tokenize_gloss
from .model import GlossTransformer

DEFAULT_OUT = Path(__file__).resolve().parents[2] / "models" / "gloss_transformer.pt"


def corpus_bleu(references: list[list[str]], hypotheses: list[list[str]], max_n: int = 4) -> float:
    """Corpus-level BLEU-4 with brevity penalty and +1 smoothing, in [0, 100]."""
    matches = [0] * max_n
    totals = [0] * max_n
    ref_len = hyp_len = 0
    for ref, hyp in zip(references, hypotheses):
        ref_len += len(ref)
        hyp_len += len(hyp)
        for n in range(1, max_n + 1):
            ref_ngrams = Counter(tuple(ref[i : i + n]) for i in range(len(ref) - n + 1))
            hyp_ngrams = Counter(tuple(hyp[i : i + n]) for i in range(len(hyp) - n + 1))
            matches[n - 1] += sum(min(c, ref_ngrams[g]) for g, c in hyp_ngrams.items())
            totals[n - 1] += max(len(hyp) - n + 1, 0)
    if hyp_len == 0:
        return 0.0
    log_precision = sum(math.log((m + 1) / (t + 1)) for m, t in zip(matches, totals)) / max_n
    brevity = 1.0 if hyp_len > ref_len else math.exp(1 - ref_len / hyp_len)
    return 100 * brevity * math.exp(log_precision)


def batches(pairs, batch_size, shuffle):
    order = list(range(len(pairs)))
    if shuffle:
        random.shuffle(order)
    for i in range(0, len(order), batch_size):
        yield [pairs[j] for j in order[i : i + batch_size]]


def collate(batch, pad):
    src_len = max(len(s) for s, _ in batch)
    tgt_len = max(len(t) for _, t in batch)
    src = torch.full((len(batch), src_len), pad, dtype=torch.long)
    tgt = torch.full((len(batch), tgt_len), pad, dtype=torch.long)
    for i, (s, t) in enumerate(batch):
        src[i, : len(s)] = torch.tensor(s)
        tgt[i, : len(t)] = torch.tensor(t)
    return src, tgt


def evaluate(model, pairs, src_vocab, tgt_vocab, device, batch_size=64, max_len=64):
    model.eval()
    refs, hyps = [], []
    for batch in batches(pairs, batch_size, shuffle=False):
        src, tgt = collate(batch, src_vocab.pad)
        out = model.greedy_decode(src.to(device), tgt_vocab.bos, tgt_vocab.eos, max_len)
        for ref_ids, hyp_ids in zip(tgt.tolist(), out.tolist()):
            refs.append(tgt_vocab.decode(ref_ids))
            hyps.append(tgt_vocab.decode(hyp_ids))
    exact = sum(r == h for r, h in zip(refs, hyps)) / max(len(refs), 1)
    return corpus_bleu(refs, hyps), exact, list(zip(refs, hyps))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", nargs="*", default=[], help="TSV files with english<TAB>gloss pairs")
    parser.add_argument("--aslg-pc12", action="store_true", help="also download and use ASLG-PC12")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--ff", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--max-len", type=int, default=64)
    parser.add_argument("--val-split", type=float, default=0.1)
    parser.add_argument("--min-freq", type=int, default=1)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args(argv)

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    raw = []
    for path in args.data:
        raw.extend(load_tsv(path))
    if args.aslg_pc12:
        raw.extend(load_aslg_pc12())
    if not raw:
        parser.error("no training data: pass --data and/or --aslg-pc12")

    random.shuffle(raw)
    n_val = max(1, int(len(raw) * args.val_split)) if len(raw) > 20 else 0
    val_raw, train_raw = raw[:n_val], raw[n_val:]

    src_tok = [tokenize_english(e) for e, _ in train_raw]
    tgt_tok = [tokenize_gloss(g) for _, g in train_raw]
    src_vocab = Vocab.build(src_tok, args.min_freq)
    tgt_vocab = Vocab.build(tgt_tok, args.min_freq)

    def encode(pairs):
        return [
            (src_vocab.encode(tokenize_english(e), args.max_len), tgt_vocab.encode(tokenize_gloss(g), args.max_len))
            for e, g in pairs
        ]

    train, val = encode(train_raw), encode(val_raw)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = {
        "src_vocab": len(src_vocab),
        "tgt_vocab": len(tgt_vocab),
        "d_model": args.d_model,
        "nhead": args.heads,
        "num_layers": args.layers,
        "dim_feedforward": args.ff,
        "dropout": args.dropout,
        "pad_idx": src_vocab.pad,
    }
    model = GlossTransformer(**config).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    loss_fn = nn.CrossEntropyLoss(ignore_index=tgt_vocab.pad, label_smoothing=0.1)
    params = sum(p.numel() for p in model.parameters())
    print(f"train={len(train)} val={len(val)} src_vocab={len(src_vocab)} tgt_vocab={len(tgt_vocab)} "
          f"params={params/1e6:.2f}M device={device}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        started, total, count = time.time(), 0.0, 0
        for batch in batches(train, args.batch_size, shuffle=True):
            src, tgt = collate(batch, src_vocab.pad)
            src, tgt = src.to(device), tgt.to(device)
            logits = model(src, tgt[:, :-1])
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1))
            optim.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            total += loss.item() * len(batch)
            count += len(batch)
        msg = f"epoch {epoch:3d}  loss {total / count:.3f}  {time.time() - started:.1f}s"
        if val and (epoch % max(1, args.epochs // 10) == 0 or epoch == args.epochs):
            bleu, exact, _ = evaluate(model, val, src_vocab, tgt_vocab, device, max_len=args.max_len)
            msg += f"  val BLEU {bleu:.1f}  exact {exact:.0%}"
        print(msg, flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "config": config,
            "state_dict": model.state_dict(),
            "src_itos": src_vocab.itos,
            "tgt_itos": tgt_vocab.itos,
            "max_len": args.max_len,
            "trained_on": len(train),
        },
        out,
    )
    print(f"saved {out}")
    if val:
        _, _, samples = evaluate(model, val[:5], src_vocab, tgt_vocab, device, max_len=args.max_len)
        for (e, _), (ref, hyp) in zip(val_raw[:5], samples):
            print(f"  EN  {e}\n  REF {' '.join(ref)}\n  OUT {' '.join(hyp)}")


if __name__ == "__main__":
    main()
