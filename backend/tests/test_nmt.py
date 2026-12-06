from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from silent_stage.gloss import get_glosser  # noqa: E402
from silent_stage.nmt.train import corpus_bleu, main as train_main  # noqa: E402

SAMPLE = Path(__file__).resolve().parent.parent / "data" / "parallel" / "sample.tsv"


def test_bleu():
    assert corpus_bleu([["A", "B", "C", "D"]], [["A", "B", "C", "D"]]) == pytest.approx(100.0)
    assert corpus_bleu([["A", "B", "C", "D"]], [["X", "Y"]]) < 30


def test_train_and_load(tmp_path):
    out = tmp_path / "model.pt"
    train_main(["--data", str(SAMPLE), "--epochs", "40", "--d-model", "64", "--ff", "128",
                "--layers", "2", "--batch-size", "16", "--lr", "2e-3", "--val-split", "0", "--out", str(out)])
    glosser = get_glosser(out)
    assert glosser.name == "transformer"
    assert glosser.gloss("I love you.") == ["ME", "LOVE", "YOU"]
