"""English text -> ASL gloss.

Two engines share one interface (``gloss(sentence) -> list[str]``):

* ``TransformerGlosser`` - the seq2seq Transformer in ``silent_stage.nmt``,
  used automatically once a trained checkpoint exists.
* ``RuleGlosser`` - a transparent rule-based fallback that applies common
  ASL gloss conventions:
    - drop articles, forms of "to be" and dummy "do"
    - move time expressions (YESTERDAY, TOMORROW...) to the front
    - move WH-question words to the end of the question
    - mark negation with NOT and keep content words in their base form
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Protocol

CONTRACTIONS = {
    "can't": "can not",
    "cannot": "can not",
    "won't": "will not",
    "shan't": "shall not",
    "ain't": "is not",
    "i'm": "i am",
    "let's": "let us",
}
SUFFIX_CONTRACTIONS = [("n't", " not"), ("'re", " are"), ("'ve", " have"), ("'ll", " will"), ("'d", " would")]

DROP = {
    "a", "an", "the", "am", "is", "are", "was", "were", "be", "been", "being",
    "to", "of", "do", "does", "did", "so", "just", "oh", "ooh", "yeah", "la", "na",
}
TIME_WORDS = {
    "yesterday", "today", "tomorrow", "tonight", "now", "later", "soon",
    "always", "forever", "morning", "night", "before", "after",
}
WH_WORDS = {"what", "where", "when", "why", "who", "how", "which"}
PRONOUNS = {
    "i": "ME", "me": "ME", "my": "MY", "mine": "MY", "myself": "MYSELF",
    "you": "YOU", "your": "YOUR", "yours": "YOUR", "yourself": "YOURSELF",
    "he": "HE", "him": "HE", "his": "HIS", "she": "SHE", "her": "HER",
    "we": "WE", "us": "WE", "our": "OUR", "they": "THEY", "them": "THEY",
    "their": "THEIR", "it": "IT", "its": "ITS",
}
NEGATIONS = {"not", "no", "never", "nothing"}
IRREGULAR = {
    "went": "go", "gone": "go", "going": "go", "goes": "go",
    "saw": "see", "seen": "see", "came": "come", "made": "make",
    "felt": "feel", "knew": "know", "known": "know", "thought": "think",
    "told": "tell", "said": "say", "says": "say", "had": "have", "has": "have",
    "got": "get", "gave": "give", "given": "give", "took": "take", "taken": "take",
    "ran": "run", "sang": "sing", "sung": "sing", "wrote": "write", "fell": "fall",
    "left": "leave", "lost": "lose", "found": "find", "heard": "hear",
    "children": "child", "people": "people", "men": "man", "women": "woman",
    "hearts": "heart", "dreams": "dream", "eyes": "eye", "lights": "light",
}
MULTIWORD = {("thank", "you"): "THANK-YOU", ("thank", "u"): "THANK-YOU", ("a", "lot"): "MANY"}
NO_STEM = {"this", "is", "was", "has", "his", "its", "us", "yes", "always", "sometimes",
           "nothing", "everything", "something", "morning", "evening", "sing", "ring",
           "thing", "king", "spring", "bring", "need", "feed", "seed", "speed", "red", "bed"}


class Glosser(Protocol):
    name: str

    def gloss(self, sentence: str) -> list[str]: ...


def expand(text: str) -> str:
    text = text.lower().replace("’", "'")
    for full, repl in CONTRACTIONS.items():
        text = re.sub(rf"\b{re.escape(full)}\b", repl, text)
    for suffix, repl in SUFFIX_CONTRACTIONS:
        text = text.replace(suffix, repl)
    text = re.sub(r"\b(\w+)'s\b", r"\1", text)  # possessive / "is": keep the noun
    return text


VOWELS = set("aeiou")


def _restore_e(stem: str) -> str:
    """Put back a silent e removed with -ing/-ed: danc -> dance, lov -> love."""
    if stem.endswith(("c", "v", "z")) or stem.endswith(("us", "ys")):
        return stem + "e"
    if (
        3 <= len(stem) <= 5
        and stem[-1] in "kmlnpt"
        and stem[-2] in VOWELS
        and stem[-3] not in VOWELS
        and not (stem[-1] == "n" and stem[-2] == "e")
    ):
        return stem + "e"  # mak -> make, smil -> smile, shin -> shine
    return stem


def _undouble(stem: str) -> str | None:
    if len(stem) > 2 and stem[-1] == stem[-2] and stem[-1] not in "lsz":
        return stem[:-1]  # running -> run, planned -> plan
    return None


def base_form(word: str) -> str:
    if word in IRREGULAR:
        return IRREGULAR[word]
    if word in NO_STEM or len(word) <= 3:
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("ing") and len(word) > 5:
        stem = word[:-3]
        return _undouble(stem) or _restore_e(stem)
    if word.endswith("ed") and len(word) > 4:
        stem = word[:-2]
        if stem.endswith("i"):
            return stem[:-1] + "y"
        return _undouble(stem) or _restore_e(stem)
    if word.endswith("s") and not word.endswith(("ss", "us", "is")) and len(word) > 3:
        return word[:-1]
    return word


def split_sentences(text: str) -> list[str]:
    """Split lyrics or prose into short lines (one line = one signed phrase)."""
    parts = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    return [p.strip() for p in parts if p.strip()]


class RuleGlosser:
    name = "rules"

    def gloss(self, sentence: str) -> list[str]:
        is_question = sentence.strip().endswith("?")
        words = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", expand(sentence))
        # Join multi-word signs first.
        merged: list[str] = []
        i = 0
        while i < len(words):
            pair = tuple(words[i : i + 2])
            if pair in MULTIWORD:
                merged.append(MULTIWORD[pair])
                i += 2
                continue
            merged.append(words[i])
            i += 1

        time, wh, body = [], [], []
        for word in merged:
            if word.isupper():  # already a gloss (multi-word sign)
                body.append(word)
            elif word in TIME_WORDS:
                time.append(word.upper())
            elif word in WH_WORDS:
                wh.append(word.upper())
            elif word in NEGATIONS:
                body.append("NOT" if word in {"not", "no"} else word.upper())
            elif word in PRONOUNS:
                body.append(PRONOUNS[word])
            elif word in DROP:
                continue
            else:
                body.append(base_form(word).upper())

        tokens = time + body
        if is_question or wh:
            tokens += wh
        # Collapse immediate repeats ("YOU YOU") but keep intentional ones in lyrics.
        cleaned = [t for k, t in enumerate(tokens) if k == 0 or t != tokens[k - 1] or t in {"NOT"}]
        return cleaned


NEGATION_SIGNS = {"NOT", "NO", "NEVER", "NOTHING", "NONE", "CAN'T", "DON'T", "WON'T"}


def non_manual(sentence: str, tokens: list[str]) -> list[str | None]:
    """Facial grammar for each gloss token, as the avatar's face should show it.

    ASL marks grammar on the face, not only the hands:

    * ``whq``: WH-questions ("Where do you live?") with lowered, drawn-together brows
    * ``ynq``: yes/no questions ("Are you ready?") with raised brows and the head forward
    * ``neg``: negation with a head shake while NOT/NEVER/... is signed
    * ``aff``: affirmation with a nod while YES is signed
    """
    text = sentence.strip().lower()
    words = set(re.findall(r"[a-z]+", text))
    question = None
    if text.endswith("?"):
        question = "whq" if words & WH_WORDS else "ynq"
    marks: list[str | None] = []
    for token in tokens:
        t = token.upper()
        if t in NEGATION_SIGNS:
            marks.append("neg")
        elif t == "YES":
            marks.append("aff")
        else:
            marks.append(question)
    return marks


DEFAULT_CHECKPOINT = Path(__file__).resolve().parent.parent / "models" / "gloss_transformer.pt"


def get_glosser(checkpoint: str | Path | None = None) -> Glosser:
    """Use the trained Transformer when its checkpoint exists, else the rules."""
    path = Path(checkpoint or os.environ.get("SILENT_STAGE_GLOSS_MODEL", DEFAULT_CHECKPOINT))
    if path.is_file():
        try:
            from .nmt.translate import TransformerGlosser

            return TransformerGlosser(path)
        except ImportError:  # torch not installed
            pass
    return RuleGlosser()
