import pytest

from silent_stage.gloss import RuleGlosser, base_form, non_manual, split_sentences


@pytest.fixture
def glosser():
    return RuleGlosser()


@pytest.mark.parametrize(
    "english, gloss",
    [
        ("I love you", "ME LOVE YOU"),
        ("I am going to the store tomorrow.", "TOMORROW ME GO STORE"),
        ("Where do you live?", "YOU LIVE WHERE"),
        ("What is your name?", "YOUR NAME WHAT"),
        ("I don't want to lose you tonight", "TONIGHT ME NOT WANT LOSE YOU"),
        ("Thank you so much!", "THANK-YOU MUCH"),
        ("We were dancing in the rain yesterday", "YESTERDAY WE DANCE IN RAIN"),
    ],
)
def test_rule_glosser(glosser, english, gloss):
    assert " ".join(glosser.gloss(english)) == gloss


@pytest.mark.parametrize(
    "word, base",
    [("running", "run"), ("dancing", "dance"), ("cried", "cry"), ("loved", "love"),
     ("lights", "light"), ("went", "go"), ("this", "this"), ("listening", "listen")],
)
def test_base_form(word, base):
    assert base_form(word) == base


def test_split_sentences_handles_lyrics():
    text = "Tonight we dance\nUnder the lights. Can you feel it?"
    assert split_sentences(text) == ["Tonight we dance", "Under the lights.", "Can you feel it?"]


def test_empty_and_filler(glosser):
    assert glosser.gloss("") == []
    assert glosser.gloss("ooh la la, yeah") == []


def test_non_manual_markers():
    g = RuleGlosser()
    wh = "Where do you live?"
    assert set(non_manual(wh, g.gloss(wh))) == {"whq"}
    yn = "Are you ready?"
    assert set(non_manual(yn, g.gloss(yn))) == {"ynq"}
    neg = "I do not know"
    tokens = g.gloss(neg)
    assert non_manual(neg, tokens)[tokens.index("NOT")] == "neg"
    assert non_manual("Yes", ["YES"]) == ["aff"]
    assert set(non_manual("I love you.", ["ME", "LOVE", "YOU"])) == {None}
