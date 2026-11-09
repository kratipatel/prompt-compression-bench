import importlib.util
import pytest
from src.eval import metrics
from src.eval.metrics import score_qa, score_sum, normalize_answer

HAS_BERT = importlib.util.find_spec("bert_score") is not None and importlib.util.find_spec("torch") is not None


def test_identical_is_perfect():
    assert score_qa("Paris", "Paris") == {"em": 1.0, "f1": 1.0}


def test_normalization_articles_punct_case():
    assert normalize_answer("The  Eiffel Tower!") == "eiffel tower"
    assert score_qa("the eiffel tower.", "Eiffel Tower")["em"] == 1.0


def test_disjoint_is_zero():
    assert score_qa("London", "Paris") == {"em": 0.0, "f1": 0.0}


def test_partial_f1():
    # pred 2 tokens, gold 3 tokens, 2 overlap -> P=1, R=2/3 -> F1=0.8
    s = score_qa("new york", "new york city")
    assert s["em"] == 0.0 and s["f1"] == pytest.approx(0.8)


def test_multi_reference_takes_best():
    s = score_qa("NYC", ["New York City", "NYC"])
    assert s == {"em": 1.0, "f1": 1.0}


def test_empty_cases():
    assert score_qa("", "")["f1"] == 1.0
    assert score_qa("", "Paris")["f1"] == 0.0
    assert score_qa("Paris", "")["f1"] == 0.0


def test_repeated_tokens_counted_once_per_gold_count():
    # pred has "a a" style duplicates; Counter intersection must cap overlap
    assert score_qa("dog dog dog", "dog cat")["f1"] == pytest.approx(0.4)


def test_rouge_identical_and_disjoint(monkeypatch):
    monkeypatch.setattr(metrics, "_bertscore_f1", lambda p, r: 0.0)
    assert score_sum("the cat sat on the mat", "the cat sat on the mat")["rouge_l"] == 1.0
    assert score_sum("alpha beta gamma", "one two three")["rouge_l"] == 0.0
    assert score_sum("", "something")["rouge_l"] == 0.0


def test_rouge_partial_is_between(monkeypatch):
    monkeypatch.setattr(metrics, "_bertscore_f1", lambda p, r: 0.0)
    v = score_sum("the cat sat", "the cat sat on the mat")["rouge_l"]
    assert 0 < v < 1


@pytest.mark.skipif(not HAS_BERT, reason="torch/bert-score not installed")
def test_bertscore_identical_near_one():
    try:
        v = score_sum("The quick brown fox jumps.", "The quick brown fox jumps.")["bertscore"]
    except Exception as e:  # model download blocked
        pytest.skip(f"could not load BERTScore model: {e}")
    assert v > 0.99


def test_unanswerable_matches_not_found():
    assert score_qa("not found", "Unanswerable") == {"em": 1.0, "f1": 1.0}
    assert score_qa("Not found.", "Unanswerable") == {"em": 1.0, "f1": 1.0}
    # answering something when the gold is unanswerable is wrong
    assert score_qa("MLP", "Unanswerable") == {"em": 0.0, "f1": 0.0}


def test_not_found_on_answerable_is_wrong():
    assert score_qa("not found", "Android application") == {"em": 0.0, "f1": 0.0}
