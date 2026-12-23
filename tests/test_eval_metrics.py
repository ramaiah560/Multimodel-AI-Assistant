import math

from eval.metrics import (
    accuracy_by,
    cer,
    corpus_wer,
    latency_summary,
    numeric_match,
    parse_markdown_table,
    table_scores,
    wer,
)


def test_wer_and_cer():
    assert wer("the cat sat", "the cat sat") == 0
    assert math.isclose(wer("the cat sat on the mat", "the cat sat on mat"), 1 / 6)
    assert wer("Hello, World!", "hello world") == 0     # normalisation
    assert cer("abc", "abd") == 1 / 3
    assert math.isclose(corpus_wer([("a b c d", "a b c d"), ("e f", "e x")]), 1 / 6)


GOLD = "| Model | Top-1 |\n|---|---|\n| ResNet-18 | 69.8% |\n| ResNet-50 | 76.1% |"


def test_table_parsing_and_scores():
    assert parse_markdown_table(GOLD)[2] == ["resnet-50", "76.1%"]
    assert table_scores(GOLD, GOLD) == {"cell_f1": 1.0, "content_f1": 1.0, "shape_match": 1.0}
    wrong = GOLD.replace("76.1%", "71.6%")
    s = table_scores(wrong, GOLD)
    assert 0.8 < s["cell_f1"] < 1.0 and s["shape_match"] == 1.0
    shifted = "| Extra header | |\n" + GOLD   # cells shifted one row down
    s = table_scores(shifted, GOLD)
    assert s["cell_f1"] < 0.5 < s["content_f1"]


def test_numeric_match():
    assert numeric_match("76.1%", "ResNet-50 reaches 76.1% top-1 [S2].") is True
    assert numeric_match("$1,250.00", "The invoice total is 1250 dollars.") is True
    assert numeric_match("76.1%", "It is about 70%.") is False
    assert numeric_match("Around epoch 15 when loss flattens", "epoch 15") is None  # judge instead


def test_accuracy_and_latency():
    acc = accuracy_by([{"modality": "chart", "correct": True}, {"modality": "chart", "correct": False},
                       {"modality": "audio", "correct": True}])
    assert acc["chart"]["accuracy"] == 0.5 and acc["overall"]["n"] == 3
    lat = latency_summary([100, 200, 300, 400, 1000])
    assert lat["p50"] == 300 and lat["p95"] == 880.0
