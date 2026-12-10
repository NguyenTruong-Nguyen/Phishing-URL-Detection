from src.evaluation import evaluate_classifier, select_model


def test_metrics():
    m = evaluate_classifier([0, 0, 1, 1], [0, 1, 1, 0])
    assert (m["tn"], m["fp"], m["fn"], m["tp"]) == (1, 1, 1, 1)
    assert m["f1"] == 0.5 and m["accuracy"] == 0.5


def _r(f1, rec, t):
    return {"f1": f1, "recall": rec, "predict_seconds": t}


def test_select_by_f1():
    assert select_model({"A": _r(0.99, 0.9, 5), "B": _r(0.95, 0.99, 1)})[0] == "A"


def test_select_by_recall_when_f1_tied():
    assert select_model({"A": _r(0.9900, 0.980, 5), "B": _r(0.9895, 0.990, 9)})[0] == "B"


def test_select_by_time_when_all_tied():
    assert select_model({"A": _r(0.9900, 0.9900, 5), "B": _r(0.9895, 0.9895, 1)})[0] == "B"


def test_f1_gap_just_above_threshold_not_tied():
    assert select_model({"A": _r(0.9900, 0.9, 5), "B": _r(0.9889, 0.99, 1)})[0] == "A"
