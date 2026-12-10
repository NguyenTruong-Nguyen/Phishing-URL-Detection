"""Metric đánh giá và quy tắc chọn model (lớp dương = Phishing = 1)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)

TIE_THRESHOLD = 0.001


def evaluate_classifier(y_true, y_pred) -> dict:
    """Accuracy, precision, recall, F1 của lớp Phishing và TN/FP/FN/TP."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def select_model(results: dict, threshold: float = TIE_THRESHOLD) -> tuple[str, str]:
    """Chọn model theo quy tắc đã chốt. ``results[name]`` cần có f1, recall, predict_seconds.

    1) F1 phishing cao nhất; 2) chênh F1 <= threshold thì xét recall;
    3) chênh recall <= threshold thì xét thời gian dự đoán nhỏ nhất.
    Trả về (tên model, mô tả quy tắc đã áp dụng).
    """
    if not results:
        raise ValueError("results rỗng")
    best_f1 = max(r["f1"] for r in results.values())
    c1 = [n for n, r in results.items() if best_f1 - r["f1"] <= threshold]
    if len(c1) == 1:
        return c1[0], f"F1 cao nhất ({best_f1:.5f}); không có model nào trong ngưỡng {threshold}."
    best_rec = max(results[n]["recall"] for n in c1)
    c2 = [n for n in c1 if best_rec - results[n]["recall"] <= threshold]
    if len(c2) == 1:
        return c2[0], (f"F1 chênh <= {threshold} giữa {sorted(c1)}; "
                       f"chọn theo recall cao nhất ({best_rec:.5f}).")
    winner = min(c2, key=lambda n: results[n]["predict_seconds"])
    return winner, (f"F1 và recall đều chênh <= {threshold} giữa {sorted(c2)}; "
                    f"chọn theo thời gian dự đoán nhỏ nhất.")
