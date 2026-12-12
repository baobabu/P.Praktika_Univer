"""Бочаров Вадим Сергеевич. Интеллектуальный анализ и классификация веб-сайтов.

Оценка классификации; положительный класс во всех метриках — фишинг.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, average_precision_score, balanced_accuracy_score, brier_score_loss, confusion_matrix, f1_score, log_loss, precision_score, recall_score, roc_auc_score


def evaluate(y, probability, threshold=.5) -> dict:
    y = np.asarray(y)
    probability = np.asarray(probability)
    predicted = (probability >= threshold).astype(np.int8)
    matrix = confusion_matrix(y, predicted, labels=[0, 1])
    tn, fp, fn, tp = [int(x) for x in matrix.ravel()]
    return {
        "rows": len(y), "threshold": threshold,
        "accuracy": float(accuracy_score(y, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(y, predicted)),
        "precision": float(precision_score(y, predicted, zero_division=0)),
        "recall": float(recall_score(y, predicted, zero_division=0)),
        "f1": float(f1_score(y, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, probability)),
        "pr_auc": float(average_precision_score(y, probability)),
        "log_loss": float(log_loss(y, probability, labels=[0, 1])),
        "brier_score": float(brier_score_loss(y, probability)),
        "specificity": tn / (tn + fp) if tn + fp else 0.0,
        "false_positive_rate": fp / (tn + fp) if tn + fp else 0.0,
        "false_negative_rate": fn / (fn + tp) if fn + tp else 0.0,
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "confusion_labels": ["legitimate", "phishing"],
        "positive_class": "phishing", "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }

