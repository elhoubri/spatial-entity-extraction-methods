"""Precision, recall and F-measure (seqeval, weighted average)."""
import numpy as np
from seqeval.metrics import f1_score, precision_score, recall_score

from data_loader import IGNORE_INDEX


def align_predictions(predictions, label_ids, inv_label_map):
    preds = np.argmax(predictions, axis=2)
    preds_list, true_list = [], []
    for pred_row, label_row in zip(preds, label_ids):
        keep = label_row != IGNORE_INDEX
        preds_list.append([inv_label_map[int(i)] for i in pred_row[keep]])
        true_list.append([inv_label_map[int(i)] for i in label_row[keep]])
    return preds_list, true_list


def build_compute_metrics(inv_label_map):
    def compute_metrics(p):
        preds, truth = align_predictions(p.predictions, p.label_ids, inv_label_map)
        return {
            "precision": precision_score(truth, preds, average="weighted"),
            "recall": recall_score(truth, preds, average="weighted"),
            "f1": f1_score(truth, preds, average="weighted"),
        }
    return compute_metrics
