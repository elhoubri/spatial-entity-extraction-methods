"""Precision, recall and F-measure from manually counted entities.

TP: correct extracted entities, FP: wrong extracted entities,
FN: reference entities that were missed.
"""
import argparse


def compute_metrics(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    total = precision + recall
    f_measure = 2 * precision * recall / total if total else 0.0
    return precision, recall, f_measure


def main():
    parser = argparse.ArgumentParser()
    for name in ("tp", "fp", "fn"):
        parser.add_argument(f"--{name}", type=int, required=True)
    args = parser.parse_args()

    precision, recall, f_measure = compute_metrics(args.tp, args.fp, args.fn)
    print(f"Precision: {precision:.4f}\nRecall:    {recall:.4f}\nF-measure: {f_measure:.4f}")


if __name__ == "__main__":
    main()
