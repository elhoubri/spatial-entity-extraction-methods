"""
Evaluation metrics for spatial entity extraction: Precision, Recall and F-measure.

The metrics are calculated from manually counted entities:

- True Positives (TP): spatial entities correctly extracted by the model
  and present in the reference dataset.
- False Positives (FP): spatial entities extracted by the model
  but absent from the reference dataset.
- False Negatives (FN): spatial entities present in the reference dataset
  but not extracted by the model.

Precision = TP / (TP + FP)
Recall = TP / (TP + FN)
F-measure = 2 * (Precision * Recall) / (Precision + Recall)
"""

    
