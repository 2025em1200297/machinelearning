"""Imbalance-aware classification metrics."""
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, precision_score, recall_score, f1_score, confusion_matrix, accuracy_score

def recall_at_precision(y, scores, minimum=.70):
    p, r, thresholds = precision_recall_curve(y, scores)
    # Thresholded points only; exclude the terminal predict-none endpoint.
    eligible = np.flatnonzero(p[:-1] >= minimum)
    return float(r[eligible].max()) if len(eligible) else 0.0

def metrics(y, prob, threshold):
    pred = (np.asarray(prob) >= threshold).astype(int)
    return {'pr_auc_average_precision':float(average_precision_score(y, prob)),
            'recall_at_precision_0_70':recall_at_precision(y,prob),
            'f1_macro':float(f1_score(y,pred,average='macro',zero_division=0)),
            'precision_churn':float(precision_score(y,pred,zero_division=0)),
            'recall_churn':float(recall_score(y,pred,zero_division=0)),
            'accuracy_context_only':float(accuracy_score(y,pred)),
            'confusion_matrix_tn_fp_fn_tp':confusion_matrix(y,pred,labels=[0,1]).ravel().tolist()}
