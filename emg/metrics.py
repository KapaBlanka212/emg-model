import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    multilabel_confusion_matrix,
    precision_recall_fscore_support,
)


def metrics(y, pred, n_classes):
    y, pred = np.asarray(y), np.asarray(pred).reshape(-1)
    ids = np.arange(n_classes)
    p,r,f,n = precision_recall_fscore_support(y,pred,labels=ids,zero_division=0)
    tn,fp,_fn,_tp = multilabel_confusion_matrix(y,pred,labels=ids).reshape(-1,4).T
    fpr = np.divide(fp,tn+fp,out=np.full(n_classes,np.nan),where=tn+fp>0)
    rates = confusion_matrix(y!=0,pred!=0,labels=[False,True], normalize="true")
    return {"macro_f1": float(f.mean()), "macro_precision": float(p.mean()), "macro_recall": float(r.mean()),
                "accuracy": accuracy_score(y,pred), "macro_fpr": float(np.nanmean(fpr)), "rest_false_activation": rates[0,1],
                "motion_to_rest": rates[1,0], "per_class_f1": f, "per_class_precision": p, "per_class_recall": r,
                "per_class_fpr": fpr, "support": n, "confusion": confusion_matrix(y,pred,labels=ids)}

def subject_scores(ds, pred, n_classes):
    rows = []
    for subject in np.unique(ds.subjects):
        mask = ds.subjects == subject
        scores = metrics(ds.labels[mask], pred[mask], n_classes)
        rows.append(dict(subject=int(subject), **{k:v for k,v in scores.items() if np.isscalar(v)}))
    return pd.DataFrame(rows)


def log_comparison_metrics(tracker, prefix, table):
    columns = ["macro_f1"]
    if "delta_vs_fp32" in table:
        columns.append("delta_vs_fp32")
    tracker.log_metrics({
        f"{prefix}/{variant}/{decision}/{metric}": row[metric]
        for (variant, decision), row in table.iterrows()
        for metric in columns
    })
