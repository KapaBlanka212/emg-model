import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from emg.experiment import score_model
from emg.metrics import metrics, subject_scores

REPORT_METRICS = ["macro_f1", "macro_precision", "macro_recall", "macro_fpr",
                  "accuracy", "rest_false_activation", "motion_to_rest"]


def rest_threshold(dataset, scores, limit):
    if not 0 < limit < 1:
        raise ValueError("Лимит ложных активаций должен быть от 0 до 1.")
    rest = dataset.labels == 0
    if not rest.any():
        return None
    margin = (scores[:, 1:].max(1) - scores[:, 0])[rest]
    _, groups, counts = np.unique(dataset.subjects[rest], return_inverse=True, return_counts=True)
    order = np.argsort(margin)
    cumulative = np.cumsum(1.0 / counts[groups[order]])
    boundary = float(margin[order[np.searchsorted(cumulative, (1.0 - limit) * cumulative[-1])]])
    next_values = margin[margin > boundary]
    if len(next_values):
        return (boundary + float(next_values.min())) / 2
    return boundary + 1e-5 * max(1.0, abs(boundary))


def predict_labels(scores, threshold=None):
    if threshold is None:
        return scores.argmax(1)
    margin = scores[:, 1:].max(1) - scores[:, 0]
    return np.where(margin > threshold, scores[:, 1:].argmax(1) + 1, 0)


def score_rows(name, test, scores, val, val_scores, n_classes, limit):
    threshold = rest_threshold(val, val_scores, limit)
    policies = {"argmax": None}
    if threshold is not None:
        policies["rest_limit"] = threshold
    by_subject, by_class = [], []
    for policy, cutoff in policies.items():
        pred = predict_labels(scores, cutoff)
        by_subject.append(subject_scores(test, pred, n_classes)
                          .assign(variant=name, decision=policy, threshold=cutoff))
        m = metrics(test.labels, pred, n_classes)
        by_class.append(pd.DataFrame({"variant": name, "decision": policy, "class_id": range(n_classes),
                                          "support": m["support"], "f1": m["per_class_f1"],
                                          "precision": m["per_class_precision"], "recall": m["per_class_recall"],
                                          "fpr": m["per_class_fpr"]}))
    return pd.concat(by_subject, ignore_index=True), pd.concat(by_class, ignore_index=True)


def compare_run(run, *, personal=False):
    if personal:
        test, val = run.data.dataset("personal_test"), run.data.dataset("personal_val")
    else:
        test, val = run.data.dataset("test"), run.data.dataset("val")
    test_loader, val_loader = run.loader(test), run.loader(val)
    rows, classes = [], []
    for name in run.models:
        model, spec = run.load_model(name)
        result = score_rows(name, test, score_model(model, spec, test_loader, run), val,
                            score_model(model, spec, val_loader, run), run.n_classes, run.config["rest_fa_limit"])
        by_person, by_class = result
        rows.append(by_person)
        classes.append(by_class)
    rows = pd.concat(rows, ignore_index=True)
    table = rows.groupby(["variant", "decision"])[REPORT_METRICS].mean()
    report = "comparison_held_out" if personal else "comparison"
    rows.to_csv(run.path / f"{report}_by_subject.csv", index=False)
    pd.concat(classes, ignore_index=True).to_csv(run.path / f"{report}_by_class.csv", index=False)
    table.to_csv(run.path / f"{report}.csv")
    return table


def plot_comparison(run, table, *, personal=False):
    ylabel = f"Macro-F1 · S{run.data.target}" if personal else "Macro-F1 по участникам"
    chart = table.macro_f1.unstack("decision").plot.bar(ylabel=ylabel,
                                                       xlabel="Модель", rot=20, ylim=(0, 1))
    chart.figure.tight_layout()
    report = "comparison_held_out" if personal else "comparison"
    chart.figure.savefig(run.path / f"{report}.png", dpi=150)
    plt.show()


def plot_learning_curves(run):
    fig, ax = plt.subplots(figsize=(8, 4))
    for name in run.models:
        history = pd.read_csv(run.path / "models" / name / "history.csv")
        if "epoch" in history:
            ax.plot(history.epoch, history.val_subject_macro_f1, label=name)
    ax.set(xlabel="Эпоха", ylabel="Macro-F1 по участникам · val")
    if ax.lines:
        ax.legend()
    fig.tight_layout()
    fig.savefig(run.path / "learning_curves.png", dpi=150)
    plt.show()
