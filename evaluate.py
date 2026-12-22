"""Shared loading + evaluation helpers for all four models.

Every model notebook does:
    from evaluate import *
    P, R = project_paths()
    ... train ...
    evaluate("Random Forest", "ML", y_test, prob_test, rpm_test, rec_test, CLASSES, R / "random_forest", train_time, infer_time)
    cross_speed(...)            # optional generalization test

All results go to <PROJECT_ROOT>/results/<model>/ and are collected by 06_comparison.ipynb.
"""
import os, sys, json, time, random
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, f1_score,
                             confusion_matrix, roc_curve, roc_auc_score, classification_report)

sns.set_theme(style="whitegrid", context="notebook")
SPEEDS = [500, 1000, 2000, 3000]


# ----------------------------------------------------------------------------- paths & data
def project_paths():
    """(processed_dir, results_dir). PROJECT_ROOT env var overrides the Colab default."""
    in_colab = "google.colab" in sys.modules
    default = "/content/drive/MyDrive/rotating_fault_project" if in_colab else "."
    root = Path(os.environ.get("PROJECT_ROOT", default))
    P, R = root / "processed", root / "results"
    assert (P / "meta" / "label_map.json").exists(), f"Run 01_preprocessing first: {P} not found"
    R.mkdir(parents=True, exist_ok=True)
    return P, R


def load_meta(P):
    label_map = json.load(open(P / "meta" / "label_map.json"))
    classes = [c for c, _ in sorted(label_map.items(), key=lambda kv: kv[1])]
    features = json.load(open(P / "meta" / "feature_columns.json"))
    return classes, features


def load_ml(P, scaled=False):
    """dict split -> DataFrame (meta columns + features)."""
    suffix = "_features_scaled.csv" if scaled else "_features.csv"
    return {s: pd.read_csv(P / "ml" / f"{s}{suffix}") for s in ["train", "val", "test"]}


def load_dl(P):
    """dict split -> dict(X, y, y_binary, rpm, record_id, window_idx)."""
    out = {}
    for s in ["train", "val", "test"]:
        with np.load(P / "dl" / f"{s}.npz") as d:
            out[s] = {k: d[k] for k in d.files}
    return out


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import tensorflow as tf
        tf.keras.utils.set_random_seed(seed)
    except ImportError:
        pass


def take(X, mask):
    return X.loc[mask].reset_index(drop=True) if isinstance(X, pd.DataFrame) else X[mask]


# ----------------------------------------------------------------------------- evaluation
def evaluate(model_name, model_type, y_true, y_prob, rpm, record_id, classes, out_dir,
             train_time_s=None, infer_time_s=None, extra=None, show=True):
    """Compute every metric in the project plan, save metrics.json / predictions.csv / figures."""
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    rpm = np.asarray(rpm)
    K = len(classes)
    y_pred = y_prob.argmax(1)

    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    try:
        auc_macro = roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro", labels=list(range(K)))
    except ValueError:
        auc_macro = float("nan")

    # Binary view: normal vs any fault
    n_idx = classes.index("normal") if "normal" in classes else 0
    yb, pb = (y_true != n_idx).astype(int), 1 - y_prob[:, n_idx]
    yb_pred = (y_pred != n_idx).astype(int)
    try:
        auc_bin = roc_auc_score(yb, pb)
    except ValueError:
        auc_bin = float("nan")

    # Recording level: average window probabilities per recording
    rec = pd.DataFrame(y_prob).assign(record_id=np.asarray(record_id).astype(str), y=y_true)
    g = rec.groupby("record_id")
    rec_true = g["y"].first().values
    rec_pred = g[list(range(K))].mean().values.argmax(1)

    # Per speed
    per_speed = {}
    for s in sorted(np.unique(rpm)):
        m = rpm == s
        per_speed[str(int(s))] = {"accuracy": accuracy_score(y_true[m], y_pred[m]),
                                  "f1_macro": f1_score(y_true[m], y_pred[m], average="macro", zero_division=0),
                                  "n": int(m.sum())}

    cm = confusion_matrix(y_true, y_pred, labels=list(range(K)))
    metrics = {
        "model": model_name, "type": model_type,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": p, "recall_macro": r, "f1_macro": f,
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "auc_macro_ovr": auc_macro,
        "binary_accuracy": accuracy_score(yb, yb_pred),
        "binary_f1": f1_score(yb, yb_pred, zero_division=0),
        "binary_auc": auc_bin,
        "record_accuracy": accuracy_score(rec_true, rec_pred),
        "record_f1_macro": f1_score(rec_true, rec_pred, average="macro", zero_division=0),
        "train_time_s": train_time_s,
        "infer_time_ms_per_window": None if infer_time_s is None else 1000 * infer_time_s / len(y_true),
        "n_test_windows": int(len(y_true)), "n_test_recordings": int(len(rec_true)),
        "per_speed": per_speed,
        "per_class": classification_report(y_true, y_pred, labels=list(range(K)), target_names=classes,
                                           output_dict=True, zero_division=0),
        "confusion_matrix": cm.tolist(),
        "classes": classes,
    }
    if extra:
        metrics.update(extra)
    json.dump(metrics, open(out / "metrics.json", "w"), indent=2, default=float)

    pred = pd.DataFrame({"record_id": np.asarray(record_id).astype(str), "rpm": rpm, "y_true": y_true, "y_pred": y_pred})
    for k, c in enumerate(classes):
        pred[f"p_{c}"] = y_prob[:, k]
    pred.to_csv(out / "predictions.csv", index=False)

    _plot_confusion(cm, classes, model_name, out / "confusion_matrix.png", show)
    _plot_roc(y_true, y_prob, classes, model_name, auc_macro, out / "roc_curves.png", show)
    _plot_per_speed(per_speed, model_name, out / "per_speed.png", show)

    print(f"\n=== {model_name} — test set ({len(y_true):,} windows, {len(rec_true)} recordings) ===")
    print(f"Accuracy {metrics['accuracy']:.4f} | Precision {p:.4f} | Recall {r:.4f} | F1 {f:.4f} | AUC {auc_macro:.4f}")
    print(f"Normal-vs-fault: acc {metrics['binary_accuracy']:.4f}, AUC {auc_bin:.4f} | Recording-level acc {metrics['record_accuracy']:.4f}")
    if train_time_s is not None:
        print(f"Training time {train_time_s:.1f}s | inference {metrics['infer_time_ms_per_window']:.3f} ms/window")
    print("Per speed F1:", {k: round(v["f1_macro"], 4) for k, v in per_speed.items()})
    print(classification_report(y_true, y_pred, labels=list(range(K)), target_names=classes, digits=4, zero_division=0))
    return metrics


def _finish(path, show):
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.show() if show else plt.close()


def _plot_confusion(cm, classes, name, path, show):
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    annot = np.array([[f"{cmn[i, j]:.2f}\n({cm[i, j]})" if cm[i, j] else "" for j in range(len(classes))]
                      for i in range(len(classes))])
    fig, ax = plt.subplots(figsize=(9, 7.5))
    sns.heatmap(cmn, annot=annot, fmt="", cmap="Blues", vmin=0, vmax=1, xticklabels=classes, yticklabels=classes,
                cbar_kws={"label": "row-normalized"}, ax=ax, annot_kws={"fontsize": 8})
    ax.set(xlabel="Predicted", ylabel="True", title=f"{name} — confusion matrix (test)")
    ax.tick_params(axis="x", rotation=40)
    _finish(path, show)


def _plot_roc(y_true, y_prob, classes, name, auc_macro, path, show):
    fig, ax = plt.subplots(figsize=(7, 6))
    for k, c in enumerate(classes):
        yk = (y_true == k).astype(int)
        if yk.min() == yk.max():
            continue
        fpr, tpr, _ = roc_curve(yk, y_prob[:, k])
        ax.plot(fpr, tpr, lw=1.2, label=f"{c} (AUC {roc_auc_score(yk, y_prob[:, k]):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set(xlabel="False positive rate", ylabel="True positive rate",
           title=f"{name} — one-vs-rest ROC (macro AUC {auc_macro:.3f})")
    ax.legend(fontsize=8, loc="lower right")
    _finish(path, show)


def _plot_per_speed(per_speed, name, path, show):
    s = pd.DataFrame(per_speed).T[["accuracy", "f1_macro"]]
    ax = s.plot.bar(figsize=(7, 4), rot=0)
    ax.set(xlabel="Nominal RPM", ylabel="score", title=f"{name} — test performance per speed",
           ylim=(max(0, s.values.min() - 0.1), 1.0))
    for cont in ax.containers:
        ax.bar_label(cont, fmt="%.3f", fontsize=8)
    _finish(path, show)


# ----------------------------------------------------------------------------- cross-speed generalization
def cross_speed(model_name, fit_predict, X, y, rpm, out_dir, speeds=None, show=True):
    """Leave-one-speed-out: train on the train split of the other speeds (early-stop on their val split),
    test on the test split of the held-out speed. No recording is ever in two roles.

    X, y, rpm: dicts with keys train/val/test. fit_predict(X_tr, y_tr, X_va, y_va, X_te) -> class probabilities.
    """
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    speeds = speeds or sorted(np.unique(rpm["test"]).tolist())
    rows = []
    for s in speeds:
        mtr, mva, mte = rpm["train"] != s, rpm["val"] != s, rpm["test"] == s
        t0 = time.time()
        prob = fit_predict(take(X["train"], mtr), y["train"][mtr], take(X["val"], mva), y["val"][mva], take(X["test"], mte))
        yp = np.asarray(prob).argmax(1)
        yt = y["test"][mte]
        rows.append({"model": model_name, "held_out_rpm": int(s), "accuracy": accuracy_score(yt, yp),
                     "f1_macro": f1_score(yt, yp, average="macro", zero_division=0), "time_s": time.time() - t0})
        print(f"  held-out {s} RPM -> acc {rows[-1]['accuracy']:.4f}, F1 {rows[-1]['f1_macro']:.4f}")
    df = pd.DataFrame(rows)
    df.to_csv(out / "cross_speed.csv", index=False)
    ax = df.plot.bar(x="held_out_rpm", y=["accuracy", "f1_macro"], figsize=(7, 4), rot=0)
    ax.set(xlabel="Held-out speed (RPM), trained on the other three", ylabel="score", ylim=(0, 1.05),
           title=f"{model_name} — cross-speed generalization")
    for cont in ax.containers:
        ax.bar_label(cont, fmt="%.3f", fontsize=8)
    _finish(out / "cross_speed.png", show)
    print(f"Mean cross-speed F1: {df['f1_macro'].mean():.4f}")
    return df


def save_latex(df, path, caption, label):
    """Write a LaTeX table for Overleaf (booktabs). Works with or without jinja2."""
    try:
        tex = df.to_latex(caption=caption, label=label, float_format="%.4f")
    except ImportError:
        cols = [str(df.index.name or "")] + [str(c) for c in df.columns]
        esc = lambda v: (f"{v:.4f}" if isinstance(v, (float, np.floating)) else str(v)).replace("_", r"\_").replace("%", r"\%")
        rows = [" & ".join(esc(v) for v in [i] + list(r)) + r" \\" for i, r in zip(df.index, df.values)]
        tex = "\n".join([r"\begin{table}", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
                         r"\begin{tabular}{l" + "r" * len(df.columns) + "}", r"\toprule",
                         " & ".join(esc(c) for c in cols) + r" \\", r"\midrule", *rows,
                         r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    Path(path).write_text(tex)
    return tex


def plot_history(history, name, out_dir, show=True):
    h = pd.DataFrame(history.history)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    h[[c for c in ["loss", "val_loss"] if c in h]].plot(ax=axes[0], title=f"{name} — loss")
    h[[c for c in ["accuracy", "val_accuracy"] if c in h]].plot(ax=axes[1], title=f"{name} — accuracy")
    for a in axes:
        a.set_xlabel("epoch")
    _finish(Path(out_dir) / "training_history.png", show)
