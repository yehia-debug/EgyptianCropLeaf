"""Shared split helper + side-by-side kNN vs CNN evaluation and accuracy delta."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from . import ROOT, classical, cnn


def scan_dataset(root):
    """data/raw/<class>/*.jpg -> (paths, integer labels, sorted class names)."""
    classes = sorted(d.name for d in root.iterdir() if d.is_dir())
    paths, labels = [], []
    for i, c in enumerate(classes):
        for p in sorted((root / c).iterdir()):
            if p.suffix.lower() in classical.EXTS:
                paths.append(p)
                labels.append(i)
    if len(classes) < 2 or not paths:
        raise SystemExit(f"Need >=2 class folders with images under {root}")
    return paths, np.array(labels), classes


def leaf_groups(paths, map_file=ROOT / "data/leaf-map.json"):
    """One group id per image: PlantVillage leaf id if known, else the image is its own leaf."""
    leaf_map = json.loads(map_file.read_text()) if map_file.exists() else {}
    groups = []
    for p in paths:
        # filenames look like <uuid>___<original name>; Target Spot adds a "TgS_" the map lacks
        key = p.stem.split("___")[-1].lower().strip().replace("tgs_", "")
        hits = [v for v in leaf_map.get(key, [])
                if v.split(":::")[0].replace(" ", "_") == p.parent.name]
        groups.append(hits[0] if hits else str(p))
    return groups


def split(paths, labels, val=0.15, test=0.15, seed=42):
    """Deterministic split, stratified by class, keeping every photo of a leaf together.

    Returns {'train'|'val'|'test': (paths, labels)}. Both models use this, so they are
    always scored on the identical test images.
    """
    groups = leaf_groups(paths)
    rng = np.random.default_rng(seed)
    out = {"train": [], "val": [], "test": []}
    for c in np.unique(labels):
        leaves = {}
        for i in np.flatnonzero(labels == c):
            leaves.setdefault(groups[i], []).append(i)
        keys = sorted(leaves)
        rng.shuffle(keys)
        n = int((labels == c).sum())
        want = {"test": max(1, round(test * n)), "val": max(1, round(val * n))}
        have = {"test": 0, "val": 0}
        for k in keys:
            part = next((s for s in want if have[s] < want[s]), "train")
            if part != "train":
                have[part] += len(leaves[k])
            out[part] += leaves[k]
    return {k: ([paths[i] for i in ix], labels[ix]) for k, ix in out.items()}


def metrics(y_true, y_pred, classes):
    ids = range(len(classes))
    per = classification_report(y_true, y_pred, labels=ids, output_dict=True, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "per_class": {c: {m: float(per[str(i)][m]) for m in
                          ("precision", "recall", "f1-score", "support")}
                      for i, c in enumerate(classes)},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=ids).tolist(),
    }


def delta_report(y_true, knn_pred, cnn_pred, classes):
    """Metrics for both models plus accuracy_delta = cnn_acc - knn_acc."""
    knn, net = (metrics(y_true, p, classes) for p in (knn_pred, cnn_pred))
    return {"classes": list(classes), "n_test": len(y_true), "knn": knn, "cnn": net,
            "accuracy_delta": net["accuracy"] - knn["accuracy"]}


def short_name(c):
    return c.split("___")[-1].replace("_", " ")


def save_chart(report, path):
    classes = [short_name(c) for c in report["classes"]]
    x = np.arange(len(classes))
    fig, ax = plt.subplots(2, 2, figsize=(16, 14))
    for j, (key, name) in enumerate((("knn", "Classical kNN"), ("cnn", "Transfer CNN"))):
        r = report[key]
        ax[0, 0].bar(np.arange(2) + (j - 0.5) * 0.35, [r["accuracy"], r["macro_f1"]], 0.35,
                     label=name)
        f1 = [r["per_class"][c]["f1-score"] for c in report["classes"]]
        ax[0, 1].barh(x + (j - 0.5) * 0.4, f1, 0.4, label=name)
        cm = np.array(r["confusion_matrix"])
        a = ax[1, j]
        a.imshow(cm, cmap="Blues")
        a.set_title(f"{name} confusion matrix")
        a.set_xlabel("predicted")
        a.set_ylabel("true")
        a.set_xticks(x, classes, rotation=45, ha="right")
        a.set_yticks(x, classes)
        for (row, col), v in np.ndenumerate(cm):
            a.text(col, row, v, ha="center", va="center", fontsize=8,
                   color="white" if v > cm.max() / 2 else "black")
    ax[0, 0].set_xticks([0, 1], ["accuracy", "macro F1"])
    ax[0, 0].set_ylim(0, 1.05)
    ax[0, 0].set_title(f"Accuracy delta (CNN - kNN) = {report['accuracy_delta']:+.3f}")
    ax[0, 0].legend(loc="lower right")
    ax[0, 1].set_yticks(x, classes)
    ax[0, 1].invert_yaxis()
    ax[0, 1].set_title("F1 per class")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def compare(data_dir, models_dir, out_dir):
    """Score saved kNN + CNN on the held-out test split; write JSON report and chart."""
    paths, labels, classes = scan_dataset(data_dir)
    test_paths, y_test = split(paths, labels)["test"]
    knn = classical.KNNClassifier.load(models_dir / "classical_knn.joblib")
    net, net_classes = cnn.load(models_dir / "transfer_cnn.pt")
    if net_classes != classes:
        raise SystemExit("Class folders changed since the CNN was trained; retrain both models.")
    knn_pred = knn.predict(classical.features_from_paths(test_paths))
    cnn_pred = cnn.predict_paths(net, test_paths).argmax(1)
    report = delta_report(y_test, knn_pred, cnn_pred, classes)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "comparison_report.json").write_text(json.dumps(report, indent=2))
    save_chart(report, out_dir / "comparison_chart.png")
    return report
