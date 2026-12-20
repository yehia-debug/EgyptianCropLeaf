"""CLI: python -m src.cli --train-classical | --train-cnn | --compare | --predict IMG | --watch | --debug"""
import argparse
import csv
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import ROOT, classical, cnn, evaluate


def train_classical(a, parts):
    X = classical.features_from_paths(parts["train"][0])
    clf = classical.KNNClassifier(a.k).train(X, parts["train"][1])
    path = a.models / "classical_knn.joblib"
    clf.save(path)
    print("saved", path)


def train_cnn(a, parts, classes):
    best = cnn.train(parts["train"], parts["val"], classes, a.models / "transfer_cnn.pt", a.epochs)
    print(f"best val accuracy {best:.3f}")


def load_classifier(models):
    """Load both models once -> function(image path) -> (knn label, conf, cnn label, conf)."""
    knn = classical.KNNClassifier.load(models / "classical_knn.joblib")
    net, names = cnn.load(models / "transfer_cnn.pt")

    def classify(path):
        img = classical.load_image(path)
        p_knn = knn.predict_proba(classical.extract_features(img)[None])[0]
        p_cnn = cnn.predict_proba(net, [img])[0]
        return (names[p_knn.argmax()], float(p_knn.max()),
                names[p_cnn.argmax()], float(p_cnn.max()))

    return classify


def show(result):
    knn, p_knn, net, p_net = result
    print(f"Classical kNN: {knn} ({p_knn:.1%})\nTransfer CNN: {net} ({p_net:.1%})")


def scan_inbox(inbox, seen, classify):
    """Analyse each image not yet in `seen` and append it to inbox/results.csv."""
    log = inbox / "results.csv"
    for p in sorted(inbox.iterdir()):
        if p.suffix.lower() not in classical.EXTS:
            continue
        try:
            key = (p.name, str(p.stat().st_mtime_ns))
            if key in seen:
                continue
            result = classify(p)
        except OSError:  # still being copied, or not an image: try again next pass
            continue
        new = not log.exists()
        with log.open("a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["file", "modified", "knn", "knn_conf", "cnn", "cnn_conf"])
            w.writerow([*key, result[0], f"{result[1]:.3f}", result[2], f"{result[3]:.3f}"])
        seen.add(key)
        print(f"\n{p.name}")
        show(result)


def watch(a):
    a.watch.mkdir(parents=True, exist_ok=True)
    log = a.watch / "results.csv"
    seen = set()
    if log.exists():  # do not repeat photos analysed in an earlier session
        with log.open(newline="", encoding="utf-8") as f:
            seen = {(r["file"], r["modified"]) for r in csv.DictReader(f)}
    classify = load_classifier(a.models)
    print(f"Watching {a.watch}. Drop leaf photos there. Ctrl+C to stop.")
    try:
        while True:
            scan_inbox(a.watch, seen, classify)
            time.sleep(2)
    except KeyboardInterrupt:
        print("stopped")


def debug(a, paths):
    """Save augmented samples and colour/texture feature previews to data/debug/."""
    a.debug_dir.mkdir(parents=True, exist_ok=True)
    img = classical.load_image(paths[0])
    fig, ax = plt.subplots(2, 4, figsize=(10, 5))
    for i, a_ in enumerate(ax.flat):
        a_.imshow(img if i == 0 else cnn.AUG_TF(img))
        a_.set_title("original" if i == 0 else f"augmented {i}")
        a_.axis("off")
    fig.savefig(a.debug_dir / "augmented_samples.png", dpi=120)
    plt.close(fig)

    f = classical.extract_features(img)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
    ax[0].imshow(img)
    ax[0].axis("off")
    ax[1].bar(range(len(f)), f)
    ax[1].set_title("feature vector: HSV(32) | Lab(24) | edges(16) | variance(2)")
    fig.tight_layout()
    fig.savefig(a.debug_dir / "feature_preview.png", dpi=120)
    plt.close(fig)
    print("saved previews to", a.debug_dir)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-classical", action="store_true")
    ap.add_argument("--train-cnn", action="store_true")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--predict", type=Path, metavar="IMAGE")
    ap.add_argument("--watch", type=Path, nargs="?", const=ROOT / "data/inbox", metavar="DIR",
                    help="analyse photos dropped into DIR (default data/inbox)")
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--data", type=Path, default=ROOT / "data/raw")
    ap.add_argument("--models", type=Path, default=ROOT / "models")
    ap.add_argument("--debug-dir", type=Path, default=ROOT / "data/debug")
    ap.add_argument("--k", type=int, default=5, help="kNN neighbours")
    ap.add_argument("--epochs", type=int, default=10)
    a = ap.parse_args(argv)
    if not (a.train_classical or a.train_cnn or a.compare or a.predict or a.debug or a.watch):
        ap.error("choose at least one action")

    a.models.mkdir(exist_ok=True)
    if a.predict:
        show(load_classifier(a.models)(a.predict))
    if a.train_classical or a.train_cnn or a.compare or a.debug:
        paths, labels, classes = evaluate.scan_dataset(a.data)
        parts = evaluate.split(paths, labels)
        if a.debug:
            debug(a, paths)
        if a.train_classical:
            train_classical(a, parts)
        if a.train_cnn:
            train_cnn(a, parts, classes)
        if a.compare:
            r = evaluate.compare(a.data, a.models, ROOT / "data/output")
            print(f"kNN acc {r['knn']['accuracy']:.3f} | CNN acc {r['cnn']['accuracy']:.3f} "
                  f"| delta (CNN-kNN) {r['accuracy_delta']:+.3f}")

    if a.watch:  # last: it runs until Ctrl+C
        watch(a)


if __name__ == "__main__":
    main()
