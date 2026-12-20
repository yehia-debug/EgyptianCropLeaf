"""Score both saved models on data/real_test/<class>/ photos: python -m src.score_real"""
from . import ROOT, classical
from .cli import load_classifier


def main():
    classify = load_classifier(ROOT / "models")
    total = knn_ok = cnn_ok = 0
    for d in sorted(p for p in (ROOT / "data/real_test").iterdir() if p.is_dir()):
        photos = [p for p in sorted(d.iterdir()) if p.suffix.lower() in classical.EXTS]
        results = [classify(p) for p in photos]
        k = sum(r[0] == d.name for r in results)
        c = sum(r[2] == d.name for r in results)
        print(f"{d.name}: kNN {k}/{len(photos)}, CNN {c}/{len(photos)}")
        total, knn_ok, cnn_ok = total + len(photos), knn_ok + k, cnn_ok + c
    if total:
        print(f"TOTAL {total} photos: kNN {knn_ok / total:.1%}, CNN {cnn_ok / total:.1%}")


if __name__ == "__main__":
    main()
