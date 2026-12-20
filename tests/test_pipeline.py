"""Fast offline tests on synthetic leaf-coloured images (3 mock classes)."""
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from src import classical, cli, cnn, evaluate

CLASSES = ["healthy", "blight", "spot"]
# mean RGB per class: green leaf, brown-yellow blight, green with dark spots
BASE = {"healthy": (40, 160, 50), "blight": (150, 120, 40), "spot": (60, 130, 60)}


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("raw")
    rng = np.random.default_rng(0)
    for c in CLASSES:
        (root / c).mkdir()
        for i in range(10):
            arr = rng.normal(BASE[c], 12, (64, 64, 3))
            if c == "spot":
                arr[rng.random((64, 64)) < 0.1] = (30, 20, 10)
            Image.fromarray(arr.clip(0, 255).astype(np.uint8)).save(root / c / f"{i}.png")
    return root


def test_features_shape_and_determinism(dataset):
    img = classical.load_image(dataset / "healthy" / "0.png")
    assert img.shape == (224, 224, 3)
    f1, f2 = classical.extract_features(img), classical.extract_features(img)
    assert f1.shape == (74,) and np.array_equal(f1, f2)


def test_split_is_deterministic_stratified_and_disjoint(dataset):
    paths, labels, classes = evaluate.scan_dataset(dataset)
    a, b = evaluate.split(paths, labels), evaluate.split(paths, labels)
    assert classes == sorted(CLASSES) and a["test"][0] == b["test"][0]
    sets = [set(a[k][0]) for k in a]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    assert set(a["test"][1]) == {0, 1, 2}


def test_knn_train_predict_save_load(dataset, tmp_path):
    paths, labels, _ = evaluate.scan_dataset(dataset)
    X = classical.features_from_paths(paths)
    clf = classical.KNNClassifier(3).train(X, labels)
    assert (clf.predict(X) == labels).mean() > 0.9
    clf.save(tmp_path / "k.joblib")
    assert np.array_equal(classical.KNNClassifier.load(tmp_path / "k.joblib").predict(X),
                          clf.predict(X))


def test_cnn_backbone_frozen_and_head_trains():
    model = cnn.build_model(3, pretrained=False)
    assert not any(p.requires_grad for p in model.features.parameters())
    assert model.classifier[1].out_features == 3
    backbone = {k: v.clone() for k, v in model.features.state_dict().items()}
    head = model.classifier[1].weight.clone()
    opt = torch.optim.SGD(model.classifier.parameters(), lr=0.1)
    cnn._set_train_mode(model)
    loss = torch.nn.functional.cross_entropy(model(torch.randn(4, 3, 224, 224)),
                                             torch.tensor([0, 1, 2, 0]))
    opt.zero_grad()
    loss.backward()
    opt.step()
    assert not torch.equal(head, model.classifier[1].weight)
    assert all(torch.equal(v, backbone[k]) for k, v in model.features.state_dict().items())


def test_cnn_train_checkpoint_roundtrip(dataset, tmp_path):
    paths, labels, classes = evaluate.scan_dataset(dataset)
    parts = evaluate.split(paths, labels)
    ckpt = tmp_path / "cnn.pt"
    cnn.train(parts["train"], parts["val"], classes, ckpt, epochs=1, batch_size=8,
              pretrained=False)
    model, names = cnn.load(ckpt)
    probs = cnn.predict_paths(model, parts["test"][0])
    assert names == classes and probs.shape == (len(parts["test"][0]), 3)
    assert np.allclose(probs.sum(1), 1, atol=1e-5)


def test_accuracy_delta_report(tmp_path):
    y = np.array([0, 1, 2, 0])
    r = evaluate.delta_report(y, np.array([0, 1, 0, 1]), np.array([0, 1, 2, 1]), CLASSES)
    assert r["knn"]["accuracy"] == 0.5 and r["cnn"]["accuracy"] == 0.75
    assert r["accuracy_delta"] == pytest.approx(0.25)
    evaluate.save_chart(r, tmp_path / "chart.png")
    assert (tmp_path / "chart.png").stat().st_size > 0


def test_split_keeps_each_leaf_in_one_part(monkeypatch):
    paths = [Path(f"c{c}/{i}.png") for c in range(2) for i in range(40)]
    labels = np.repeat([0, 1], 40)
    leaf = {p: f"{p.parent}-{int(p.stem) // 4}" for p in paths}  # 4 photos per leaf
    monkeypatch.setattr(evaluate, "leaf_groups", lambda ps: [leaf[p] for p in ps])
    parts = evaluate.split(paths, labels)
    seen = [{leaf[p] for p in ps} for ps, _ in parts.values()]
    assert not (seen[0] & seen[1] or seen[0] & seen[2] or seen[1] & seen[2])
    assert sum(len(ps) for ps, _ in parts.values()) == 80
    assert all(set(y) == {0, 1} for _, y in parts.values())


def test_inbox_analyses_each_photo_once(tmp_path):
    (tmp_path / "a.jpg").write_bytes(b"x")
    (tmp_path / "half.jpg").write_bytes(b"x")
    (tmp_path / "notes.txt").write_bytes(b"x")

    def classify(p):
        if p.name == "half.jpg":
            raise OSError("still copying")
        return "a", 1.0, "b", 0.5

    seen = set()
    cli.scan_inbox(tmp_path, seen, classify)
    cli.scan_inbox(tmp_path, seen, classify)
    assert len((tmp_path / "results.csv").read_text().splitlines()) == 2  # header + a.jpg
