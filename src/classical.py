"""Classical baseline: handcrafted HSV/Lab colour + gradient/variance texture features -> kNN."""
import cv2
import joblib
import numpy as np
from PIL import Image, ImageOps
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SIZE = 224
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_image(path):
    """Read an image as 224x224 RGB uint8, honouring smartphone EXIF rotation."""
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    return np.asarray(img.resize((SIZE, SIZE), Image.BILINEAR))


def _hist(channel, bins, hi):
    h, _ = np.histogram(channel, bins=bins, range=(0, hi))
    return h / channel.size  # fractions of pixels, so image size does not matter


def extract_features(rgb):
    """RGB uint8 image -> 1-D float vector (deterministic, 74 dims)."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)  # H in [0,180), S/V in [0,256)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)  # all channels scaled to [0,256)
    color = [_hist(hsv[..., 0], 16, 180), _hist(hsv[..., 1], 8, 256), _hist(hsv[..., 2], 8, 256)]
    color += [_hist(lab[..., i], 8, 256) for i in range(3)]

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    mag = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    edges = _hist(np.clip(mag, 0, 499.9), 16, 500)  # edge-strength histogram
    mean = cv2.blur(gray, (7, 7))
    var = np.maximum(cv2.blur(gray * gray, (7, 7)) - mean * mean, 0)  # 7x7 local variance
    texture = np.array([np.log1p(var.mean()), np.log1p(var.std())])
    return np.concatenate([*color, edges, texture]).astype(np.float32)


def features_from_paths(paths):
    return np.stack([extract_features(load_image(p)) for p in paths])


class KNNClassifier:
    """StandardScaler + kNN on the handcrafted features."""

    def __init__(self, n_neighbors=5):
        self.model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=n_neighbors))

    def train(self, X, y):
        self.model.fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        return self.model.predict_proba(X)

    def save(self, path):
        joblib.dump(self, path)

    @staticmethod
    def load(path):
        return joblib.load(path)
