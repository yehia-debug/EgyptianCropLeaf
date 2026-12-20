"""Transfer learning: frozen MobileNetV2 backbone + new linear head."""
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models
from torchvision import transforms as T

from .classical import load_image

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]  # ImageNet statistics
EVAL_TF = T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])
AUG_TF = T.Compose([  # RGB array -> augmented PIL image (also used by --debug previews)
    T.ToPILImage(),
    T.RandomHorizontalFlip(),
    T.RandomVerticalFlip(),
    T.RandomRotation(15),
    T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
])
TRAIN_TF = T.Compose([AUG_TF, EVAL_TF])


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_model(num_classes, pretrained=True):
    """MobileNetV2 with frozen feature layers and a fresh classifier[1]."""
    weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
    model = models.mobilenet_v2(weights=weights)
    for p in model.features.parameters():
        p.requires_grad = False
    model.classifier[1] = nn.Linear(model.last_channel, num_classes)  # trainable by default
    return model


class LeafDataset(Dataset):
    def __init__(self, paths, labels, transform):
        self.paths, self.labels, self.transform = paths, labels, transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.transform(load_image(self.paths[i])), int(self.labels[i])


def _set_train_mode(model):
    model.train()
    model.features.eval()  # keep frozen BatchNorm statistics untouched


def _run_epoch(model, loader, device, optimizer=None):
    """One pass over loader; trains if an optimizer is given. Returns (loss, accuracy)."""
    loss_fn = nn.CrossEntropyLoss()
    training = optimizer is not None
    _set_train_mode(model) if training else model.eval()
    total_loss = correct = n = 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = loss_fn(out, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            n += len(y)
    return total_loss / n, correct / n


def train(train_set, val_set, classes, out_path, epochs=10, batch_size=32, lr=1e-3,
          pretrained=True):
    """Fine-tune the head; keep the checkpoint with the best validation accuracy.

    train_set / val_set are (paths, labels) tuples.
    """
    device = get_device()
    model = build_model(len(classes), pretrained).to(device)
    tl = DataLoader(LeafDataset(*train_set, TRAIN_TF), batch_size, shuffle=True)
    vl = DataLoader(LeafDataset(*val_set, EVAL_TF), batch_size)
    opt = torch.optim.Adam(model.classifier.parameters(), lr=lr)
    best = -1.0
    for ep in range(1, epochs + 1):
        tr_loss, tr_acc = _run_epoch(model, tl, device, opt)
        va_loss, va_acc = _run_epoch(model, vl, device)
        print(f"epoch {ep}/{epochs} train {tr_loss:.3f}/{tr_acc:.3f} val {va_loss:.3f}/{va_acc:.3f}")
        if va_acc > best:
            best = va_acc
            torch.save({"state_dict": model.state_dict(), "classes": list(classes)}, out_path)
    return best


def load(path):
    """Load a checkpoint -> (model on device in eval mode, class names)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(len(ckpt["classes"]), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(get_device()).eval(), ckpt["classes"]


@torch.no_grad()
def predict_proba(model, images):
    """List of RGB uint8 arrays (224x224) -> (N, num_classes) softmax probabilities."""
    device = next(model.parameters()).device
    x = torch.stack([EVAL_TF(im) for im in images]).to(device)
    return torch.softmax(model.eval()(x), dim=1).cpu().numpy()


def predict_paths(model, paths, batch_size=32):
    out = [predict_proba(model, [load_image(p) for p in paths[i:i + batch_size]])
           for i in range(0, len(paths), batch_size)]
    return np.concatenate(out)
