"""Shared layers, input handling and reporting for the four DeepLense notebooks."""
import hashlib
from audit_data import dataset_root
import json
import random
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.metrics import (accuracy_score, classification_report, ConfusionMatrixDisplay,
                             log_loss, roc_auc_score, roc_curve)

CLASSES = ["no", "sphere", "vort"]
RUNS = Path(__file__).resolve().parents[1] / "weights"


def setup(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def new_run(quick):
    prefix = "practice" if quick else "full"
    run = RUNS / f"{prefix}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    run.mkdir(parents=True)
    return run


def current_run():
    pointer = RUNS / "current.txt"
    if not pointer.exists():
        raise FileNotFoundError("Run V1 through its export cell first.")
    return RUNS / pointer.read_text().strip()


def write_split(run, root, train_files, test_files, train_idx, val_idx, quick):
    def relative(files):
        return [p.relative_to(root).as_posix() for p in files]

    split = dict(development=relative(train_files),
                 test=relative(test_files), train_idx=train_idx.tolist(),
                 val_idx=val_idx.tolist(), quick=quick, classes=CLASSES)
    (run / "split.json").write_text(json.dumps(split), encoding="utf8")


def split_hash(run):
    return hashlib.sha256((run / "split.json").read_bytes()).hexdigest()


def read_image(path):
    image = np.load(path, allow_pickle=False)
    if image.shape != (1, 150, 150) or not (0 <= image.min() and image.max() <= 1):
        raise ValueError(f"Check image shape and pixel values in {path}")
    return image.astype(np.float32)


class LensImages(Dataset):
    """The training split can stay in RAM. Test images are read only for evaluation."""

    def __init__(self, paths, pixels=None):
        self.paths = paths
        self.labels = np.array([CLASSES.index(p.parent.name) for p in paths])
        self.pixels = pixels

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        image = read_image(self.paths[index]) if self.pixels is None else self.pixels[index]
        return torch.from_numpy(image), int(self.labels[index])


def load_data(run, images=None, preload=False):
    split = json.loads((run / "split.json").read_text(encoding="utf8"))
    root = dataset_root()
    paths = [root / p for p in split["development"]]
    tests = [root / p for p in split["test"]]
    tr, va = np.array(split["train_idx"]), np.array(split["val_idx"])
    if split["classes"] != CLASSES or not np.array_equal(np.sort(np.r_[tr, va]), np.arange(len(paths))):
        raise ValueError("Inconsistent class order or split indices")
    if set(paths).intersection(tests):
        raise ValueError("Training and test paths overlap")
    # Optional local float32 pixels, validated against all ordered source paths, sizes and mtimes.
    # Fallback for a new machine is always the original NumPy files.
    test_pixels = None
    if not split["quick"]:
        from audit_data import matching_cache
        if images is None:
            images = matching_cache(paths, "train")
        test_pixels = matching_cache(tests, "val")
    if preload and images is None:
        images = np.empty((len(paths), 1, 150, 150), dtype=np.float32)
        for i, path in enumerate(paths):
            images[i] = read_image(path)
    dev = LensImages(paths, images)
    test = LensImages(tests, test_pixels)
    train = Subset(dev, tr)
    valid = Subset(dev, va)
    print("Practice run" if split["quick"] else "Full run", run.name)
    print("Training", len(train), "Validation", len(valid), "Test", len(test))
    return SimpleNamespace(
        train=DataLoader(train, batch_size=32, shuffle=True),
        train_eval=DataLoader(train, batch_size=16),
        val=DataLoader(valid, batch_size=16), test=DataLoader(test, batch_size=16),
        development=DataLoader(dev, batch_size=16), train_idx=tr, val_idx=va,
        labels=dev.labels, test_labels=test.labels, quick=split["quick"],
    )


def export(run, stage, state, history, metrics, previous=None):
    """Keep each stage's parameters, scores and lineage together."""
    results = {} if previous is None else dict(previous["results"])
    results[stage] = metrics
    parents = {} if previous is None else dict(previous["parents"])
    if previous is not None:
        parents[previous["stage"]] = previous["id"]
    record = dict(stage=stage, classes=CLASSES, split=split_hash(run),
                  id=datetime.now().isoformat(timespec="microseconds"), parents=parents,
                  history=history, results=results, **state)
    path = run / (stage + ".pth")
    temp = path.with_suffix(".tmp")
    torch.save(record, temp)
    temp.replace(path)
    if stage == "V1":
        (RUNS / "current.txt").write_text(run.name)
    print("Saved", path.relative_to(RUNS.parent).as_posix())


def load_stage(run, stage):
    path = run / (stage + ".pth")
    if not path.is_file():
        raise FileNotFoundError(f"Run {stage} through its export cell first for {run.name}.")
    item = torch.load(path, map_location="cpu", weights_only=True)
    if item["stage"] != stage or item["classes"] != CLASSES or item["split"] != split_hash(run):
        raise ValueError("This checkpoint belongs to a different model or split.")
    for name, uid in item["parents"].items():
        parent = torch.load(run / (name + ".pth"), map_location="cpu", weights_only=True)
        if parent["id"] != uid:
            raise ValueError(f"{name} changed. Rerun the following stages in order.")
    print("Loaded", path.relative_to(RUNS.parent).as_posix())
    return item


class LensCNN(nn.Module):
    def __init__(self, dropout=0.3):
        super().__init__()
        layers = []
        for cin, cout in [(1, 16), (16, 32), (32, 64)]:
            layers.extend(
                [
                    nn.Conv2d(cin, cout, 3, padding=1),
                    nn.BatchNorm2d(cout),
                    nn.LeakyReLU(0.01),
                    nn.MaxPool2d(2),
                ]
            )
        self.features = nn.Sequential(*layers)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(64 * 18 * 18, 3))

    def forward(self, x):
        return self.classifier(self.dropout(self.features(x)))


class CorrectionHead(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.register_buffer("mu", torch.zeros(width))
        self.register_buffer("sd", torch.ones(width))
        self.layers = nn.Sequential(
            nn.Linear(width, 64), nn.SiLU(), nn.Dropout(0.25), nn.Linear(64, 3)
        )
        # Initially the output reproduces V2 exactly up to floating point rounding.
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, base, features):
        z = ((features - self.mu) / self.sd).clamp(-6, 6)
        return base.clamp_min(1e-10).log() + self.layers(z)


def restore_cnn(record, device):
    cnn = LensCNN().to(device, memory_format=torch.channels_last)
    cnn.load_state_dict(record["backbone"], strict=True)
    return cnn.eval()


def orientations(size, device):
    grid = torch.arange(size * size, device=device).reshape(size, size)
    indices = []
    for k in range(4):
        rotated = grid.rot90(k, (0, 1))
        indices.extend([rotated.flatten(), rotated.flip(1).flatten()])
    return torch.stack(indices)


def image_details(x):
    detail = []
    for scale in (1, 2, 4, 8):
        image = F.avg_pool2d(x, scale, stride=scale)
        smooth = F.avg_pool2d(image, 3, stride=1, padding=1, count_include_pad=False)
        for signal in (image, (image - smooth).abs()):
            flat = signal.flatten(1)
            strength = flat.pow(4).mean(1).sqrt().sqrt()
            stats = [flat.mean(1), flat.std(1), flat.amax(1), strength]
            detail.append(torch.stack(stats, dim=1))
    return torch.cat(detail, dim=1)


@torch.no_grad()
def pooled_features(backbone, x, views):
    batch = x.flatten(1)[:, views].reshape(-1, 1, 150, 150)
    maps = backbone.features(batch.contiguous(memory_format=torch.channels_last))
    logits = backbone.classifier(maps).view(len(x), 8, 3)
    base = logits.softmax(2).mean(1)
    centered = logits - logits.mean(2, keepdim=True)

    stats = [maps.mean((2, 3)), maps.std((2, 3)), maps.amax((2, 3))]
    channels = [v.view(len(x), 8, -1).mean(1) for v in stats]
    summary = [centered.mean(1), centered.std(1), base]
    return base, torch.cat([*summary, *channels, image_details(x)], dim=1)


def scores(y, probs):
    acc = accuracy_score(y, probs.argmax(1))
    auc = roc_auc_score(y, probs, multi_class="ovr", average="macro")
    return float(acc), float(auc)


@torch.no_grad()
def cnn_predict(backbone, x, views, count=8):
    backbone.eval()
    indices = views if count == 8 else views[::2][:count]
    batch = x.to(views.device).flatten(1)[:, indices].reshape(-1, 1, 150, 150)
    probs = backbone(batch).softmax(1)
    return probs.view(len(x), count, 3).mean(1).cpu().numpy()


def predict_loader(loader, predict):
    return np.concatenate([predict(x) for x, _ in loader])


def evaluate(data, train_probs, val_probs, test_probs):
    result = {}
    print("Split         Accuracy    ROC-AUC     Loss")
    for name, y, probs in [
        ("Training", data.labels[data.train_idx], train_probs),
        ("Validation", data.labels[data.val_idx], val_probs),
        ("Test", data.test_labels, test_probs),
    ]:
        acc, auc = scores(y, probs)
        loss = float(log_loss(y, probs))
        result[name] = dict(accuracy=acc, auc=auc, loss=loss)
        print(f"{name:12}  {acc:.2%}      {auc:.5f}     {loss:.4f}")
    gap = 100 * (result["Training"]["accuracy"] - result["Validation"]["accuracy"])
    print(f"Training minus validation accuracy {gap:+.2f} percentage points")
    return result


def diagnostic_plots(y, probs):
    pred = probs.argmax(1)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for i, name in enumerate(CLASSES):
        fpr, tpr, _ = roc_curve(y == i, probs[:, i])
        auc = roc_auc_score(y == i, probs[:, i])
        axes[0].plot(fpr, tpr, label=f"{name}  {auc:.4f}")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4)
    axes[0].set(title="ROC curves", xlabel="False positive rate", ylabel="True positive rate")
    axes[0].legend()
    ConfusionMatrixDisplay.from_predictions(y, pred, display_labels=CLASSES, ax=axes[1],
                                           cmap="Blues", colorbar=False)
    axes[1].set_title("Test predictions")
    plt.show()
    print(classification_report(y, pred, target_names=CLASSES, digits=4, zero_division=0))


def compare(results):
    print("Model      Train    Validation    Test    Test ROC-AUC")
    for name, scores in results.items():
        train = scores["Training"]["accuracy"]
        val = scores["Validation"]["accuracy"]
        test = scores["Test"]
        print(f"{name:6}    {train:.2%}      {val:.2%}    {test['accuracy']:.2%}      {test['auc']:.5f}")
