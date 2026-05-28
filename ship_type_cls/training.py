from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, WeightedRandomSampler

from ship_type_cls.dataset import SarShipTypeDataset
from ship_type_cls.losses import FocalCrossEntropyLoss, build_class_balanced_alpha
from ship_type_cls.model import SarShipTypeClassifier


@dataclass(frozen=True)
class ShipTypeTrainConfig:
    data_root: str
    save_dir: str
    pretrained_weights_path: str
    epochs: int = 120
    image_size: int = 224
    batch_size: int = 32
    workers: int = 4
    lr: float = 8e-5
    weight_decay: float = 1e-4
    dropout: float = 0.35
    use_clahe: bool = False
    patience: int = 25
    label_smoothing: float = 0.05
    device: str = "cuda:0"
    augment_profile: str = "baseline"
    loss_name: str = "weighted_ce"  # weighted_ce / focal / cb_focal
    focal_gamma: float = 2.0
    cb_beta: float = 0.999


def must_exist(path: Path, msg: str):
    if not path.exists():
        raise FileNotFoundError(f"{msg}: {path}")


def move_batch_to_device(batch, device: torch.device):
    images, labels = batch
    return images.to(device, non_blocking=True), labels.to(device, non_blocking=True)


def build_rebalancing(train_dataset, num_classes: int):
    labels = np.array([label for _, label in train_dataset.samples], dtype=np.int64)
    class_counts = np.bincount(labels, minlength=num_classes)

    loss_class_weights = 1.0 / np.sqrt(np.maximum(class_counts, 1))
    loss_class_weights = loss_class_weights / loss_class_weights.mean()

    sample_class_weights = 1.0 / np.maximum(class_counts, 1)
    sample_weights = sample_class_weights[labels]
    sampler = WeightedRandomSampler(
        weights=torch.as_tensor(sample_weights, dtype=torch.double),
        num_samples=len(sample_weights),
        replacement=True,
    )

    return (
        class_counts.tolist(),
        torch.tensor(loss_class_weights, dtype=torch.float32),
        sampler,
    )


def build_criterion(cfg: ShipTypeTrainConfig, class_counts: list[int], loss_class_weights: torch.Tensor, device: torch.device):
    if cfg.loss_name == "weighted_ce":
        return nn.CrossEntropyLoss(
            weight=loss_class_weights.to(device),
            label_smoothing=cfg.label_smoothing,
        )

    if cfg.loss_name == "focal":
        return FocalCrossEntropyLoss(
            alpha=loss_class_weights.to(device),
            gamma=cfg.focal_gamma,
        )

    if cfg.loss_name == "cb_focal":
        cb_alpha = build_class_balanced_alpha(class_counts, beta=cfg.cb_beta).to(device)
        return FocalCrossEntropyLoss(
            alpha=cb_alpha,
            gamma=cfg.focal_gamma,
        )

    raise ValueError(f"Unsupported loss_name: {cfg.loss_name}")


@torch.no_grad()
def evaluate(model, loader, criterion, device, class_names: list[str]):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    confusion = np.zeros((len(class_names), len(class_names)), dtype=np.int64)

    for batch in loader:
        images, labels = move_batch_to_device(batch, device)
        logits = model(images)
        loss = criterion(logits, labels)
        preds = logits.argmax(dim=1)

        total_loss += float(loss.item()) * labels.size(0)
        total_correct += int((preds == labels).sum().item())
        total_samples += int(labels.size(0))

        for gt, pred in zip(labels.cpu().numpy(), preds.cpu().numpy()):
            confusion[int(gt), int(pred)] += 1

    avg_loss = total_loss / max(total_samples, 1)
    top1 = total_correct / max(total_samples, 1)
    per_class_acc = {}
    for idx, class_name in enumerate(class_names):
        row_sum = confusion[idx].sum()
        per_class_acc[class_name] = float(confusion[idx, idx] / row_sum) if row_sum > 0 else 0.0

    return {
        "loss": avg_loss,
        "top1": top1,
        "confusion": confusion,
        "per_class_acc": per_class_acc,
    }


def save_confusion_csv(path: Path, confusion: np.ndarray, class_names: list[str]):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["gt/pred", *class_names])
        for i, class_name in enumerate(class_names):
            writer.writerow([class_name, *confusion[i].tolist()])


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, amp: bool):
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for batch in loader:
        images, labels = move_batch_to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type="cuda", enabled=amp):
            logits = model(images)
            loss = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        preds = logits.argmax(dim=1)
        total_loss += float(loss.item()) * labels.size(0)
        total_correct += int((preds == labels).sum().item())
        total_samples += int(labels.size(0))

    return {
        "loss": total_loss / max(total_samples, 1),
        "top1": total_correct / max(total_samples, 1),
    }


def run_training(cfg: ShipTypeTrainConfig):
    data_root = Path(cfg.data_root)
    train_dir = data_root / "train"
    val_dir = data_root / "val"
    test_dir = data_root / "test"
    save_dir = Path(cfg.save_dir)
    resnet18_weights = Path(cfg.pretrained_weights_path)

    must_exist(train_dir, "train split not found")
    must_exist(val_dir, "val split not found")
    must_exist(test_dir, "test split not found")
    must_exist(resnet18_weights, "local ResNet18 pretrained weights not found")

    requested_device = cfg.device
    if requested_device.startswith("cuda") and not torch.cuda.is_available():
        requested_device = "cpu"
    device = torch.device(requested_device)
    amp = device.type == "cuda"

    save_dir.mkdir(parents=True, exist_ok=True)
    weights_dir = save_dir / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)

    print("==== Paths ====")
    print("data_root:", data_root)
    print("save_dir:", save_dir)
    print("device:", device)
    print("resnet18_weights:", resnet18_weights)

    train_dataset = SarShipTypeDataset(
        train_dir,
        image_size=cfg.image_size,
        train=True,
        use_clahe=cfg.use_clahe,
        augment_profile=cfg.augment_profile,
    )
    val_dataset = SarShipTypeDataset(
        val_dir,
        image_size=cfg.image_size,
        train=False,
        use_clahe=cfg.use_clahe,
        augment_profile="baseline",
    )
    test_dataset = SarShipTypeDataset(
        test_dir,
        image_size=cfg.image_size,
        train=False,
        use_clahe=cfg.use_clahe,
        augment_profile="baseline",
    )

    class_names = train_dataset.classes
    class_counts, loss_class_weights, train_sampler = build_rebalancing(train_dataset, num_classes=len(class_names))
    print("\n==== Classes ====")
    print(class_names)
    print("train_class_counts:", dict(zip(class_names, class_counts)))
    print("loss_class_weights:", {k: round(v, 4) for k, v in zip(class_names, loss_class_weights.tolist())})
    if cfg.loss_name == "cb_focal":
        cb_alpha = build_class_balanced_alpha(class_counts, beta=cfg.cb_beta)
        print("cb_alpha:", {k: round(v, 4) for k, v in zip(class_names, cb_alpha.tolist())})

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        sampler=train_sampler,
        num_workers=cfg.workers,
        pin_memory=device.type == "cuda",
        persistent_workers=cfg.workers > 0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.workers,
        pin_memory=device.type == "cuda",
        persistent_workers=cfg.workers > 0,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.workers,
        pin_memory=device.type == "cuda",
        persistent_workers=cfg.workers > 0,
    )

    model = SarShipTypeClassifier(
        num_classes=len(class_names),
        pretrained_weights_path=resnet18_weights,
        dropout=cfg.dropout,
    ).to(device)

    criterion = build_criterion(cfg, class_counts, loss_class_weights, device)
    optimizer = AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5, min_lr=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    csv_path = save_dir / "results.csv"
    if csv_path.exists():
        csv_path.unlink()
    best_metric = -1.0
    best_epoch = -1
    stale_epochs = 0

    print("\n==== Hyperparameters ====")
    print(
        f"epochs={cfg.epochs}, image_size={cfg.image_size}, batch={cfg.batch_size}, lr={cfg.lr}, "
        f"weight_decay={cfg.weight_decay}, dropout={cfg.dropout}, patience={cfg.patience}, "
        f"use_clahe={cfg.use_clahe}, label_smoothing={cfg.label_smoothing}, "
        f"augment_profile={cfg.augment_profile}, loss_name={cfg.loss_name}, "
        f"focal_gamma={cfg.focal_gamma}, cb_beta={cfg.cb_beta}"
    )

    start_time = time.time()
    for epoch in range(1, cfg.epochs + 1):
        train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device, amp)
        val_metrics = evaluate(model, val_loader, criterion, device, class_names)
        scheduler.step(val_metrics["loss"])

        row = {
            "epoch": epoch,
            "train_loss": round(train_metrics["loss"], 6),
            "train_top1": round(train_metrics["top1"], 6),
            "val_loss": round(val_metrics["loss"], 6),
            "val_top1": round(val_metrics["top1"], 6),
            "lr": round(float(optimizer.param_groups[0]["lr"]), 8),
        }

        write_header = not csv_path.exists()
        with csv_path.open("a", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if write_header:
                writer.writeheader()
            writer.writerow(row)

        improved = val_metrics["top1"] > best_metric
        if improved:
            best_metric = val_metrics["top1"]
            best_epoch = epoch
            stale_epochs = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "class_names": class_names,
                    "image_size": cfg.image_size,
                    "use_clahe": cfg.use_clahe,
                    "dropout": cfg.dropout,
                    "train_config": asdict(cfg),
                },
                weights_dir / "best.pt",
            )
            save_confusion_csv(save_dir / "confusion_matrix_val_best.csv", val_metrics["confusion"], class_names)
            with (save_dir / "val_per_class_best.json").open("w", encoding="utf-8") as f:
                json.dump(val_metrics["per_class_acc"], f, indent=2, ensure_ascii=False)
        else:
            stale_epochs += 1

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "class_names": class_names,
                "image_size": cfg.image_size,
                "use_clahe": cfg.use_clahe,
                "dropout": cfg.dropout,
                "train_config": asdict(cfg),
            },
            weights_dir / "last.pt",
        )

        print(
            f"Epoch {epoch:03d}/{cfg.epochs} | "
            f"train_loss={train_metrics['loss']:.4f} train_top1={train_metrics['top1']:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} val_top1={val_metrics['top1']:.4f} | "
            f"best={best_metric:.4f}@{best_epoch}"
        )

        if stale_epochs >= cfg.patience:
            print(f"Early stop at epoch {epoch} because val_top1 did not improve for {cfg.patience} epochs.")
            break

    best_ckpt = torch.load(weights_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    test_metrics = evaluate(model, test_loader, criterion, device, class_names)
    save_confusion_csv(save_dir / "confusion_matrix_test.csv", test_metrics["confusion"], class_names)
    with (save_dir / "test_per_class.json").open("w", encoding="utf-8") as f:
        json.dump(test_metrics["per_class_acc"], f, indent=2, ensure_ascii=False)

    summary = {
        "best_epoch": best_epoch,
        "best_val_top1": best_metric,
        "test_top1": test_metrics["top1"],
        "test_loss": test_metrics["loss"],
        "elapsed_minutes": round((time.time() - start_time) / 60.0, 2),
        "class_names": class_names,
        "train_config": asdict(cfg),
    }
    with (save_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n==== Final Summary ====")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
