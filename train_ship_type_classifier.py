from __future__ import annotations

from pathlib import Path

from ship_type_cls.training import ShipTypeTrainConfig, run_training


def project_root() -> Path:
    return Path(__file__).resolve().parent


def main():
    root = project_root()
    config = ShipTypeTrainConfig(
        data_root=str(root / "Datasets" / "FUSAR-Ship-cls4"),
        save_dir=str(root / "runs" / "exp-FUSARShip+ShipTypeCLS4+Train"),
        pretrained_weights_path=str(root / "Weights" / "resnet18-f37072fd.pth"),
        epochs=120,
        batch_size=32,
        dropout=0.35,
        patience=25,
        label_smoothing=0.05,
    )
    run_training(config)


if __name__ == "__main__":
    main()
