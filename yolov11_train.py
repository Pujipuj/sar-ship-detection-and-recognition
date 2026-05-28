import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

from ultralytics import YOLO


def project_root() -> Path:
    return Path(__file__).resolve().parent


def must_exist(path: Path, msg: str):
    if not path.exists():
        raise FileNotFoundError(f"{msg}: {path}")


def parse_dataset_name(data_yaml: Path) -> str:
    stem = data_yaml.stem.lower()
    if "shipdet" in stem:
        return "ShipDet"
    if "ssdd" in stem:
        return "SSDD"
    if "hrsid" in stem:
        return "HRSID"
    return data_yaml.stem


def main():
    root = project_root()

    # 1) Model settings
    use_p2 = True
    use_bifpn = True
    scale = "n"  # n or s
    if use_p2 and use_bifpn:
        model_cfg_name = "yolo11-p2-bifpn.yaml"
    elif use_p2:
        model_cfg_name = "yolo11-p2.yaml"
    else:
        model_cfg_name = "yolo11.yaml"
    model_cfg = root / "ultralytics" / "cfg" / "models" / "11" / model_cfg_name
    pretrained_weights = root / "Weights" / f"yolo11{scale}.pt"

    # 2) Dataset and inference sources
    data_yaml = root / "Datasets" / "ShipDet" / "yolo" / "shipdet.yaml"
    predict_source_ssdd = root / "Datasets" / "ShipDet" / "yolo" / "images" / "test"
    predict_source_hrsid = root / "Datasets" / "HRSID" / "yolo" / "images" / "test"

    # 3) Training hyperparameters
    epochs = 2000
    batch = 2
    imgsz = 1024
    device = 0
    workers = 4
    optimizer = "SGD"
    amp = True
    cache = False

    project = root / "runs"
    train_dataset_name = parse_dataset_name(data_yaml)
    weight_name = f"YOLO11{scale.upper()}"
    if use_p2:
        weight_name += "-P2"
    if use_p2 and use_bifpn:
        weight_name += "-BiFPN"
    exp_name = f"exp-{train_dataset_name}+{weight_name}+Train"

    # 4) Check paths
    must_exist(model_cfg, "Model config not found")
    must_exist(pretrained_weights, "Pretrained weights not found")
    must_exist(data_yaml, "Dataset yaml not found")
    must_exist(predict_source_ssdd, "SSDD test source not found")
    must_exist(predict_source_hrsid, "HRSID test source not found")

    print("==== Paths ====")
    print("root:", root)
    print("model_cfg:", model_cfg)
    print("pretrained_weights:", pretrained_weights)
    print("use_p2:", use_p2)
    print("use_bifpn:", use_bifpn)
    print("data_yaml:", data_yaml)
    print("predict_source_ssdd:", predict_source_ssdd)
    print("predict_source_hrsid:", predict_source_hrsid)
    print("project:", project)
    print("exp_name:", exp_name)

    # Build model from yaml, then load transferable pretrained weights.
    model = YOLO(str(model_cfg))

    train_res = model.train(
        pretrained=str(pretrained_weights),
        data=str(data_yaml),
        epochs=epochs,
        batch=batch,
        imgsz=imgsz,
        device=device,
        workers=workers,
        optimizer=optimizer,
        amp=amp,
        cache=cache,
        project=str(project),
        name=exp_name,
    )

    save_dir = Path(model.trainer.save_dir)
    best_pt = save_dir / "weights" / "best.pt"
    last_pt = save_dir / "weights" / "last.pt"

    print("\n==== Training Outputs ====")
    print("save_dir:", save_dir)
    print("best.pt:", best_pt)
    print("last.pt:", last_pt)

    if best_pt.exists():
        best_model = YOLO(str(best_pt))
        _ = best_model.val(
            data=str(data_yaml),
            imgsz=imgsz,
            device=device,
            project=str(project),
            name=exp_name + "_val",
            plots=False,
        )
        print("\nValidation finished.")
    else:
        print("\nSkip validation because best.pt was not found.")

    conf = 0.15
    iou = 0.60
    max_det = 3000

    if best_pt.exists():
        pred_model = YOLO(str(best_pt))

        pred_name_ssdd = exp_name + "_pred_ssdd"
        pred_model.predict(
            source=str(predict_source_ssdd),
            imgsz=imgsz,
            conf=conf,
            iou=iou,
            max_det=max_det,
            device=device,
            save=True,
            save_txt=True,
            show_labels=True,
            show_conf=True,
            project=str(project),
            name=pred_name_ssdd,
        )
        print("\nSSDD test prediction finished:", project / pred_name_ssdd)

        pred_name_hrsid = exp_name + "_pred_hrsid"
        pred_model.predict(
            source=str(predict_source_hrsid),
            imgsz=imgsz,
            conf=conf,
            iou=iou,
            max_det=max_det,
            device=device,
            save=True,
            save_txt=True,
            show_labels=True,
            show_conf=True,
            project=str(project),
            name=pred_name_hrsid,
        )
        print("HRSID test prediction finished:", project / pred_name_hrsid)
        print(f"Predict params: conf={conf}, iou={iou}, max_det={max_det}")
    else:
        print("\nSkip prediction because best.pt was not found.")

    return train_res


if __name__ == "__main__":
    main()
