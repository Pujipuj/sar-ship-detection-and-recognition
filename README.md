# SAR Ship Intelligent Interpretation

This repository contains the engineering code used in an undergraduate thesis on SAR ship target detection and intelligent interpretation. The project is built on the Ultralytics YOLO framework and organizes the main thesis workflow into detection, detection-result refinement, image-level counting, ship Patch cropping, auxiliary ship-type prediction, visualization, and JSON/CSV export.

## Main Components

- `ultralytics/cfg/models/11/yolo11-p2-bifpn.yaml`: YOLO11n-P2-BiFPN model configuration for lightweight multiscale SAR ship detection.
- `ultralytics/nn/modules/block.py`: includes the `BiFPNFuse` module used by the model configuration.
- `yolov11_train.py`: training entry for the ShipDet detection task.
- `infer_best.py`: inference entry with Soft-NMS, CA-CFAR connected-region checking, Patch cropping, counting, and export logic.
- `sar_cfar_dedup.py`: CA-CFAR connected-region based duplicate-box correction.
- `ship_type_cls/`: ResNet18-based four-class ship type prediction module.
- `train_ship_type_classifier.py`: ship type classifier training entry.
- `ship_application.py`: organizes detection boxes, Patch crops, auxiliary type predictions, and structured outputs.
- `sar_ship_dashboard.py`: PyQt-based visualization interface.
- `tools/`: dataset conversion and preparation utilities for SSDD, HRSID, ShipDet, and FUSAR-Ship style data organization.

## Thesis Workflow

1. Build the ShipDet detection dataset from SSDD and HRSID.
2. Train the YOLO11n-P2-BiFPN detector on SAR ship detection samples.
3. Apply Soft-NMS and CA-CFAR connected-region checking to refine obvious duplicate responses.
4. Crop final detection boxes into single-ship Patch samples.
5. Use a ResNet18 transfer-learning classifier for auxiliary four-class ship type prediction.
6. Display detection, counting, Patch visualization, type prediction, and JSON/CSV export in the PyQt system.

## Data and Weights

Datasets, training runs, model weights, generated images, and private local paths are intentionally not included in this repository.

Expected local directories when running the full workflow:

```text
Datasets/
Weights/
runs/
Experiments/
```

These folders should be prepared locally according to the dataset licenses and project requirements.

## Environment

The project was developed with Python and PyTorch. A typical environment includes:

```bash
pip install -e .
pip install opencv-python pillow PyQt5 pandas matplotlib scikit-learn
```

For GPU training, install the PyTorch build that matches the local CUDA version.

## Notes

- The repository is a thesis engineering implementation based on Ultralytics YOLO, not a standalone detection framework written from scratch.
- Ship type outputs are auxiliary model predictions for interpretation and review, not manual ground-truth ship type annotations.
- The post-processing module is used for low-disturbance correction of obvious duplicate boxes and for improving the stability of counting and Patch cropping.

## License

This project retains the original Ultralytics AGPL-3.0 license terms for the included Ultralytics framework code. See `LICENSE` for details.
