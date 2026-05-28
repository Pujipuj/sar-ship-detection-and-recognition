# SAR Ship Detection and Recognition

This repository contains the engineering implementation for an undergraduate thesis on SAR ship target detection, detection-result refinement, and auxiliary ship type recognition. The code is organized around a complete processing chain: SAR image input, lightweight multiscale ship detection, candidate-box refinement, image-level counting, single-ship Patch cropping, ship type prediction, visual inspection, and JSON/CSV export.

The implementation is based on the Ultralytics YOLO codebase. The project does not claim to provide a new detection framework from scratch; instead, it records the task-specific adaptation, experiment pipeline, and application-side organization used in the thesis.

## Overview

![SAR ship processing workflow](docs/assets/workflow.png)

The workflow separates detection and recognition into two related but different tasks. ShipDet is used for single-class SAR ship detection, while the four-class FUSAR-Ship organization is used for ship type recognition on cropped single-ship Patch samples. This separation keeps the label semantics consistent: detection boxes provide ship locations, and the classifier provides auxiliary type predictions for interpretation and review.

## Repository Scope

| Part | Main Files | Role |
| --- | --- | --- |
| Detection dataset preparation | `tools/prepare_ssdd_yolo.py`, `tools/hrsid_coco_to_yolo.py`, `tools/build_shipdet_merge.py` | Convert SSDD/HRSID annotations and organize the ShipDet detection dataset in YOLO format. |
| Lightweight multiscale detection | `yolov11_train.py`, `ultralytics/cfg/models/11/yolo11-p2-bifpn.yaml` | Train a YOLO11n-P2-BiFPN detector for SAR ship target localization. |
| Feature fusion support | `ultralytics/nn/modules/block.py`, `ultralytics/nn/modules/__init__.py`, `ultralytics/nn/tasks.py` | Register and parse the BiFPN-style weighted fusion module used by the model configuration. |
| Detection-result refinement | `infer_best.py`, `sar_cfar_dedup.py` | Apply Soft-NMS and CA-CFAR connected-region checking to reduce obvious duplicate responses. |
| Ship type recognition | `ship_type_cls/`, `train_ship_type_classifier.py` | Train and run a single-channel ResNet18 classifier on cropped SAR ship Patch samples. |
| Application output | `ship_application.py`, `sar_ship_dashboard.py` | Organize detection boxes, Patch crops, counting records, type predictions, visualization, and JSON/CSV export. |

## Model and Module Design

### YOLO11n-P2-BiFPN Detection

![YOLO11n-P2-BiFPN architecture](docs/assets/yolo11n_p2_bifpn.png)

The detector starts from YOLO11n and introduces a P2 detection branch for small ship targets. A BiFPN-style weighted fusion module is used to exchange information across P2, P3, P4, and P5 features. This design is intended for SAR ship scenes where small targets, dense berthing targets, and complex scattering backgrounds often appear together.

### Soft-NMS and CA-CFAR Refinement

![Soft-NMS and CA-CFAR refinement](docs/assets/post_processing.png)

The post-processing module is positioned as a low-disturbance candidate-box refinement step. Soft-NMS weakens highly overlapped boxes, while CA-CFAR connected-region checking examines whether overlapping boxes are supported by distinct strong-scattering regions. In the thesis workflow, this module mainly serves counting stability and Patch cropping quality, rather than being described as a separate mAP-oriented improvement.

### ResNet18 Ship Type Recognition

![ResNet18 ship type recognition](docs/assets/ship_type_recognition.png)

The recognition module uses cropped single-ship SAR Patch samples as input. A ResNet18 backbone is adapted to single-channel SAR imagery and trained for four classes: `cargo`, `fishing`, `tanker`, and `other`. Its output is used as an auxiliary prediction for system display and manual review.

### Visualization System

![SAR ship visualization system](docs/assets/system_ui.png)

The PyQt interface connects model inference with practical result inspection. It displays detection results, Patch thumbnails, image-level counting, auxiliary type predictions, and structured export files in one workflow.

## Experimental Summary

| Item | Setting | Result |
| --- | --- | --- |
| SAR ship detection | YOLO11n-P2-BiFPN on the ShipDet validation set | `mAP50 = 95.44%`, `mAP50:95 = 70.00%` |
| Candidate-box refinement | 105 test images with valid candidate boxes entering the post-processing statistics | candidate boxes reduced from `568` to `559` |
| Triggered duplicate-box correction | 5 images where duplicate correction was actually triggered | candidate boxes reduced from `37` to `28` |
| Ship type recognition | Four-class FUSAR-Ship test set | `accuracy = 78.45%` |
| Recognition inference strategy | Center cropping and multi-transform TTA compared with single-inference baseline | improvement of `1.64` percentage points |

These results should be interpreted within the thesis experiment setting. ShipDet is a task-oriented dataset organization built from public SAR ship datasets for this project; it is not released here as a new public dataset.

## Repository Layout

```text
sar-ship-detection-and-recognition/
├── README.md
├── requirements.txt
├── yolov11_train.py
├── infer_best.py
├── sar_cfar_dedup.py
├── ship_application.py
├── sar_ship_dashboard.py
├── train_ship_type_classifier.py
├── ship_type_cls/
│   ├── dataset.py
│   ├── model.py
│   ├── training.py
│   └── predictor.py
├── tools/
│   ├── prepare_ssdd_yolo.py
│   ├── hrsid_coco_to_yolo.py
│   ├── build_shipdet_merge.py
│   └── prepare_fusar_ship_cls.py
└── ultralytics/
    ├── cfg/models/11/yolo11-p2-bifpn.yaml
    └── nn/modules/block.py
```

## Environment

The code was developed with Python, PyTorch, OpenCV, and PyQt. A typical installation is:

```bash
pip install -e .
pip install -r requirements.txt
```

For GPU training or inference, install the PyTorch build that matches the local CUDA version.

## Basic Usage

Prepare the detection dataset:

```bash
python tools/prepare_ssdd_yolo.py --voc-root /path/to/SSDD/raw_voc --out-root /path/to/Datasets/SSDD/yolo
python tools/hrsid_coco_to_yolo.py
python tools/build_shipdet_merge.py
```

Train the detector:

```bash
python yolov11_train.py
```

Run detection, refinement, Patch cropping, ship type prediction, and export:

```bash
python infer_best.py
```

Launch the visualization interface:

```bash
python sar_ship_dashboard.py
```

The scripts use local dataset and weight paths according to the experiment environment. Adjust paths before running on a new machine.

## Data, Weights, and Reproducibility Notes

The following items are intentionally not included:

- original datasets and derived dataset folders;
- model weights and training runs;
- generated detection images, Patch outputs, and dashboard export files;
- private local paths, thesis drafts, detection reports, and personal files.

Expected local folders for a full experiment run:

```text
Datasets/
Weights/
runs/
Experiments/
```

Please prepare datasets according to their original licenses and terms of use.

## License

This repository retains the AGPL-3.0 license terms of the included Ultralytics framework code. See `LICENSE` for details.
