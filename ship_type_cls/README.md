## SAR Ship-Type Classification

This folder keeps the frozen final ship-type branch for the project.

### Final branch

- Dataset: `Datasets/FUSAR-Ship-cls4`
- Classes: `cargo`, `fishing`, `other`, `tanker`
- Training entry: `train_ship_type_classifier.py`
- Run dir: `runs/exp-FUSARShip+ShipTypeCLS4+Train`
- Final inference recipe:
  - single-stage 4-class classifier
  - crop ratio `0.90`
  - TTA: `hflip`, `rot_p10`, `rot_m10`

### Project flow

1. `infer_best.py`
   Runs the stage-1 YOLO SAR ship detector.
2. `ship_application.py`
   Crops each detected ship patch and sends it to the frozen final classifier.
3. `ship_type_cls/`
   Holds the reusable dataset, model, predictor, and training code.

All exploratory classification branches that did not outperform the final
baseline have been removed to keep the project tidy.
