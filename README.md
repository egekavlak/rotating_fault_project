# Rotating Machinery Fault Diagnosis: ML vs DL

## Drive layout (Colab)
```
MyDrive/rotating_fault_project/
├── data/raw_triaxial_vibration_dataset.csv   ← DataPort file (do not edit)
├── 01_preprocessing.ipynb                    ← run once, writes processed/
├── evaluate.py                               ← shared metrics/plots (all models import it)
├── 02_random_forest.ipynb   (Ege, CPU)
├── 03_cnn1d.ipynb           (Ege, T4 GPU)
├── 04_xgboost.ipynb         (teammate, CPU)
├── 05_mlp.ipynb             (teammate, GPU optional)
├── 06_comparison.ipynb      ← run last: tables (CSV + LaTeX) and figures in results/comparison/
├── 07_demo_app.ipynb        ← Gradio web app: 4 models diagnose a test recording or an uploaded CSV
├── 08_multi_seed.ipynb      ← 5 seeds (new split + init each): mean ± std tables in results/multi_seed/
├── 09_speed_invariant.ipynb ← speed-invariant inputs vs. baseline on unseen speeds: results/speed_invariant/
├── 10_extra_experiments.ipynb ← normalization steps + same-day test: results/extra_experiments/
├── 11_more_models.ipynb       ← SVM, k-NN, 1D-ResNet, CNN-LSTM under the notebook 08 protocol: results/more_models/
├── results/<model>/         metrics.json, predictions.csv, confusion/ROC/per-speed/cross-speed plots, model file
└── processed/
    ├── ml/{train,val,test}_features[_scaled].csv   RF, XGBoost (raw) · MLP (scaled)
    ├── dl/{train,val,test}.npz                      1D-CNN · MLP on windows (X: N×1024×3)
    ├── meta/   label_map, feature_columns, config, split_assignment, scaler, cleaning_report
    └── figures/  EDA plots for the report
```

## Dataset
Multi-Speed Raw Triaxial Vibration Dataset for Rotating Machinery, IEEE DataPort (25 Aug 2026), DOI 10.21227/4a36-r029, CC BY 4.0 (download needs a subscription).
1 CSV (~216 MB): 8 classes × 4 speeds (500/1000/2000/3000 RPM) × 50 recordings = 1,600 recordings × 4,096 points × 3 axes, ~3.2 kHz.

## Shared rules
- Split by **recording id** (70/15/15, stratified by class × speed) **before** windowing, so no recording appears in two splits.
- Windows: 1024 samples, stride 512, so 7 per recording (~11,200 in total).
- Scalers are fitted on train only. Tune on `val`, report on `test` once.
- Report metrics overall **and per `rpm_nominal`**.
