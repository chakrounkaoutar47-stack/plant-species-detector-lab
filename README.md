# Plant Species Detector — CNN lab (tf_flowers)

Five-class flower classifier (daisy, dandelion, roses, sunflowers, tulips) trained on
TensorFlow Flowers on a CPU, compared across two architectures (a baseline CNN built from
scratch and MobileNetV2 transfer learning with fine-tuning), and served by a responsive
Streamlit app with image upload and device-camera capture.

## Repository contents

| File | Purpose |
|------|---------|
| `train_species_lab.py` | Training, fine-tuning, evaluation and model selection (lab TODOs 1–6) |
| `app.py` | Streamlit inference app (lab TODOs 7–9): upload + camera, top-3, confidence |
| `requirements.txt` | Inference-only dependencies for Streamlit Community Cloud |
| `best_plant_species_model.keras` | Selected model (highest **validation** accuracy) |
| `species_labels.json` | Ordered class names (index → species) |

## Reproduce locally (Windows, Python 3.11, CPU)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install tensorflow-cpu==2.19.0
python -m pip install numpy==2.1.3 pillow==11.1.0 streamlit==1.67.0
python -m pip install tensorflow-datasets==4.9.9 tensorflow-metadata==1.17.2
python -m pip install scikit-learn matplotlib
python -m pip install "protobuf>=5.28,<6"   # see "Dependency note"
python -m pip check
```

**Dependency note.** `tensorflow-metadata==1.17.2` pulls the newest
`googleapis-common-protos` (1.76.0), which requires `protobuf>=6.33.5`, while
`tensorflow-cpu==2.19.0` requires `protobuf<6`. Constraining protobuf to `<6` makes pip
choose `googleapis-common-protos==1.75.0` and `protobuf==5.29.6`. With that, `pip check`
reports *No broken requirements found*, and every version the lab specifies is unchanged.

**Long-path note (Windows).** Keep the project in a short path, such as
`C:\Users\<you>\Documents\plant-species-3h-lab`. TensorFlow DLLs fail to load
("file name or extension too long") when the venv path is close to the 260-character limit.

### Train

```powershell
python train_species_lab.py
```

* `FAST_LAB_MODE = True` – 40 % / 15 % / 15 % split for development; outputs in `results/fast_mode/`
  (the fast-mode model is saved there, so it never overwrites the final model).
* `FAST_LAB_MODE = False` – official 65 % / 17 % / 18 % split; writes
  `best_plant_species_model.keras` and `species_labels.json` to the project root and all metrics
  and plots to `results/full_mode/`.

Outputs per run: `evaluation_results.json`, `model_comparison.csv`, `per_class_metrics.csv`,
`confusion_matrix_*.csv`, `history_*.csv`, `class_distribution.*`, `accuracy_curves.png`,
`loss_curves.png`, `confusion_matrices.png`, `model_comparison.png` and the training log.

### Run the app

```powershell
streamlit run app.py
```

Open http://localhost:8501, then choose **Upload image** or **Take photo**. Phones and tablets
must use the deployed **HTTPS** URL, because browsers block the camera on plain-HTTP LAN addresses.

## Project layout (local working copy)

```
plant-species-3h-lab/
├── train_species_lab.py, app.py, requirements.txt
├── best_plant_species_model.keras, species_labels.json
├── results/      execution_log.txt, pip logs, fast_mode/, full_mode/, diagnostics/, ui_tests/
├── screenshots/  real screenshots captured during the lab
└── reports/      Plant_Species_Detection_Lab_Report.pdf
```

## Notes

* The app never trains; it loads the saved model once with `st.cache_resource`.
* Upload and camera images go through the same `classify()` pipeline: RGB, a 160×160 bilinear resize, and the
  model's internal rescaling.
* The model always outputs one of the five species. A confidence below 60 % shows a warning, but
  a threshold cannot reliably reject every non-flower image.
