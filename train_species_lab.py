"""Plant Species Detection with CNNs - training, fine-tuning and evaluation.

Follows the official lab template (TODOs 1-6 completed) and adds the evaluation
artefacts required for the report (JSON/CSV metrics, curves, confusion
matrices, comparison chart). Runs on CPU (tensorflow-cpu).

Usage (from the project folder, with the virtual environment active):
    python train_species_lab.py

FAST_LAB_MODE = True  -> 40% / 15% / 15% split, outputs in results/fast_mode/
FAST_LAB_MODE = False -> 65% / 17% / 18% split, final model + labels saved in
                         the project root, outputs in results/full_mode/
"""
import csv
import json
import os
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
from sklearn.metrics import classification_report, confusion_matrix

import matplotlib
matplotlib.use("Agg")  # headless plotting
import matplotlib.pyplot as plt  # noqa: E402

IMG_SIZE = 160
BATCH_SIZE = 32
FAST_LAB_MODE = False  # Set to False for full dataset split
BASE_EPOCHS = 5
HEAD_EPOCHS = 4
FINETUNE_EPOCHS = 3
FINETUNE_LAST_N = 25
SEED = 42

PROJECT_DIR = Path(__file__).resolve().parent
MODE_NAME = "fast_mode" if FAST_LAB_MODE else "full_mode"
OUT_DIR = PROJECT_DIR / "results" / MODE_NAME
OUT_DIR.mkdir(parents=True, exist_ok=True)
# The final deliverables live in the project root; fast-mode copies stay in
# results/fast_mode/ so a development run never overwrites the final model.
ARTEFACT_DIR = OUT_DIR if FAST_LAB_MODE else PROJECT_DIR

tf.keras.utils.set_random_seed(SEED)

# Colours: categorical slot 1 (blue) = Baseline CNN, slot 2 (orange) = MobileNetV2.
C_BASE, C_MNET, C_THIRD = "#257de0", "#f47230", "#00b894"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TEXT,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "savefig.dpi": 150, "savefig.bbox": "tight",
})


def banner(text):
    print("\n" + "=" * 70 + f"\n{text}\n" + "=" * 70, flush=True)


banner(f"PLANT SPECIES LAB  |  mode={MODE_NAME}  |  TF {tf.__version__}  |  "
       f"devices={[d.device_type for d in tf.config.list_physical_devices()]}")

# 1. Load train / val / test splits from tf_flowers
if FAST_LAB_MODE:
    splits = ["train[:40%]", "train[40%:55%]", "train[55%:70%]"]
else:
    splits = ["train[:65%]", "train[65%:82%]", "train[82%:]"]

(ds_train, ds_val, ds_test), ds_info = tfds.load(
    "tf_flowers",
    split=splits,
    with_info=True,
    as_supervised=True,
)

class_names = ds_info.features["label"].names
num_classes = len(class_names)
print("Species:", class_names)
print("Splits:", splits)


# TODO 1 (completed): Print class counts in ds_train to check class balance
def count_labels(ds):
    counts = np.zeros(num_classes, dtype=int)
    for lbl in ds.map(lambda img, y: y).as_numpy_iterator():
        counts[lbl] += 1
    return counts


banner("TODO 1 - DATASET AUDIT: class counts per split")
split_counts = {name: count_labels(ds) for name, ds in
                (("train", ds_train), ("val", ds_val), ("test", ds_test))}
print(f"{'Species':<12}{'train':>8}{'val':>8}{'test':>8}{'train %':>10}")
for i, name in enumerate(class_names):
    tr = split_counts["train"][i]
    print(f"{name:<12}{tr:>8}{split_counts['val'][i]:>8}"
          f"{split_counts['test'][i]:>8}{tr / split_counts['train'].sum():>10.1%}")
totals = {k: int(v.sum()) for k, v in split_counts.items()}
print(f"{'TOTAL':<12}{totals['train']:>8}{totals['val']:>8}{totals['test']:>8}")
imbalance_ratio = float(split_counts["train"].max() / split_counts["train"].min())
print(f"Train imbalance ratio (largest / smallest class): {imbalance_ratio:.2f}"
      f"  -> {'moderately imbalanced' if imbalance_ratio > 1.3 else 'roughly balanced'}")

with open(OUT_DIR / "class_distribution.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["species", "train", "val", "test"])
    for i, name in enumerate(class_names):
        w.writerow([name] + [int(split_counts[s][i]) for s in ("train", "val", "test")])

fig, ax = plt.subplots(figsize=(7.5, 3.6))
x = np.arange(num_classes)
for k, (split, col) in enumerate((("train", C_BASE), ("val", C_MNET), ("test", C_THIRD))):
    bars = ax.bar(x + (k - 1) * 0.27, split_counts[split], width=0.25, color=col,
                  label=f"{split} (n={totals[split]})", edgecolor="white", linewidth=1)
    if split == "train":
        ax.bar_label(bars, fontsize=8, color=TEXT, padding=2)
ax.set_xticks(x, [c.title() for c in class_names])
ax.set_ylabel("Images")
ax.set_title(f"tf_flowers class distribution ({MODE_NAME.replace('_', ' ')})", loc="left")
ax.legend(frameon=False, ncol=3, loc="upper right")
ax.grid(axis="x", visible=False)
fig.savefig(OUT_DIR / "class_distribution.png")
plt.close(fig)


def prep_base(image, label):
    image = tf.image.resize(image, (IMG_SIZE, IMG_SIZE))
    return tf.cast(image, tf.float32), label


# TODO 2 (completed): Keras Sequential data_augmentation pipeline
data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.15),
    tf.keras.layers.RandomZoom(0.15),
], name="augmentation")


def prep_train(image, label):
    image = tf.image.resize(image, (IMG_SIZE, IMG_SIZE))
    image = tf.cast(image, tf.float32)
    # TODO 3 (completed): augmentation is applied to TRAINING images only
    aug_img = data_augmentation(image, training=True)
    return aug_img, label


train_ds = (
    ds_train.map(prep_train, num_parallel_calls=tf.data.AUTOTUNE)
    .shuffle(500, seed=SEED)
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)
val_ds = (
    ds_val.map(prep_base, num_parallel_calls=tf.data.AUTOTUNE)
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)
test_ds = (
    ds_test.map(prep_base, num_parallel_calls=tf.data.AUTOTUNE)
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)


# 2. Architecture 1: Baseline CNN from scratch
def build_baseline_cnn(input_shape, n_classes, head="gap"):
    inputs = tf.keras.Input(shape=input_shape)
    x = tf.keras.layers.Rescaling(1.0 / 255.0)(inputs)

    # TODO 4 (completed): 3 x [Conv2D(ReLU) -> BatchNormalization -> MaxPooling2D]
    # (32, 64, 128 filters, kernel_size=3, activation="relu" as in the PDF hint).
    # BN momentum 0.9 (Keras default 0.99): with only 5 short epochs the default
    # moving statistics lag behind the weights, which made the fast-mode model
    # predict a single class in inference mode (see results/diagnostics/).
    for filters in (32, 64, 128):
        x = tf.keras.layers.Conv2D(filters, kernel_size=3, activation="relu")(x)
        x = tf.keras.layers.BatchNormalization(momentum=0.9)(x)
        x = tf.keras.layers.MaxPooling2D()(x)

    if head == "gap":
        x = tf.keras.layers.GlobalAveragePooling2D()(x)
    else:  # only used to measure the parameter count of a Flatten head (Q2)
        x = tf.keras.layers.Flatten()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(n_classes, activation="softmax")(x)
    return tf.keras.Model(inputs, outputs, name="baseline_cnn")


# 3. Architecture 2: MobileNetV2 Transfer Learning + Fine-Tuning
def build_mobilenet_model(input_shape, n_classes):
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=input_shape)
    x = tf.keras.layers.Rescaling(1.0 / 127.5, offset=-1.0)(inputs)
    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    outputs = tf.keras.layers.Dense(n_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs, name="mobilenet_v2")
    return model, base_model


def evaluate_on_test(model, dataset, labels):
    y_true, y_pred = [], []
    for x_batch, y_batch in dataset:
        probs = model.predict(x_batch, verbose=0)
        y_true.extend(y_batch.numpy().tolist())
        y_pred.extend(np.argmax(probs, axis=1).tolist())

    # TODO 5 (completed): confusion matrix + classification report, with all
    # class IDs kept in label order even if a class is absent.
    ids = list(range(len(labels)))
    cm = confusion_matrix(y_true, y_pred, labels=ids)
    print("Confusion matrix (rows = true, cols = predicted):")
    print("            " + "".join(f"{l[:10]:>11}" for l in labels))
    for i, row in enumerate(cm):
        print(f"{labels[i][:10]:<12}" + "".join(f"{v:>11}" for v in row))
    print(classification_report(y_true, y_pred, labels=ids, target_names=labels,
                                digits=3, zero_division=0))
    acc = float(np.mean(np.array(y_true) == np.array(y_pred)))
    report = classification_report(y_true, y_pred, labels=ids, target_names=labels,
                                   digits=3, zero_division=0, output_dict=True)
    return acc, cm, report


def most_confused(cm, labels):
    off = cm.copy()
    np.fill_diagonal(off, 0)
    i, j = np.unravel_index(np.argmax(off), off.shape)
    sym = off + off.T
    a, b = np.unravel_index(np.argmax(np.triu(sym, 1)), sym.shape)
    return {"directed": f"{labels[i]} -> {labels[j]}", "directed_count": int(off[i, j]),
            "pair": f"{labels[a]} <-> {labels[b]}", "pair_count": int(sym[a, b])}


def history_rows(hist, offset=0, phase=""):
    h = hist.history
    return [{"epoch": offset + e + 1, "phase": phase,
             "accuracy": h["accuracy"][e], "val_accuracy": h["val_accuracy"][e],
             "loss": h["loss"][e], "val_loss": h["val_loss"][e]}
            for e in range(len(h["accuracy"]))]


# Train Baseline CNN
banner(f"BASELINE CNN - training {BASE_EPOCHS} epochs (Adam 1e-3, CPU)")
t0 = time.time()
baseline_model = build_baseline_cnn((IMG_SIZE, IMG_SIZE, 3), num_classes)
baseline_model.summary()
baseline_model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
base_hist = baseline_model.fit(train_ds, validation_data=val_ds,
                               epochs=BASE_EPOCHS, verbose=2)
baseline_time = time.time() - t0
baseline_val_acc = baseline_model.evaluate(val_ds, verbose=0)[1]
print(f"Baseline CNN done in {baseline_time:.1f} s - val acc {baseline_val_acc:.2%}")

# Train MobileNetV2 (Head first, then fine-tune top layers)
banner(f"MOBILENETV2 - phase 1: train classification head, {HEAD_EPOCHS} epochs "
       "(base frozen, Adam 1e-3)")
t1 = time.time()
mobilenet_model, base_model = build_mobilenet_model(
    (IMG_SIZE, IMG_SIZE, 3), num_classes)
mobilenet_model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
print(f"Trainable weights (head only): "
      f"{sum(int(np.prod(w.shape)) for w in mobilenet_model.trainable_weights):,}")
head_hist = mobilenet_model.fit(train_ds, validation_data=val_ds,
                                epochs=HEAD_EPOCHS, verbose=2)

# TODO 6 (completed): Unfreeze base_model, keep all layers except the last 25
# frozen, recompile with Adam(1e-4) and fit for FINETUNE_EPOCHS. The base call
# inside the model graph stays at training=False (BatchNorm in inference mode).
banner(f"MOBILENETV2 - phase 2: fine-tune last {FINETUNE_LAST_N} of "
       f"{len(base_model.layers)} base layers, {FINETUNE_EPOCHS} epochs (Adam 1e-4)")
base_model.trainable = True
for layer in base_model.layers[:-FINETUNE_LAST_N]:
    layer.trainable = False
n_trainable_layers = sum(layer.trainable for layer in base_model.layers)
print(f"Trainable base layers: {n_trainable_layers} / {len(base_model.layers)} "
      f"(first trainable: {base_model.layers[-FINETUNE_LAST_N].name})")
mobilenet_model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-4),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
print(f"Trainable weights (fine-tuning): "
      f"{sum(int(np.prod(w.shape)) for w in mobilenet_model.trainable_weights):,}")
ft_hist = mobilenet_model.fit(train_ds, validation_data=val_ds,
                              initial_epoch=HEAD_EPOCHS,
                              epochs=HEAD_EPOCHS + FINETUNE_EPOCHS, verbose=2)

mobilenet_time = time.time() - t1
mobilenet_val_acc = mobilenet_model.evaluate(val_ds, verbose=0)[1]
print(f"MobileNetV2 done in {mobilenet_time:.1f} s - val acc {mobilenet_val_acc:.2%}")

# Select using validation accuracy, not held-out test accuracy.
best_model = (mobilenet_model if mobilenet_val_acc >= baseline_val_acc
              else baseline_model)
model_path = ARTEFACT_DIR / "best_plant_species_model.keras"
labels_path = ARTEFACT_DIR / "species_labels.json"
best_model.save(model_path)
with open(labels_path, "w", encoding="utf-8") as f:
    json.dump(class_names, f, indent=2)

# Evaluate both models on the held-out test set.
banner("HELD-OUT TEST EVALUATION")
print(f"\n--- Baseline CNN ({baseline_time:.1f} s) ---")
baseline_test_acc, base_cm, base_rep = evaluate_on_test(baseline_model, test_ds, class_names)
print(f"Validation: {baseline_val_acc:.2%}; Test: {baseline_test_acc:.2%}")
print(f"\n--- MobileNetV2 ({mobilenet_time:.1f} s) ---")
mobilenet_test_acc, mnet_cm, mnet_rep = evaluate_on_test(mobilenet_model, test_ds, class_names)
print(f"Validation: {mobilenet_val_acc:.2%}; Test: {mobilenet_test_acc:.2%}")
print(f"Saved best model ({best_model.name}) -> {model_path}")
print(f"Saved labels -> {labels_path}")

# ---------------------------------------------------------------- artefacts
flatten_params = build_baseline_cnn((IMG_SIZE, IMG_SIZE, 3), num_classes,
                                    head="flatten").count_params()
models_info = {
    "baseline_cnn": dict(model=baseline_model, time=baseline_time, val=baseline_val_acc,
                         test=baseline_test_acc, cm=base_cm, rep=base_rep,
                         hist=history_rows(base_hist, 0, "train")),
    "mobilenet_v2": dict(model=mobilenet_model, time=mobilenet_time, val=mobilenet_val_acc,
                         test=mobilenet_test_acc, cm=mnet_cm, rep=mnet_rep,
                         hist=history_rows(head_hist, 0, "head")
                         + history_rows(ft_hist, HEAD_EPOCHS, "fine-tune")),
}

results = {
    "mode": MODE_NAME, "splits": splits, "img_size": IMG_SIZE, "batch_size": BATCH_SIZE,
    "epochs": {"baseline": BASE_EPOCHS, "head": HEAD_EPOCHS, "finetune": FINETUNE_EPOCHS},
    "class_names": class_names,
    "class_counts": {k: v.tolist() for k, v in split_counts.items()},
    "train_imbalance_ratio": imbalance_ratio,
    "selected_model": best_model.name, "selection_criterion": "validation accuracy",
    "tensorflow_version": tf.__version__,
    "flatten_head_param_count_for_comparison": int(flatten_params),
    "models": {},
}
for key, m in models_info.items():
    rep = m["rep"]
    results["models"][key] = {
        "training_time_s": round(m["time"], 1),
        "val_accuracy": round(float(m["val"]), 4),
        "test_accuracy": round(float(m["test"]), 4),
        "total_params": int(m["model"].count_params()),
        "trainable_params": int(sum(int(np.prod(w.shape)) for w in m["model"].trainable_weights)),
        "macro_avg": rep["macro avg"], "weighted_avg": rep["weighted avg"],
        "per_class": {c: rep[c] for c in class_names},
        "confusion_matrix": m["cm"].tolist(),
        "most_confused": most_confused(m["cm"], class_names),
        "history": m["hist"],
    }

with open(OUT_DIR / "evaluation_results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)

with open(OUT_DIR / "model_comparison.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["model", "training_time_s", "val_accuracy", "test_accuracy",
                "macro_precision", "macro_recall", "macro_f1", "total_params",
                "most_confused_pair", "pair_errors", "selected"])
    for key, r in results["models"].items():
        w.writerow([key, r["training_time_s"], r["val_accuracy"], r["test_accuracy"],
                    round(r["macro_avg"]["precision"], 4), round(r["macro_avg"]["recall"], 4),
                    round(r["macro_avg"]["f1-score"], 4), r["total_params"],
                    r["most_confused"]["pair"], r["most_confused"]["pair_count"],
                    key == best_model.name])

with open(OUT_DIR / "per_class_metrics.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["model", "species", "precision", "recall", "f1", "support"])
    for key, r in results["models"].items():
        for c in class_names:
            pc = r["per_class"][c]
            w.writerow([key, c, round(pc["precision"], 4), round(pc["recall"], 4),
                        round(pc["f1-score"], 4), int(pc["support"])])

for key, r in results["models"].items():
    with open(OUT_DIR / f"history_{key}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(r["history"][0].keys()))
        w.writeheader()
        w.writerows(r["history"])
    with open(OUT_DIR / f"confusion_matrix_{key}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["true \\ predicted"] + class_names)
        for i, row in enumerate(r["confusion_matrix"]):
            w.writerow([class_names[i]] + row)

# Curves: accuracy and loss for both models
titles = {"baseline_cnn": "Baseline CNN", "mobilenet_v2": "MobileNetV2 (head + fine-tune)"}
for metric, fname in (("accuracy", "accuracy_curves.png"), ("loss", "loss_curves.png")):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    all_vals = [h[k] for r in results["models"].values() for h in r["history"]
                for k in (metric, f"val_{metric}")]
    lims = (0, 1.02) if metric == "accuracy" else (0, max(all_vals) * 1.08)
    for ax, (key, r) in zip(axes, results["models"].items()):
        ep = [h["epoch"] for h in r["history"]]
        ax.set_ylim(*lims)
        ax.plot(ep, [h[metric] for h in r["history"]], color=C_BASE, lw=2,
                marker="o", ms=5, label="training")
        ax.plot(ep, [h[f"val_{metric}"] for h in r["history"]], color=C_MNET, lw=2,
                marker="o", ms=5, label="validation")
        if key == "mobilenet_v2":
            ax.axvline(HEAD_EPOCHS + 0.5, color=MUTED, ls="--", lw=1)
            ax.text(HEAD_EPOCHS + 0.6, ax.get_ylim()[1], "fine-tuning starts",
                    va="top", fontsize=8, color=MUTED)
        ax.set_title(titles[key], loc="left")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(metric.capitalize())
        ax.set_xticks(ep)
        ax.legend(frameon=False)
    fig.suptitle(f"Training vs validation {metric} ({MODE_NAME.replace('_', ' ')})",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_DIR / fname)
    plt.close(fig)

# Confusion matrices side by side
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
short = [c.title() for c in class_names]
for ax, (key, r) in zip(axes, results["models"].items()):
    cm = np.array(r["confusion_matrix"])
    ax.imshow(cm, cmap="Blues")
    ax.grid(False)
    for i in range(num_classes):
        for j in range(num_classes):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=10,
                    color="white" if cm[i, j] > cm.max() * 0.55 else TEXT)
    ax.set_xticks(range(num_classes), short, rotation=30, ha="right")
    ax.set_yticks(range(num_classes), short)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"{titles[key].split(' (')[0]} - test acc {r['test_accuracy']:.1%}", loc="left")
fig.suptitle(f"Held-out test confusion matrices ({MODE_NAME.replace('_', ' ')})",
             x=0.01, ha="left", fontweight="bold")
fig.tight_layout()
fig.savefig(OUT_DIR / "confusion_matrices.png")
plt.close(fig)

# Model comparison: accuracy (left) and training time (right) - two charts, one axis each
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1.6, 1]})
keys = list(results["models"])
names = ["Baseline CNN", "MobileNetV2"]
cols = [C_BASE, C_MNET]
groups = [("Validation", "val_accuracy"), ("Test", "test_accuracy"),
          ("Macro F1", None)]
xg = np.arange(len(groups))
for k, key in enumerate(keys):
    r = results["models"][key]
    vals = [r["val_accuracy"], r["test_accuracy"], r["macro_avg"]["f1-score"]]
    bars = ax1.bar(xg + (k - 0.5) * 0.36, vals, width=0.34, color=cols[k],
                   label=names[k], edgecolor="white", linewidth=1)
    ax1.bar_label(bars, labels=[f"{v:.1%}" for v in vals], fontsize=8, padding=2, color=TEXT)
ax1.set_xticks(xg, [g[0] for g in groups])
ax1.set_ylim(0, 1.08)
ax1.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
ax1.set_title("Accuracy and macro F1", loc="left")
ax1.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
ax1.grid(axis="x", visible=False)
times = [results["models"][k]["training_time_s"] for k in keys]
bars = ax2.barh(names, times, color=cols, height=0.5, edgecolor="white")
ax2.bar_label(bars, labels=[f"{t:.0f} s" for t in times], fontsize=8, padding=3, color=TEXT)
ax2.set_xlabel("Training time on CPU (s)")
ax2.set_title("Training time", loc="left")
ax2.grid(axis="y", visible=False)
ax2.set_xlim(0, max(times) * 1.25)
fig.suptitle(f"Model comparison ({MODE_NAME.replace('_', ' ')}) - selected by validation "
             f"accuracy: {titles[best_model.name].split(' (')[0]}",
             x=0.01, ha="left", fontweight="bold")
fig.tight_layout()
fig.savefig(OUT_DIR / "model_comparison.png")
plt.close(fig)

banner("SUMMARY")
print(f"{'Metric':<26}{'Baseline CNN':>16}{'MobileNetV2':>16}")
rb, rm = results["models"]["baseline_cnn"], results["models"]["mobilenet_v2"]
print(f"{'Training time (s)':<26}{rb['training_time_s']:>16.1f}{rm['training_time_s']:>16.1f}")
print(f"{'Validation accuracy':<26}{rb['val_accuracy']:>16.2%}{rm['val_accuracy']:>16.2%}")
print(f"{'Test accuracy':<26}{rb['test_accuracy']:>16.2%}{rm['test_accuracy']:>16.2%}")
print(f"{'Macro F1 (test)':<26}{rb['macro_avg']['f1-score']:>16.3f}{rm['macro_avg']['f1-score']:>16.3f}")
print(f"{'Most confused pair':<26}{rb['most_confused']['pair']:>16}  /  {rm['most_confused']['pair']}")
print(f"Selected model (by validation accuracy): {best_model.name}")
print(f"Results written to {OUT_DIR}")
