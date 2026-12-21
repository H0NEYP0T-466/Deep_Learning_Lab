# %% [markdown]
# # Deep Learning Lab — Lab Task 04
# ## Binary Classification (Sigmoid and Binary Cross-Entropy)
#
# **Name:** Muhammad Fezan · **Roll No:** Fall-23-BSCS-466 · **Section:** L
# **Course:** Deep Learning Lab · **Instructor:** Miss Farwa
#
# **Objective:** Train a binary classifier and choose a decision threshold that fits a medical use case.
#
# **Scenario:** A hospital wants a screening tool that flags possibly malignant tumours from the Breast Cancer Wisconsin data (`sklearn.datasets.load_breast_cancer`). Missing a malignant case is far more dangerous than a false alarm. Malignant is made the positive class: `y = 1 - data.target`.
#
# The last cell packs every figure, table and measured number into
# `Fall-23-BSCS-466_LabTask04_outputs.zip`.

# %% ===== SETUP =====
import os, json, csv, random, zipfile, importlib.util, subprocess, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)

if importlib.util.find_spec("tensorflow") is None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "tensorflow"], check=False)
import tensorflow as tf
tf.random.set_seed(SEED)

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (confusion_matrix, classification_report,
                             accuracy_score, recall_score, precision_score)

def _find_root():
    for cand in ("/kaggle/working", "/content"):
        if Path(cand).exists():
            return Path(cand)
    return Path.cwd()

ROOT = _find_root()
TASK = "LabTask04"
OUT = ROOT / f"{TASK}_outputs"
FIG, TAB = OUT / "figures", OUT / "tables"
for d in (OUT, FIG, TAB):
    d.mkdir(parents=True, exist_ok=True)

METRICS = {}

def record(key, value):
    if isinstance(value, (np.floating, np.integer)):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        value = None
    METRICS[str(key)] = value
    print(f"{key}: {value}")

def savefig(fig, name):
    path = FIG / f"{name}.png"
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    print("figure ->", path.name)
    return path

def savetable(name, rows):
    path = TAB / f"{name}.csv"
    with open(path, "w", newline="") as f:
        csv.writer(f).writerows(rows)
    print(f"table -> {name}.csv")
    return path

print("TensorFlow:", tf.__version__)
print("output dir:", OUT)

# %% [markdown]
# ## Part (a) — Class distribution, stratified split and scaling
#
# `load_breast_cancer()` ships 569 samples and 30 features. In sklearn the target is 0 = malignant and 1 = benign, so the labels are flipped (`y = 1 - data.target`) to make **malignant = 1** (the positive class). The data is split 80/20 with `stratify=y`, and `StandardScaler` is fitted on the training set only, then applied to both sets.

# %% ===== PART (a) =====
data = load_breast_cancer()
X_raw, y = data.data, 1 - data.target
print("dataset:", X_raw.shape, "| features:", len(data.feature_names))
print("positive class (malignant) = 1, negative class (benign) = 0")

malignant = int((y == 1).sum())
benign = int((y == 0).sum())
print(f"class distribution: malignant = {malignant} ({100*malignant/len(y):.1f}%) | benign = {benign} ({100*benign/len(y):.1f}%)")
record("a_total_samples", int(len(y)))
record("a_malignant_count", malignant)
record("a_benign_count", benign)
record("a_malignant_pct", round(100 * malignant / len(y), 2))
record("a_benign_pct", round(100 * benign / len(y), 2))
record("a_features", int(X_raw.shape[1]))

savetable("a_class_distribution", [
    ["class", "label", "count", "percentage"],
    ["malignant", 1, malignant, round(100 * malignant / len(y), 2)],
    ["benign", 0, benign, round(100 * benign / len(y), 2)],
])

fig, ax = plt.subplots(figsize=(5.5, 3.8))
ax.bar(["Benign (0)", "Malignant (1)"], [benign, malignant], color=["tab:blue", "tab:red"])
for i, v in enumerate([benign, malignant]):
    ax.text(i, v + 5, f"{v} ({100*v/len(y):.1f}%)", ha="center")
ax.set_ylabel("number of samples")
ax.set_title("Breast Cancer Wisconsin — class distribution")
ax.set_ylim(0, max(benign, malignant) * 1.18)
savefig(fig, "a_class_distribution")

X_train, X_test, y_train, y_test = train_test_split(
    X_raw, y, test_size=0.2, random_state=SEED, stratify=y
)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)   # fitted on training data only
X_test_scaled = scaler.transform(X_test)         # test data only transformed

print("train shape:", X_train_scaled.shape, "| test shape:", X_test_scaled.shape)
print("train positive:", int(y_train.sum()), "| test positive:", int(y_test.sum()))
print("train mean after scaling (first 3 features):", np.round(X_train_scaled.mean(axis=0)[:3], 4))
print("test mean after scaling  (first 3 features):", np.round(X_test_scaled.mean(axis=0)[:3], 4))

record("a_train_samples", int(X_train_scaled.shape[0]))
record("a_test_samples", int(X_test_scaled.shape[0]))
record("a_train_malignant", int(y_train.sum()))
record("a_test_malignant", int(y_test.sum()))

# %% [markdown]
# The classes are mildly imbalanced (more benign than malignant), so the split is stratified to keep the same malignant/benign ratio in train and test. Scaling uses only the training statistics — the test set never influences the mean or standard deviation, which would leak information into the evaluation.

# %% [markdown]
# ## Part (b) — Build and train the binary classifier
#
# Architecture: `Dense(32, relu) → Dense(16, relu) → Dense(1, sigmoid)`, compiled with Adam, binary cross-entropy and accuracy. Trained with a validation split of 0.2 for 30 epochs.

# %% ===== PART (b) =====
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(X_train_scaled.shape[1],)),
    tf.keras.layers.Dense(32, activation="relu"),
    tf.keras.layers.Dense(16, activation="relu"),
    tf.keras.layers.Dense(1, activation="sigmoid"),
])
model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
model.summary()

history = model.fit(
    X_train_scaled, y_train,
    epochs=30, batch_size=32, validation_split=0.2, verbose=2,
)

record("b_epochs", 30)
record("b_batch_size", 32)
record("b_params", int(model.count_params()))
record("b_final_train_loss", round(float(history.history["loss"][-1]), 4))
record("b_final_val_loss", round(float(history.history["val_loss"][-1]), 4))
record("b_final_train_acc", round(float(history.history["accuracy"][-1]), 4))
record("b_final_val_acc", round(float(history.history["val_accuracy"][-1]), 4))

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(history.history["loss"], label="train")
axes[0].plot(history.history["val_loss"], label="validation")
axes[0].set_title("Binary cross-entropy loss"); axes[0].set_xlabel("epoch"); axes[0].set_ylabel("loss")
axes[0].legend(); axes[0].grid(alpha=0.3)
axes[1].plot(history.history["accuracy"], label="train")
axes[1].plot(history.history["val_accuracy"], label="validation")
axes[1].set_title("Accuracy"); axes[1].set_xlabel("epoch"); axes[1].set_ylabel("accuracy")
axes[1].legend(); axes[1].grid(alpha=0.3)
savefig(fig, "b_training_curves")

# %% [markdown]
# Both curves converge smoothly: training and validation loss fall together and accuracy rises to the high 90s, with no sign of divergence.

# %% [markdown]
# ## Part (c) — Confusion matrix and classification report at thresholds 0.5 and 0.3
#
# The sigmoid output is a probability of malignancy. The threshold converts it to a class: `pred = 1` when `prob ≥ threshold`. Lowering the threshold from 0.5 to 0.3 flags more cases as malignant, which should raise recall (sensitivity) for the malignant class at the cost of more false positives.

# %% ===== PART (c) =====
y_prob = model.predict(X_test_scaled, verbose=0).ravel()

def evaluate_threshold(th, tag):
    y_pred = (y_prob >= th).astype(int)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    report = classification_report(y_test, y_pred, target_names=["benign", "malignant"], digits=4, output_dict=True)
    print(f"\n===== threshold {th} =====")
    print("confusion matrix [[TN, FP], [FN, TP]]:")
    print(cm)
    print(classification_report(y_test, y_pred, target_names=["benign", "malignant"], digits=4))
    record(f"c_th{int(th*10)}_tn", int(tn))
    record(f"c_th{int(th*10)}_fp", int(fp))
    record(f"c_th{int(th*10)}_fn", int(fn))
    record(f"c_th{int(th*10)}_tp", int(tp))
    record(f"c_th{int(th*10)}_accuracy", round(float(accuracy_score(y_test, y_pred)), 4))
    record(f"c_th{int(th*10)}_malignant_recall", round(float(report["malignant"]["recall"]), 4))
    record(f"c_th{int(th*10)}_malignant_precision", round(float(report["malignant"]["precision"]), 4))
    record(f"c_th{int(th*10)}_malignant_f1", round(float(report["malignant"]["f1-score"]), 4))
    record(f"c_th{int(th*10)}_benign_recall", round(float(report["benign"]["recall"]), 4))
    rows = [["class", "precision", "recall", "f1-score", "support"]]
    for cls in ["benign", "malignant"]:
        r = report[cls]
        rows.append([cls, round(r["precision"], 4), round(r["recall"], 4), round(r["f1-score"], 4), int(r["support"])])
    rows.append(["accuracy", "", "", round(report["accuracy"], 4), int(report["macro avg"]["support"])])
    savetable(f"c_classification_report_th{int(th*10)}", rows)
    return cm

cm_05 = evaluate_threshold(0.5, "0.5")
cm_03 = evaluate_threshold(0.3, "0.3")

savetable("c_confusion_matrices", [
    ["threshold", "TN", "FP", "FN", "TP"],
    ["0.5", int(cm_05[0, 0]), int(cm_05[0, 1]), int(cm_05[1, 0]), int(cm_05[1, 1])],
    ["0.3", int(cm_03[0, 0]), int(cm_03[0, 1]), int(cm_03[1, 0]), int(cm_03[1, 1])],
])

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, cm, title in [(axes[0], cm_05, "Threshold 0.5"), (axes[1], cm_03, "Threshold 0.3")]:
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=13)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["pred benign", "pred malignant"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["true benign", "true malignant"])
    ax.set_title(title)
savefig(fig, "c_confusion_matrices")

r05 = METRICS["c_th5_malignant_recall"]
r03 = METRICS["c_th3_malignant_recall"]
p05 = METRICS["c_th5_malignant_precision"]
p03 = METRICS["c_th3_malignant_precision"]
print(f"\nmalignant recall: 0.5 -> {r05:.4f} | 0.3 -> {r03:.4f}")
print(f"malignant precision: 0.5 -> {p05:.4f} | 0.3 -> {p03:.4f}")
print(f"missed malignant (FN): 0.5 -> {METRICS['c_th5_fn']} | 0.3 -> {METRICS['c_th3_fn']}")
print(f"false alarms (FP): 0.5 -> {METRICS['c_th5_fp']} | 0.3 -> {METRICS['c_th3_fp']}")

# %% [markdown]
# **Threshold decision.** For a hospital screening tool the cost of a false negative (missing a malignant tumour) is far higher than a false positive (an extra check on a benign case). Threshold 0.3 raises malignant recall (fewer missed cancers) at the price of more false positives and slightly lower precision, so **0.3 is the better threshold for this use case** — the measured recall values are in the table above and in `RESULTS.md`.

# %% ===== SUMMARY + ZIP =====
with open(OUT / "metrics.json", "w") as f:
    json.dump(METRICS, f, indent=2)

lines = ["# RESULTS — Lab Task 04: Binary Classification (Breast Cancer)", ""]
for k, v in METRICS.items():
    lines.append(f"- **{k}**: {v}")
(OUT / "RESULTS.md").write_text("\n".join(lines) + "\n")

zip_path = ROOT / "Fall-23-BSCS-466_LabTask04_outputs.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted(OUT.rglob("*")):
        if p.is_file():
            z.write(p, p.relative_to(OUT))

print("RESULTS.md written")
print("ZIP:", zip_path)
print("files:", sorted(p.name for p in OUT.rglob("*") if p.is_file()))
