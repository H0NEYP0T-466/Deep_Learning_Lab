# %% [markdown]
# # Deep Learning Lab — Lab Task 05
# ## Multi-Class Classification (Softmax and Categorical Cross-Entropy)
#
# **Name:** Muhammad Fezan · **Roll No:** Fall-23-BSCS-466 · **Section:** L
# **Course:** Deep Learning Lab · **Instructor:** Miss Farwa
#
# **Objective:** Train a softmax classifier for three classes and read its probability outputs.
#
# **Scenario:** A wine distributor receives bottles from three vineyards and wants to identify the vineyard from 13 chemical measurements (`sklearn.datasets.load_wine`: 178 samples, 3 classes).
#
# The last cell packs every figure, table and measured number into
# `Fall-23-BSCS-466_LabTask05_outputs.zip`.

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

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from tensorflow.keras.utils import to_categorical

def _find_root():
    for cand in ("/kaggle/working", "/content"):
        if Path(cand).exists():
            return Path(cand)
    return Path.cwd()

ROOT = _find_root()
TASK = "LabTask05"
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
# ## Part (a) — Split, scale and one-hot encode
#
# The 178 samples are split 80/20 (stratified) and the 13 features are standardised with a `StandardScaler` fitted on the training set only. Labels are converted from integers `0, 1, 2` into one-hot vectors with `to_categorical`.

# %% ===== PART (a) =====
wine = load_wine()
X_raw, y = wine.data, wine.target
print("dataset:", X_raw.shape, "| classes:", list(wine.target_names), "| class counts:", np.bincount(y).tolist())

X_train, X_test, y_train, y_test = train_test_split(
    X_raw, y, test_size=0.2, random_state=SEED, stratify=y
)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

y_train_cat = to_categorical(y_train, num_classes=3)
y_test_cat = to_categorical(y_test, num_classes=3)

print("train shape:", X_train_scaled.shape, "| test shape:", X_test_scaled.shape)
print("first three one-hot encoded training labels:")
print(y_train_cat[:3])
print("first three integer labels:", y_train[:3].tolist())

record("a_samples", int(X_raw.shape[0]))
record("a_features", int(X_raw.shape[1]))
record("a_classes", 3)
record("a_class_counts", [int(v) for v in np.bincount(y)])
record("a_train_samples", int(X_train_scaled.shape[0]))
record("a_test_samples", int(X_test_scaled.shape[0]))

rows = [["sample", "integer_label", "class_0", "class_1", "class_2"]]
for i in range(3):
    rows.append([i, int(y_train[i]), int(y_train_cat[i][0]), int(y_train_cat[i][1]), int(y_train_cat[i][2])])
savetable("a_encoded_labels", rows)

# %% [markdown]
# Each label is now a 3-element vector with a single 1 at the true class index and 0 elsewhere — exactly what categorical cross-entropy compares against the softmax output.

# %% [markdown]
# ## Part (b) — Build the softmax classifier and count parameters by hand
#
# Architecture: `13 → Dense(16, relu) → Dense(3, softmax)`, compiled with Adam and categorical cross-entropy.
#
# **By hand:**
#
# - `Dense(16)`: 13 × 16 + 16 = 208 + 16 = **224**
# - `Dense(3)`: 16 × 3 + 3 = 48 + 3 = **51**
# - **Total = 275**

# %% ===== PART (b) =====
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(13,)),
    tf.keras.layers.Dense(16, activation="relu", name="dense_16"),
    tf.keras.layers.Dense(3, activation="softmax", name="dense_3"),
])
model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
model.summary()

hand = {
    "dense_16": (13 * 16 + 16, "13*16 + 16"),
    "dense_3": (16 * 3 + 3, "16*3 + 3"),
}
model_params = {l.name: int(l.count_params()) for l in model.layers if l.count_params() > 0}
rows = [["layer", "calculation", "hand_parameters", "model_summary_parameters", "match"]]
total_hand = 0
for name, (hp, formula) in hand.items():
    mp = model_params.get(name, None)
    total_hand += hp
    rows.append([name, formula, hp, mp, hp == mp])
rows.append(["TOTAL", "sum of the two layers", total_hand, int(model.count_params()), total_hand == int(model.count_params())])
savetable("b_param_calculation", rows)
print("hand total:", total_hand, "| model.summary():", model.count_params(), "| match:", total_hand == int(model.count_params()))
record("b_dense_16_params", hand["dense_16"][0])
record("b_dense_3_params", hand["dense_3"][0])
record("b_hand_total_params", total_hand)
record("b_model_total_params", int(model.count_params()))
record("b_params_match", bool(total_hand == int(model.count_params())))

# %% [markdown]
# The hand calculation matches `model.summary()` on every layer and on the total of 275 trainable parameters.

# %% [markdown]
# ## Part (c) — Train, evaluate and read softmax probabilities
#
# The model is trained for 100 epochs (batch 16, validation split 0.2). Test accuracy and the confusion matrix are reported, then the softmax probability vector of three test samples is printed with the predicted class (`argmax`) and the true class.

# %% ===== PART (c) =====
history = model.fit(
    X_train_scaled, y_train_cat,
    epochs=100, batch_size=16, validation_split=0.2, verbose=2,
)

loss_test, acc_test = model.evaluate(X_test_scaled, y_test_cat, verbose=0)
y_prob = model.predict(X_test_scaled, verbose=0)
y_pred = np.argmax(y_prob, axis=1)

print(f"test accuracy = {acc_test:.4f} | test loss = {loss_test:.4f}")
print("confusion matrix (rows = true, cols = predicted):")
cm = confusion_matrix(y_test, y_pred)
print(cm)
print(classification_report(y_test, y_pred, target_names=list(wine.target_names), digits=4))

record("c_epochs", 100)
record("c_batch_size", 16)
record("c_test_accuracy", round(float(acc_test), 4))
record("c_test_loss", round(float(loss_test), 4))
record("c_final_train_acc", round(float(history.history["accuracy"][-1]), 4))
record("c_final_val_acc", round(float(history.history["val_accuracy"][-1]), 4))

savetable("c_confusion_matrix", [
    ["", "pred_class_0", "pred_class_1", "pred_class_2"],
    ["true_class_0", int(cm[0, 0]), int(cm[0, 1]), int(cm[0, 2])],
    ["true_class_1", int(cm[1, 0]), int(cm[1, 1]), int(cm[1, 2])],
    ["true_class_2", int(cm[2, 0]), int(cm[2, 1]), int(cm[2, 2])],
])

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(history.history["accuracy"], label="train")
axes[0].plot(history.history["val_accuracy"], label="validation")
axes[0].set_title("Accuracy"); axes[0].set_xlabel("epoch"); axes[0].set_ylabel("accuracy")
axes[0].legend(); axes[0].grid(alpha=0.3)
axes[1].plot(history.history["loss"], label="train")
axes[1].plot(history.history["val_loss"], label="validation")
axes[1].set_title("Categorical cross-entropy loss"); axes[1].set_xlabel("epoch"); axes[1].set_ylabel("loss")
axes[1].legend(); axes[1].grid(alpha=0.3)
savefig(fig, "c_training_curves")

fig, ax = plt.subplots(figsize=(5.2, 4.4))
im = ax.imshow(cm, cmap="Blues")
for i in range(3):
    for j in range(3):
        ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=13)
ax.set_xticks([0, 1, 2]); ax.set_xticklabels(wine.target_names)
ax.set_yticks([0, 1, 2]); ax.set_yticklabels(wine.target_names)
ax.set_xlabel("predicted"); ax.set_ylabel("true")
ax.set_title(f"Confusion matrix — test accuracy {acc_test:.3f}")
savefig(fig, "c_confusion_matrix")

# softmax probabilities of three test samples
rows = [["test_index", "true_class", "p_class_0", "p_class_1", "p_class_2", "predicted_class", "predicted_label", "correct"]]
for i in range(3):
    p = y_prob[i]
    pred = int(np.argmax(p))
    rows.append([i, int(y_test[i]), round(float(p[0]), 4), round(float(p[1]), 4), round(float(p[2]), 4),
                 pred, str(wine.target_names[pred]), bool(pred == y_test[i])])
savetable("c_probabilities", rows)
print("\nsoftmax probabilities for the first three test samples:")
for r in rows:
    print(r)

for i in range(3):
    record(f"c_sample{i}_probs", [round(float(v), 4) for v in y_prob[i]])
    record(f"c_sample{i}_true", int(y_test[i]))
    record(f"c_sample{i}_pred", int(np.argmax(y_prob[i])))

# %% [markdown]
# **When to use `sparse_categorical_crossentropy` instead?** When the labels are kept as integer class indices (`0, 1, 2`) instead of one-hot vectors. It computes the same loss (it picks the log-probability of the true index) without calling `to_categorical`, which saves memory and avoids a large one-hot matrix when there are many classes — the output layer still uses `softmax`.

# %% ===== SUMMARY + ZIP =====
with open(OUT / "metrics.json", "w") as f:
    json.dump(METRICS, f, indent=2)

lines = ["# RESULTS — Lab Task 05: Multi-Class Classification (Wine)", ""]
for k, v in METRICS.items():
    lines.append(f"- **{k}**: {v}")
(OUT / "RESULTS.md").write_text("\n".join(lines) + "\n")

zip_path = ROOT / "Fall-23-BSCS-466_LabTask05_outputs.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted(OUT.rglob("*")):
        if p.is_file():
            z.write(p, p.relative_to(OUT))

print("RESULTS.md written")
print("ZIP:", zip_path)
print("files:", sorted(p.name for p in OUT.rglob("*") if p.is_file()))
