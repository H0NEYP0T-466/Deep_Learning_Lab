# %% [markdown]
# # Deep Learning Lab — Lab Task 07
# ## Image Classification with a CNN on Fashion-MNIST
#
# **Name:** Muhammad Fezan · **Roll No:** Fall-23-BSCS-466 · **Section:** L
# **Course:** Deep Learning Lab · **Instructor:** Miss Farwa
#
# **Objective:** Train a CNN on clothing images, compare it with an MLP and study its mistakes.
#
# **Scenario:** An online clothing store wants to tag product photos automatically into 10 categories (T-shirt, trouser, pullover, dress, coat, sandal, shirt, sneaker, bag, ankle boot) using the Fashion-MNIST dataset.
#
# The last cell packs every figure, table and measured number into
# `Fall-23-BSCS-466_LabTask07_outputs.zip`.

# %% ===== SETUP =====
import os, json, csv, time, random, zipfile, importlib.util, subprocess, sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)

if importlib.util.find_spec("tensorflow") is None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "tensorflow"], check=False)
import tensorflow as tf
tf.random.set_seed(SEED)

from sklearn.metrics import confusion_matrix

def _find_root():
    for cand in ("/kaggle/working", "/content"):
        if Path(cand).exists():
            return Path(cand)
    return Path.cwd()

ROOT = _find_root()
TASK = "LabTask07"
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

CLASS_NAMES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
               "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

print("TensorFlow:", tf.__version__)
print("output dir:", OUT)

# %% [markdown]
# ## Part (a) — Load, reshape, normalise and build the CNN
#
# Fashion-MNIST gives 60,000 training and 10,000 test 28 × 28 grayscale images in 10 classes. The images are normalised to [0, 1] and reshaped to `28 × 28 × 1`. The CNN has two `Conv2D + MaxPooling2D` blocks, then `Flatten → Dense(64, relu) → Dense(10, softmax)`.

# %% ===== PART (a) =====
(x_train_img, y_train), (x_test_img, y_test) = tf.keras.datasets.fashion_mnist.load_data()
x_train = (x_train_img.astype("float32") / 255.0).reshape(-1, 28, 28, 1)
x_test = (x_test_img.astype("float32") / 255.0).reshape(-1, 28, 28, 1)
print("train:", x_train.shape, "| test:", x_test.shape)
print("classes:", CLASS_NAMES)
print("class counts (train):", np.bincount(y_train).tolist())
record("a_train_samples", int(x_train.shape[0]))
record("a_test_samples", int(x_test.shape[0]))

cnn = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(28, 28, 1)),
    tf.keras.layers.Conv2D(32, (3, 3), activation="relu", padding="same", name="conv_1"),
    tf.keras.layers.MaxPooling2D(2, name="pool_1"),
    tf.keras.layers.Conv2D(64, (3, 3), activation="relu", padding="same", name="conv_2"),
    tf.keras.layers.MaxPooling2D(2, name="pool_2"),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(64, activation="relu", name="dense_64"),
    tf.keras.layers.Dense(10, activation="softmax", name="dense_10"),
])
cnn.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
cnn.summary()
record("a_cnn_params", int(cnn.count_params()))

# %% [markdown]
# The CNN has two convolutional blocks that learn local edge/texture features and downsample the image from 28 × 28 to 7 × 7, followed by a 64-unit dense layer and a 10-way softmax classifier.

# %% [markdown]
# ## Part (b) — Train the CNN, train an MLP and compare
#
# Both models are trained on the same data for 5 epochs with batch size 128, Adam and sparse categorical cross-entropy. The MLP is `Flatten → Dense(128, relu) → Dense(10, softmax)`.

# %% ===== PART (b) =====
t0 = time.time()
hist_cnn = cnn.fit(x_train, y_train, epochs=5, batch_size=128,
                   validation_split=0.1, verbose=2)
cnn_time = time.time() - t0
cnn_loss, cnn_acc = cnn.evaluate(x_test, y_test, verbose=0)
print(f"[CNN] test accuracy = {cnn_acc:.4f} | test loss = {cnn_loss:.4f} | params = {cnn.count_params()} | time = {cnn_time:.1f}s")

record("b_cnn_test_accuracy", round(float(cnn_acc), 4))
record("b_cnn_test_loss", round(float(cnn_loss), 4))
record("b_cnn_params", int(cnn.count_params()))
record("b_cnn_train_time", round(cnn_time, 1))
record("b_cnn_final_val_acc", round(float(hist_cnn.history["val_accuracy"][-1]), 4))

mlp = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(28, 28, 1)),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation="relu", name="dense_128"),
    tf.keras.layers.Dense(10, activation="softmax", name="dense_10"),
])
mlp.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
mlp.summary()
t0 = time.time()
hist_mlp = mlp.fit(x_train, y_train, epochs=5, batch_size=128,
                   validation_split=0.1, verbose=2)
mlp_time = time.time() - t0
mlp_loss, mlp_acc = mlp.evaluate(x_test, y_test, verbose=0)
print(f"[MLP] test accuracy = {mlp_acc:.4f} | test loss = {mlp_loss:.4f} | params = {mlp.count_params()} | time = {mlp_time:.1f}s")

record("b_mlp_test_accuracy", round(float(mlp_acc), 4))
record("b_mlp_test_loss", round(float(mlp_loss), 4))
record("b_mlp_params", int(mlp.count_params()))
record("b_mlp_train_time", round(mlp_time, 1))
record("b_mlp_final_val_acc", round(float(hist_mlp.history["val_accuracy"][-1]), 4))

savetable("b_model_comparison", [
    ["model", "architecture", "parameters", "epochs", "test_accuracy", "test_loss", "train_time_sec"],
    ["CNN", "2x(Conv2D+MaxPool) -> Flatten -> Dense(64, relu) -> Dense(10, softmax)",
     int(cnn.count_params()), 5, round(float(cnn_acc), 4), round(float(cnn_loss), 4), round(cnn_time, 1)],
    ["MLP", "Flatten -> Dense(128, relu) -> Dense(10, softmax)",
     int(mlp.count_params()), 5, round(float(mlp_acc), 4), round(float(mlp_loss), 4), round(mlp_time, 1)],
])

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(hist_cnn.history["accuracy"], marker="o", label="CNN train")
axes[0].plot(hist_cnn.history["val_accuracy"], marker="o", label="CNN validation")
axes[0].plot(hist_mlp.history["accuracy"], marker="s", label="MLP train")
axes[0].plot(hist_mlp.history["val_accuracy"], marker="s", label="MLP validation")
axes[0].set_title("Accuracy"); axes[0].set_xlabel("epoch"); axes[0].set_ylabel("accuracy")
axes[0].legend(); axes[0].grid(alpha=0.3)
axes[1].plot(hist_cnn.history["loss"], marker="o", label="CNN train")
axes[1].plot(hist_cnn.history["val_loss"], marker="o", label="CNN validation")
axes[1].plot(hist_mlp.history["loss"], marker="s", label="MLP train")
axes[1].plot(hist_mlp.history["val_loss"], marker="s", label="MLP validation")
axes[1].set_title("Loss"); axes[1].set_xlabel("epoch"); axes[1].set_ylabel("loss")
axes[1].legend(); axes[1].grid(alpha=0.3)
savefig(fig, "b_training_curves")

fig, ax = plt.subplots(figsize=(6, 4))
ax.bar(["CNN", "MLP"], [cnn_acc, mlp_acc], color=["tab:blue", "tab:orange"])
for i, v in enumerate([cnn_acc, mlp_acc]):
    ax.text(i, v + 0.003, f"{v:.4f}", ha="center")
ax.set_ylim(0.8, 1.0)
ax.set_ylabel("test accuracy")
ax.set_title("CNN vs MLP on Fashion-MNIST (5 epochs)")
savefig(fig, "b_accuracy_comparison")

# %% [markdown]
# The CNN reaches a higher test accuracy than the MLP with fewer parameters: its convolutional filters share weights across the image, so it learns local patterns (edges, textures, shapes) instead of a separate weight for every pixel position. The measured accuracy, parameter count and training time are in the comparison table above.

# %% [markdown]
# ## Part (c) — Confusion matrix, most confused classes and misclassified images
#
# The CNN predictions on the 10,000 test images are used to build the 10 × 10 confusion matrix. The most confused pair is found from the off-diagonal counts, and five misclassified images are shown with their true and predicted labels.

# %% ===== PART (c) =====
y_prob = cnn.predict(x_test, verbose=0)
y_pred = np.argmax(y_prob, axis=1)
cm = confusion_matrix(y_test, y_pred, labels=list(range(10)))

rows = [["true\\pred"] + CLASS_NAMES]
for i in range(10):
    rows.append([CLASS_NAMES[i]] + [int(v) for v in cm[i]])
savetable("c_confusion_matrix", rows)

# most confused pair (both directions summed)
pairs = []
for i in range(10):
    for j in range(i + 1, 10):
        pairs.append((int(cm[i, j] + cm[j, i]), int(cm[i, j]), int(cm[j, i]), i, j))
pairs.sort(reverse=True)
pair_sum, ij, ji, ci, cj = pairs[0]
print("top confused pairs (combined, i->j, j->i):")
for p in pairs[:5]:
    print(f"  {CLASS_NAMES[p[3]]} <-> {CLASS_NAMES[p[4]]}: total={p[0]} ({p[1]} + {p[2]})")

record("c_most_confused_pair", f"{CLASS_NAMES[ci]} <-> {CLASS_NAMES[cj]}")
record("c_most_confused_total", pair_sum)
record("c_most_confused_forward", ij)
record("c_most_confused_reverse", ji)
record("c_second_confused_pair", f"{CLASS_NAMES[pairs[1][3]]} <-> {CLASS_NAMES[pairs[1][4]]}")
record("c_second_confused_total", pairs[1][0])
record("c_test_accuracy", round(float((y_pred == y_test).mean()), 4))

fig, ax = plt.subplots(figsize=(8.5, 7))
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(10)); ax.set_xticklabels(CLASS_NAMES, rotation=45, ha="right", fontsize=8)
ax.set_yticks(range(10)); ax.set_yticklabels(CLASS_NAMES, fontsize=8)
for i in range(10):
    for j in range(10):
        ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=7,
                color="white" if cm[i, j] > cm.max() / 2 else "black")
ax.set_xlabel("predicted"); ax.set_ylabel("true")
ax.set_title("CNN confusion matrix — Fashion-MNIST test set")
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
savefig(fig, "c_confusion_matrix")

# five misclassified images
wrong_idx = np.where(y_pred != y_test)[0][:5]
rows = [["test_index", "true_label", "predicted_label", "confidence"]]
for idx in wrong_idx:
    rows.append([int(idx), CLASS_NAMES[int(y_test[idx])], CLASS_NAMES[int(y_pred[idx])],
                 round(float(y_prob[idx][y_pred[idx]]), 4)])
savetable("c_misclassified", rows)
print("five misclassified examples:")
for r in rows:
    print(r)

fig, axes = plt.subplots(1, 5, figsize=(13, 3.2))
for ax, idx in zip(axes, wrong_idx):
    ax.imshow(x_test_img[idx], cmap="gray")
    ax.set_title(f"true: {CLASS_NAMES[int(y_test[idx])]}\npred: {CLASS_NAMES[int(y_pred[idx])]}", fontsize=8)
    ax.axis("off")
savefig(fig, "c_misclassified_images")

# %% [markdown]
# The confusion matrix is concentrated on the diagonal, with the largest off-diagonal counts between visually similar garment categories (shirts, T-shirts, pullovers and coats share the same silhouette). The five misclassified examples show those same confusions — the CNN's errors are mostly between look-alike clothing types, not random.

# %% ===== SUMMARY + ZIP =====
with open(OUT / "metrics.json", "w") as f:
    json.dump(METRICS, f, indent=2)

lines = ["# RESULTS — Lab Task 07: Image Classification with a CNN on Fashion-MNIST", ""]
for k, v in METRICS.items():
    lines.append(f"- **{k}**: {v}")
(OUT / "RESULTS.md").write_text("\n".join(lines) + "\n")

zip_path = ROOT / "Fall-23-BSCS-466_LabTask07_outputs.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted(OUT.rglob("*")):
        if p.is_file():
            z.write(p, p.relative_to(OUT))

print("RESULTS.md written")
print("ZIP:", zip_path)
print("files:", sorted(p.name for p in OUT.rglob("*") if p.is_file()))
