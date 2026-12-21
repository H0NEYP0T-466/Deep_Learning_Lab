# %% [markdown]
# # Deep Learning Lab — Lab Task 03
# ## Digit Recognition with an MLP on MNIST
#
# **Name:** Muhammad Fezan · **Roll No:** Fall-23-BSCS-466 · **Section:** L
# **Course:** Deep Learning Lab · **Instructor:** Miss Farwa
#
# **Objective:** Build, check and train an MLP that reads handwritten digits.
#
# **Scenario:** Pakistan Post wants to read the handwritten postal codes on envelopes automatically. As a first prototype you will train an MLP on the MNIST digits (28 × 28 grayscale images, 10 classes).
#
# The last cell packs every figure, table and measured number into
# `Fall-23-BSCS-466_LabTask03_outputs.zip`.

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

def _find_root():
    for cand in ("/kaggle/working", "/content"):
        if Path(cand).exists():
            return Path(cand)
    return Path.cwd()

ROOT = _find_root()
TASK = "LabTask03"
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
# ## Part (a) — Load, normalise, flatten and display MNIST
#
# MNIST is loaded through `tf.keras.datasets.mnist`. Pixels are scaled from `0–255` to `0–1` (float32), and each 28 × 28 image is flattened into a 784-value vector. Nine training images are shown with their labels.

# %% ===== PART (a) =====
(x_train_img, y_train), (x_test_img, y_test) = tf.keras.datasets.mnist.load_data()
print("raw train:", x_train_img.shape, x_train_img.dtype, "| raw test:", x_test_img.shape)
print("pixel range before scaling:", int(x_train_img.min()), "to", int(x_train_img.max()))

x_train = (x_train_img.astype("float32") / 255.0).reshape(-1, 784)
x_test = (x_test_img.astype("float32") / 255.0).reshape(-1, 784)
print("normalised train:", x_train.shape, "| pixel range:", float(x_train.min()), "to", float(x_train.max()))
print("normalised test :", x_test.shape)
print("class labels:", np.unique(y_train).tolist())

record("a_train_samples", int(x_train.shape[0]))
record("a_test_samples", int(x_test.shape[0]))
record("a_features", int(x_train.shape[1]))
record("a_num_classes", int(len(np.unique(y_train))))

fig, axes = plt.subplots(3, 3, figsize=(6.5, 6.8))
for i, ax in enumerate(axes.ravel()):
    ax.imshow(x_train_img[i], cmap="gray")
    ax.set_title(f"label: {int(y_train[i])}")
    ax.axis("off")
savefig(fig, "a_sample_images")

savetable("a_sample_labels", [["image_index", "label"]] + [[i, int(y_train[i])] for i in range(9)])

# %% [markdown]
# The nine samples are legible handwritten digits with their ground-truth labels; every image is now a 784-length vector of numbers in `[0, 1]`, which is the input format the MLP expects.

# %% [markdown]
# ## Part (b) — Build the MLP and count parameters by hand
#
# Architecture: `784 → Dense(128, relu) → Dense(64, relu) → Dense(10, softmax)`.
#
# **By hand** (each Dense layer has `inputs × units` weights + `units` biases):
#
# - `Dense(128)`: 784 × 128 + 128 = 100,352 + 128 = **100,480**
# - `Dense(64)`: 128 × 64 + 64 = 8,192 + 64 = **8,256**
# - `Dense(10)`: 64 × 10 + 10 = 640 + 10 = **650**
# - **Total = 109,386**

# %% ===== PART (b) =====
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(784,)),
    tf.keras.layers.Dense(128, activation="relu", name="dense_128"),
    tf.keras.layers.Dense(64, activation="relu", name="dense_64"),
    tf.keras.layers.Dense(10, activation="softmax", name="dense_10"),
])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.summary()

hand = {
    "dense_128": (784 * 128 + 128, "784*128 + 128"),
    "dense_64": (128 * 64 + 64, "128*64 + 64"),
    "dense_10": (64 * 10 + 10, "64*10 + 10"),
}
model_params = {l.name: int(l.count_params()) for l in model.layers if l.count_params() > 0}
rows = [["layer", "calculation", "hand_parameters", "model_summary_parameters", "match"]]
total_hand = 0
for name, (hp, formula) in hand.items():
    mp = model_params.get(name, None)
    total_hand += hp
    rows.append([name, formula, hp, mp, hp == mp])
rows.append(["TOTAL", "sum of the three layers", total_hand, int(model.count_params()), total_hand == int(model.count_params())])
savetable("b_param_calculation", rows)

print("hand total     :", total_hand)
print("model.summary():", model.count_params())
print("match:", total_hand == int(model.count_params()))
record("b_hand_total_params", total_hand)
record("b_model_total_params", int(model.count_params()))
record("b_params_match", bool(total_hand == int(model.count_params())))
record("b_dense_128_params", hand["dense_128"][0])
record("b_dense_64_params", hand["dense_64"][0])
record("b_dense_10_params", hand["dense_10"][0])

# %% [markdown]
# The hand calculation and `model.summary()` agree on every layer and on the total of 109,386 trainable parameters.

# %% [markdown]
# ## Part (c) — Train (batch 64 vs batch 256)
#
# Both runs use the same architecture, Adam, sparse categorical cross-entropy, 5 epochs and `validation_split=0.1`; the only difference is the batch size (64 vs 256).

# %% ===== PART (c) =====
def build_model():
    m = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(784,)),
        tf.keras.layers.Dense(128, activation="relu", name="dense_128"),
        tf.keras.layers.Dense(64, activation="relu", name="dense_64"),
        tf.keras.layers.Dense(10, activation="softmax", name="dense_10"),
    ])
    m.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return m

def plot_curves(hist, title, fname):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(hist.history["accuracy"], marker="o", label="train")
    axes[0].plot(hist.history["val_accuracy"], marker="o", label="validation")
    axes[0].set_title("Accuracy"); axes[0].set_xlabel("epoch"); axes[0].set_ylabel("accuracy")
    axes[0].legend(); axes[0].grid(alpha=0.3)
    axes[1].plot(hist.history["loss"], marker="o", label="train")
    axes[1].plot(hist.history["val_loss"], marker="o", label="validation")
    axes[1].set_title("Loss"); axes[1].set_xlabel("epoch"); axes[1].set_ylabel("loss")
    axes[1].legend(); axes[1].grid(alpha=0.3)
    fig.suptitle(title)
    savefig(fig, fname)

# --- batch size 64 ---
model_64 = build_model()
t0 = time.time()
hist_64 = model_64.fit(x_train, y_train, epochs=5, batch_size=64,
                       validation_split=0.1, verbose=2)
time_64 = time.time() - t0
loss_64, acc_64 = model_64.evaluate(x_test, y_test, verbose=0)
print(f"[batch 64] test accuracy = {acc_64:.4f} | test loss = {loss_64:.4f} | train time = {time_64:.1f}s")
plot_curves(hist_64, "MLP on MNIST — batch_size = 64, 5 epochs", "c_curves_bs64")

record("c_bs64_test_accuracy", round(float(acc_64), 4))
record("c_bs64_test_loss", round(float(loss_64), 4))
record("c_bs64_final_train_acc", round(float(hist_64.history["accuracy"][-1]), 4))
record("c_bs64_final_val_acc", round(float(hist_64.history["val_accuracy"][-1]), 4))
record("c_bs64_time_sec", round(time_64, 1))
record("c_bs64_steps_per_epoch", int(np.ceil(x_train.shape[0] * 0.9 / 64)))

# --- batch size 256 ---
model_256 = build_model()
t0 = time.time()
hist_256 = model_256.fit(x_train, y_train, epochs=5, batch_size=256,
                         validation_split=0.1, verbose=2)
time_256 = time.time() - t0
loss_256, acc_256 = model_256.evaluate(x_test, y_test, verbose=0)
print(f"[batch 256] test accuracy = {acc_256:.4f} | test loss = {loss_256:.4f} | train time = {time_256:.1f}s")
plot_curves(hist_256, "MLP on MNIST — batch_size = 256, 5 epochs", "c_curves_bs256")

record("c_bs256_test_accuracy", round(float(acc_256), 4))
record("c_bs256_test_loss", round(float(loss_256), 4))
record("c_bs256_final_train_acc", round(float(hist_256.history["accuracy"][-1]), 4))
record("c_bs256_final_val_acc", round(float(hist_256.history["val_accuracy"][-1]), 4))
record("c_bs256_time_sec", round(time_256, 1))
record("c_bs256_steps_per_epoch", int(np.ceil(x_train.shape[0] * 0.9 / 256)))

savetable("c_batch_comparison", [
    ["batch_size", "epochs", "steps_per_epoch", "train_accuracy", "val_accuracy", "test_accuracy", "test_loss", "train_time_sec"],
    [64, 5, int(np.ceil(x_train.shape[0] * 0.9 / 64)),
     round(float(hist_64.history["accuracy"][-1]), 4), round(float(hist_64.history["val_accuracy"][-1]), 4),
     round(float(acc_64), 4), round(float(loss_64), 4), round(time_64, 1)],
    [256, 5, int(np.ceil(x_train.shape[0] * 0.9 / 256)),
     round(float(hist_256.history["accuracy"][-1]), 4), round(float(hist_256.history["val_accuracy"][-1]), 4),
     round(float(acc_256), 4), round(float(loss_256), 4), round(time_256, 1)],
])

# combined curve comparison (test accuracy bars + loss)
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(hist_64.history["val_accuracy"], marker="o", label="bs=64 val")
axes[0].plot(hist_256.history["val_accuracy"], marker="o", label="bs=256 val")
axes[0].set_title("Validation accuracy per epoch"); axes[0].set_xlabel("epoch"); axes[0].set_ylabel("accuracy")
axes[0].legend(); axes[0].grid(alpha=0.3)
axes[1].bar(["bs=64", "bs=256"], [acc_64, acc_256], color=["tab:blue", "tab:orange"])
axes[1].set_ylim(0.9, 1.0)
axes[1].set_title("Test accuracy after 5 epochs"); axes[1].set_ylabel("accuracy")
for i, v in enumerate([acc_64, acc_256]):
    axes[1].text(i, v + 0.002, f"{v:.4f}", ha="center")
savefig(fig, "c_batch_comparison")

# %% [markdown]
# Both batch sizes converge within 5 epochs. Batch 64 takes more optimizer steps per epoch (844 vs 211), so it usually reaches a slightly higher validation/test accuracy; batch 256 sees more samples per step and finishes each epoch faster, with a small accuracy gap. The comparison table records the measured values.

# %% ===== SUMMARY + ZIP =====
with open(OUT / "metrics.json", "w") as f:
    json.dump(METRICS, f, indent=2)

lines = ["# RESULTS — Lab Task 03: Digit Recognition with an MLP on MNIST", ""]
for k, v in METRICS.items():
    lines.append(f"- **{k}**: {v}")
(OUT / "RESULTS.md").write_text("\n".join(lines) + "\n")

zip_path = ROOT / "Fall-23-BSCS-466_LabTask03_outputs.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted(OUT.rglob("*")):
        if p.is_file():
            z.write(p, p.relative_to(OUT))

print("RESULTS.md written")
print("ZIP:", zip_path)
print("files:", sorted(p.name for p in OUT.rglob("*") if p.is_file()))
