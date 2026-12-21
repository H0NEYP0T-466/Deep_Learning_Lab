# %% [markdown]
# # Deep Learning Lab — Lab Task 06
# ## Convolution, Padding, Stride and Pooling by Hand
#
# **Name:** Muhammad Fezan · **Roll No:** Fall-23-BSCS-466 · **Section:** L
# **Course:** Deep Learning Lab · **Instructor:** Miss Farwa
#
# **Objective:** Understand what a CNN layer does by computing convolution, pooling and output sizes yourself.
#
# **Scenario:** A phone camera app needs to find vertical edges in a photo. The task uses a 5 × 5 image with a 3 × 3 kernel for part (a) and a 4 × 4 feature map for part (c).
#
# The last cell packs every figure, table and measured number into
# `Fall-23-BSCS-466_LabTask06_outputs.zip`.

# %% ===== SETUP =====
import os, json, csv, random, zipfile, importlib.util, subprocess, sys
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
TASK = "LabTask06"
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
# ## Part (a) — Convolve the 5 × 5 image with the 3 × 3 kernel by hand
#
# Image (5 × 5):
#
# ```
# 0  0  10 10 10
# 0  0  10 10 10
# 0  0  10 10 10
# 0  0  10 10 10
# 0  0  10 10 10
# ```
#
# Kernel (3 × 3):
#
# ```
# -1  0  1
# -1  0  1
# -1  0  1
# ```
#
# With stride 1 and no padding the output is 3 × 3. For each output cell, the 3 × 3 patch is multiplied element-wise with the kernel and summed. Every row of the patch behaves the same, so one row contributes `-1·a + 0·b + 1·c = c − a`:
#
# - Output column 1 (patch columns 0–2: `[0, 0, 10]`): `10 − 0 = 10` per row → 10 + 10 + 10 = **30**
# - Output column 2 (patch columns 1–3: `[0, 10, 10]`): `10 − 0 = 10` per row → **30**
# - Output column 3 (patch columns 2–4: `[10, 10, 10]`): `10 − 10 = 0` per row → **0**
#
# So the 3 × 3 output is `[[30, 30, 0], [30, 30, 0], [30, 30, 0]]`.

# %% ===== PART (a) =====
image = np.array([
    [0, 0, 10, 10, 10],
    [0, 0, 10, 10, 10],
    [0, 0, 10, 10, 10],
    [0, 0, 10, 10, 10],
    [0, 0, 10, 10, 10],
], dtype=np.float32)

kernel = np.array([
    [-1, 0, 1],
    [-1, 0, 1],
    [-1, 0, 1],
], dtype=np.float32)

# hand calculation (nested loops, stride 1, no padding)
out = np.zeros((3, 3), dtype=np.float32)
for i in range(3):
    for j in range(3):
        patch = image[i:i + 3, j:j + 3]
        out[i, j] = float(np.sum(patch * kernel))
print("output by hand (numpy loops):")
print(out)

# TensorFlow verification (tf.nn.conv2d computes cross-correlation, same as the hand sum)
img_tf = tf.constant(image.reshape(1, 5, 5, 1))
ker_tf = tf.constant(kernel.reshape(3, 3, 1, 1))
out_tf = tf.nn.conv2d(img_tf, ker_tf, strides=1, padding="VALID").numpy().reshape(3, 3)
print("output from tf.nn.conv2d:")
print(out_tf)
diff = float(np.max(np.abs(out - out_tf)))
print("max |hand - tf.nn.conv2d| =", diff)

record("a_output_shape", str(out.shape))
record("a_output_matrix", out.tolist())
record("a_max_diff_vs_tf", diff)
record("a_output_rows", [30, 30, 0])

savetable("a_conv_output", [["", "col_1", "col_2", "col_3"]] +
          [[f"row_{i+1}", int(out[i, 0]), int(out[i, 1]), int(out[i, 2])] for i in range(3)])

fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
axes[0].imshow(image, cmap="gray", vmin=0, vmax=10)
for i in range(5):
    for j in range(5):
        axes[0].text(j, i, int(image[i, j]), ha="center", va="center", color="w" if image[i, j] < 5 else "k")
axes[0].set_title("Input image (5x5)")
axes[1].imshow(kernel, cmap="RdBu", vmin=-1, vmax=1)
for i in range(3):
    for j in range(3):
        axes[1].text(j, i, int(kernel[i, j]), ha="center", va="center")
axes[1].set_title("Kernel (3x3)")
axes[2].imshow(out, cmap="viridis")
for i in range(3):
    for j in range(3):
        axes[2].text(j, i, int(out[i, j]), ha="center", va="center", color="w")
axes[2].set_title("Output feature map (3x3)")
for ax in axes:
    ax.set_xticks([]); ax.set_yticks([])
savefig(fig, "a_convolution_visual")

# %% [markdown]
# **What the result shows:** the kernel is a vertical-edge detector (`-1, 0, +1` across columns). The output is 30 wherever the 3 × 3 window crosses the boundary from dark (0) to bright (10) — the left edge of the bright region — and 0 where the window sits entirely inside the uniform bright area. So the feature map marks the vertical edge and suppresses flat regions; the negative values that would appear for a bright-to-dark transition are just mirrored in sign.

# %% [markdown]
# ## Part (b) — Output shapes and parameters of a small CNN
#
# Input: `28 × 28 × 1`.
#
# 1. `Conv2D(32, (3, 3), padding='same')` → output `28 × 28 × 32`; parameters = 3·3·1·32 + 32 = 288 + 32 = **320**
# 2. `MaxPooling2D(2)` → output `14 × 14 × 32`; parameters = **0**
# 3. `Conv2D(64, (3, 3))` (valid padding) → `floor((14 − 3)/1) + 1 = 12` → output `12 × 12 × 64`; parameters = 3·3·32·64 + 64 = 18,432 + 64 = **18,496**
# 4. `MaxPooling2D(2)` → output `6 × 6 × 64`; parameters = **0**
#
# **Total parameters = 18,816**

# %% ===== PART (b) =====
cnn = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(28, 28, 1)),
    tf.keras.layers.Conv2D(32, (3, 3), padding="same", activation="relu", name="conv_1"),
    tf.keras.layers.MaxPooling2D(2, name="pool_1"),
    tf.keras.layers.Conv2D(64, (3, 3), activation="relu", name="conv_2"),
    tf.keras.layers.MaxPooling2D(2, name="pool_2"),
])
cnn.summary()

hand_shapes = [
    ["conv_1", "28 x 28 x 32", 3 * 3 * 1 * 32 + 32],
    ["pool_1", "14 x 14 x 32", 0],
    ["conv_2", "12 x 12 x 64", 3 * 3 * 32 * 64 + 64],
    ["pool_2", "6 x 6 x 64", 0],
]
rows = [["layer", "hand_output_shape", "hand_parameters", "model_parameters", "match"]]
total_hand = 0
for name, shape, hp in hand_shapes:
    layer = cnn.get_layer(name)
    mp = int(layer.count_params())
    total_hand += hp
    rows.append([name, shape, hp, mp, hp == mp])
rows.append(["TOTAL", "6 x 6 x 64 (final)", total_hand, int(cnn.count_params()), total_hand == int(cnn.count_params())])
savetable("b_layer_shapes", rows)

print("hand total params:", total_hand, "| model.summary():", cnn.count_params(), "| match:", total_hand == int(cnn.count_params()))
record("b_conv1_params", 320)
record("b_conv2_params", 18496)
record("b_total_params", int(cnn.count_params()))
record("b_total_params_hand", total_hand)
record("b_shapes_match", bool(total_hand == int(cnn.count_params())))

# %% [markdown]
# `model.summary()` confirms every hand-computed output shape and parameter count: 320 + 18,496 = 18,816 parameters, ending at `6 × 6 × 64`.

# %% [markdown]
# ## Part (c) — 2 × 2 max pooling with stride 2 on a 4 × 4 feature map
#
# Feature map:
#
# ```
# 1  3  2  1
# 4  6  5  2
# 7  2  9  1
# 3  8  4  6
# ```
#
# The map is split into four non-overlapping 2 × 2 windows; the maximum of each window is kept:
#
# - top-left `[[1, 3], [4, 6]]` → **6**
# - top-right `[[2, 1], [5, 2]]` → **5**
# - bottom-left `[[7, 2], [3, 8]]` → **8**
# - bottom-right `[[9, 1], [4, 6]]` → **9**
#
# Output = `[[6, 5], [8, 9]]`.

# %% ===== PART (c) =====
fmap = np.array([
    [1, 3, 2, 1],
    [4, 6, 5, 2],
    [7, 2, 9, 1],
    [3, 8, 4, 6],
], dtype=np.float32)

pooled = np.zeros((2, 2), dtype=np.float32)
for i in range(2):
    for j in range(2):
        pooled[i, j] = fmap[2 * i:2 * i + 2, 2 * j:2 * j + 2].max()
print("max pooled output by hand:")
print(pooled)

pool_layer = tf.keras.layers.MaxPooling2D(pool_size=2, strides=2)
pooled_tf = pool_layer(fmap.reshape(1, 4, 4, 1)).numpy().reshape(2, 2)
print("output from MaxPooling2D:")
print(pooled_tf)
diff = float(np.max(np.abs(pooled - pooled_tf)))
print("max |hand - MaxPooling2D| =", diff)

record("c_pool_output", pooled.tolist())
record("c_max_diff_vs_tf", diff)

savetable("c_maxpool_output", [["", "col_1", "col_2"], ["row_1", int(pooled[0, 0]), int(pooled[0, 1])], ["row_2", int(pooled[1, 0]), int(pooled[1, 1])]])

fig, axes = plt.subplots(1, 2, figsize=(8, 3.8))
axes[0].imshow(fmap, cmap="Blues")
for i in range(4):
    for j in range(4):
        axes[0].text(j, i, int(fmap[i, j]), ha="center", va="center", fontsize=12)
axes[0].set_title("Input feature map (4x4)")
axes[1].imshow(pooled, cmap="Greens")
for i in range(2):
    for j in range(2):
        axes[1].text(j, i, int(pooled[i, j]), ha="center", va="center", fontsize=14)
axes[1].set_title("After 2x2 max pooling, stride 2 (2x2)")
for ax in axes:
    ax.set_xticks([]); ax.set_yticks([])
savefig(fig, "c_maxpool_visual")

# %% [markdown]
# The hand pooling and `MaxPooling2D(pool_size=2, strides=2)` give the same `[[6, 5], [8, 9]]`. Pooling halves each spatial dimension, keeps the strongest activation in every 2 × 2 block, and adds no parameters.

# %% ===== SUMMARY + ZIP =====
with open(OUT / "metrics.json", "w") as f:
    json.dump(METRICS, f, indent=2)

lines = ["# RESULTS — Lab Task 06: Convolution, Padding, Stride and Pooling by Hand", ""]
for k, v in METRICS.items():
    lines.append(f"- **{k}**: {v}")
(OUT / "RESULTS.md").write_text("\n".join(lines) + "\n")

zip_path = ROOT / "Fall-23-BSCS-466_LabTask06_outputs.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted(OUT.rglob("*")):
        if p.is_file():
            z.write(p, p.relative_to(OUT))

print("RESULTS.md written")
print("ZIP:", zip_path)
print("files:", sorted(p.name for p in OUT.rglob("*") if p.is_file()))
