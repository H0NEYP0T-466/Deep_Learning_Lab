# %% [markdown]
# # Deep Learning Lab — Lab Task 01
# ## TensorFlow and Keras Basics
#
# **Name:** Muhammad Fezan · **Roll No:** Fall-23-BSCS-466 · **Section:** L
# **Course:** Deep Learning Lab · **Instructor:** Miss Farwa
#
# **Objective:** Work with tensors and train a one-neuron Keras model that learns a real-life rule from data.
#
# **Scenario:** A taxi company in Lahore charges a fixed Rs. 50 plus Rs. 30 per km. The company has trip records for 1 to 10 km and wants a model that learns this rule from the data instead of hard-coding it.
#
# The last cell packs every figure, table and measured number into
# `Fall-23-BSCS-466_LabTask01_outputs.zip`.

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
TASK = "LabTask01"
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
# ## Part (a) — Tensors and the fare rule
#
# Distances 1 to 10 km are created as a `float32` tensor. The fare is computed with TensorFlow ops only: `tf.multiply` by 30 and `tf.add` 50. Shapes and dtype are printed, then both tensors are reshaped to `(10, 1)` so each row is one trip record.

# %% ===== PART (a) =====
distances = tf.constant(np.arange(1, 11), dtype=tf.float32)
fares = tf.add(
    tf.multiply(distances, tf.constant(30.0, dtype=tf.float32)),
    tf.constant(50.0, dtype=tf.float32),
)

print("distances tensor:", distances.numpy())
print("fares tensor    :", fares.numpy())
print("distances shape:", distances.shape, "| dtype:", distances.dtype.name)
print("fares shape    :", fares.shape, "| dtype:", fares.dtype.name)

distances_2d = tf.reshape(distances, (10, 1))
fares_2d = tf.reshape(fares, (10, 1))
print("reshaped distances:", distances_2d.shape)
print("reshaped fares    :", fares_2d.shape)
print("first row of reshaped fares:", fares_2d[0].numpy())

record("a_distance_shape", str(distances.shape))
record("a_fare_shape", str(fares.shape))
record("a_dtype", distances.dtype.name)
record("a_reshaped_distance_shape", str(distances_2d.shape))
record("a_reshaped_fare_shape", str(fares_2d.shape))
record("a_fares", [float(v) for v in fares.numpy()])

savetable("a_fare_tensor", [["km", "fare_rs"]] + [[int(k), float(v)] for k, v in zip(distances.numpy(), fares.numpy())])

# %% [markdown]
# The fare tensor is `[80, 110, 140, ..., 350]` — the rule 30·km + 50 applied element-wise. Both tensors have shape `(10,)` and dtype `float32`; after reshaping they become `(10, 1)`, which is the shape Keras expects for one feature and one target.

# %% [markdown]
# ## Part (b) — One-neuron Keras model
#
# A `Sequential` model with a single `Dense(1)` layer (linear activation, one weight and one bias). It is compiled with SGD and MSE loss and trained on the 10 records. A correct fit recovers weight ≈ 30 and bias ≈ 50.

# %% ===== PART (b) =====
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(1,)),
    tf.keras.layers.Dense(1),
])
model.compile(optimizer=tf.keras.optimizers.SGD(learning_rate=0.01), loss="mse")
model.summary()

history = model.fit(
    distances_2d.numpy(), fares_2d.numpy(),
    epochs=2000, batch_size=10, verbose=0,
)

weight, bias = model.layers[0].get_weights()
w = float(weight.squeeze())
b = float(bias.squeeze())
print(f"learned weight = {w:.4f}  (expected 30)")
print(f"learned bias   = {b:.4f}  (expected 50)")
print(f"final training MSE = {history.history['loss'][-1]:.6f}")

record("b_weight", round(w, 4))
record("b_bias", round(b, 4))
record("b_final_loss", float(history.history["loss"][-1]))
record("b_epochs", 2000)
record("b_optimizer", "SGD(lr=0.01)")
record("b_loss_epoch_1", float(history.history["loss"][0]))

# %% [markdown]
# The single neuron learned weight ≈ 30 and bias ≈ 50 from the data — the model recovered the taxi rule instead of it being hard-coded. The weight multiplies the distance (Rs. per km) and the bias is the fixed base charge.

# %% [markdown]
# ## Part (c) — Prediction, loss curve and one changed setting
#
# Predict the fare for 12.5 km (true fare 30 × 12.5 + 50 = Rs. 425) and plot the training loss. Then the learning rate is changed from 0.01 to 0.001 (all other settings identical) to see how the optimizer step size affects convergence.

# %% ===== PART (c) =====
test_km = np.array([[12.5]], dtype=np.float32)
pred = float(model.predict(test_km, verbose=0).squeeze())
true_fare = 30 * 12.5 + 50
print(f"predicted fare for 12.5 km = Rs. {pred:.2f}")
print(f"true fare                  = Rs. {true_fare:.2f}")
print(f"absolute error             = Rs. {abs(pred - true_fare):.2f}")

record("c_prediction_12_5", round(pred, 2))
record("c_true_fare_12_5", true_fare)
record("c_abs_error_12_5", round(abs(pred - true_fare), 2))

fig, ax = plt.subplots(figsize=(6.5, 4))
ax.plot(history.history["loss"], color="tab:blue")
ax.set_xlabel("epoch")
ax.set_ylabel("MSE loss")
ax.set_title("Training loss — Dense(1), SGD lr=0.01, 2000 epochs")
ax.grid(alpha=0.3)
savefig(fig, "c_loss_curve")

# --- changed setting: lower learning rate ---
model_lr = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(1,)),
    tf.keras.layers.Dense(1),
])
model_lr.compile(optimizer=tf.keras.optimizers.SGD(learning_rate=0.001), loss="mse")
history_lr = model_lr.fit(
    distances_2d.numpy(), fares_2d.numpy(),
    epochs=2000, batch_size=10, verbose=0,
)
w_lr, b_lr = model_lr.layers[0].get_weights()
w_lr, b_lr = float(w_lr.squeeze()), float(b_lr.squeeze())
pred_lr = float(model_lr.predict(test_km, verbose=0).squeeze())
print(f"[lr=0.001] learned weight = {w_lr:.4f}, bias = {b_lr:.4f}")
print(f"[lr=0.001] prediction for 12.5 km = Rs. {pred_lr:.2f}")
print(f"[lr=0.001] final MSE = {history_lr.history['loss'][-1]:.4f}")

record("c_lr001_weight", round(w_lr, 4))
record("c_lr001_bias", round(b_lr, 4))
record("c_lr001_prediction_12_5", round(pred_lr, 2))
record("c_lr001_final_loss", float(history_lr.history["loss"][-1]))

fig, ax = plt.subplots(figsize=(6.5, 4))
ax.plot(history.history["loss"], label="SGD lr=0.01")
ax.plot(history_lr.history["loss"], label="SGD lr=0.001")
ax.set_xlabel("epoch")
ax.set_ylabel("MSE loss")
ax.set_title("Effect of learning rate on the training loss")
ax.legend()
ax.grid(alpha=0.3)
savefig(fig, "c_loss_curve_lr_comparison")

savetable("c_setting_comparison", [
    ["learning_rate", "epochs", "learned_weight", "learned_bias", "prediction_12.5km", "final_mse"],
    [0.01, 2000, round(w, 4), round(b, 4), round(pred, 2), round(float(history.history["loss"][-1]), 6)],
    [0.001, 2000, round(w_lr, 4), round(b_lr, 4), round(pred_lr, 2), round(float(history_lr.history["loss"][-1]), 4)],
])

# %% [markdown]
# **Effect of the changed setting:** lowering the learning rate from 0.01 to 0.001 makes every SGD step 10× smaller. After the same 2000 epochs the loss is still falling and the weight/bias have not reached 30/50 yet — the model underfits at that budget. The higher rate converged to the exact rule; the trade-off is that too large a rate can overshoot, so the learning rate controls how fast (and whether) the network reaches the minimum.

# %% ===== SUMMARY + ZIP =====
with open(OUT / "metrics.json", "w") as f:
    json.dump(METRICS, f, indent=2)

lines = ["# RESULTS — Lab Task 01: TensorFlow and Keras Basics", ""]
for k, v in METRICS.items():
    lines.append(f"- **{k}**: {v}")
(OUT / "RESULTS.md").write_text("\n".join(lines) + "\n")

zip_path = ROOT / "Fall-23-BSCS-466_LabTask01_outputs.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted(OUT.rglob("*")):
        if p.is_file():
            z.write(p, p.relative_to(OUT))

print("RESULTS.md written")
print("ZIP:", zip_path)
print("files:", sorted(p.name for p in OUT.rglob("*") if p.is_file()))
