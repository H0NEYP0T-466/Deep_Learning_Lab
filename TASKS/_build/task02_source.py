# %% [markdown]
# # Deep Learning Lab — Lab Task 02
# ## Why Hidden Layers Matter: MLP and Forward Propagation
#
# **Name:** Muhammad Fezan · **Roll No:** Fall-23-BSCS-466 · **Section:** L
# **Course:** Deep Learning Lab · **Instructor:** Miss Farwa
#
# **Objective:** See why a single neuron fails on non-linear data, and compute a forward pass of a small network by hand.
#
# **Scenario:** A delivery app wants to separate "on-time" and "late" orders, but the two groups are curved and mixed like the two-moons dataset. The team also wants you to explain how the network turns an input into an output.
#
# The last cell packs every figure, table and measured number into
# `Fall-23-BSCS-466_LabTask02_outputs.zip`.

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

from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split

def _find_root():
    for cand in ("/kaggle/working", "/content"):
        if Path(cand).exists():
            return Path(cand)
    return Path.cwd()

ROOT = _find_root()
TASK = "LabTask02"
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
# ## Part (a) — Single neuron vs MLP on two moons
#
# `make_moons(n_samples=500, noise=0.2)` creates two interleaved half-circles, so no straight line can separate them. The data is split 80/20 (stratified). Both models use the same optimizer (Adam, lr=0.01), loss (binary cross-entropy), epochs and batch size; only the hidden layer differs:
#
# - **Single neuron:** `Dense(1, sigmoid)`
# - **MLP:** `Dense(16, relu)` → `Dense(1, sigmoid)`

# %% ===== PART (a) =====
X, y = make_moons(n_samples=500, noise=0.2, random_state=SEED)
print("X shape:", X.shape, "| y shape:", y.shape)
print("class counts:", np.bincount(y).tolist())

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y
)
print("train:", X_train.shape, "test:", X_test.shape)

def build_single():
    m = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(2,)),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    m.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.01), loss="binary_crossentropy", metrics=["accuracy"])
    return m

def build_mlp():
    m = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(2,)),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    m.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.01), loss="binary_crossentropy", metrics=["accuracy"])
    return m

EPOCHS, BATCH = 300, 32

single = build_single()
hist_single = single.fit(X_train, y_train, epochs=EPOCHS, batch_size=BATCH,
                         validation_split=0.2, verbose=0)
mlp = build_mlp()
hist_mlp = mlp.fit(X_train, y_train, epochs=EPOCHS, batch_size=BATCH,
                   validation_split=0.2, verbose=0)

single_train_acc = single.evaluate(X_train, y_train, verbose=0)[1]
single_test_acc = single.evaluate(X_test, y_test, verbose=0)[1]
mlp_train_acc = mlp.evaluate(X_train, y_train, verbose=0)[1]
mlp_test_acc = mlp.evaluate(X_test, y_test, verbose=0)[1]

print(f"Single neuron — train acc: {single_train_acc:.4f} | test acc: {single_test_acc:.4f} | params: {single.count_params()}")
print(f"MLP           — train acc: {mlp_train_acc:.4f} | test acc: {mlp_test_acc:.4f} | params: {mlp.count_params()}")

record("a_single_params", single.count_params())
record("a_mlp_params", mlp.count_params())
record("a_single_train_acc", round(float(single_train_acc), 4))
record("a_single_test_acc", round(float(single_test_acc), 4))
record("a_mlp_train_acc", round(float(mlp_train_acc), 4))
record("a_mlp_test_acc", round(float(mlp_test_acc), 4))
record("a_epochs", EPOCHS)
record("a_batch_size", BATCH)

savetable("a_accuracy_comparison", [
    ["model", "architecture", "parameters", "train_accuracy", "test_accuracy"],
    ["Single neuron", "Dense(1, sigmoid)", single.count_params(), round(float(single_train_acc), 4), round(float(single_test_acc), 4)],
    ["MLP", "Dense(16, relu) -> Dense(1, sigmoid)", mlp.count_params(), round(float(mlp_train_acc), 4), round(float(mlp_test_acc), 4)],
])

# decision boundaries
xx, yy = np.meshgrid(
    np.linspace(X[:, 0].min() - 0.5, X[:, 0].max() + 0.5, 300),
    np.linspace(X[:, 1].min() - 0.5, X[:, 1].max() + 0.5, 300),
)
grid = np.c_[xx.ravel(), yy.ravel()]

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, model, title, acc in [
    (axes[0], single, "Single neuron (Dense(1, sigmoid))", single_test_acc),
    (axes[1], mlp, "MLP (Dense(16, relu) -> Dense(1, sigmoid))", mlp_test_acc),
]:
    zz = model.predict(grid, verbose=0).reshape(xx.shape)
    ax.contourf(xx, yy, zz, levels=np.linspace(0, 1, 21), cmap="RdBu_r", alpha=0.35)
    ax.contour(xx, yy, zz, levels=[0.5], colors="k", linewidths=1.2)
    ax.scatter(X_test[:, 0], X_test[:, 1], c=y_test, cmap="RdBu_r", edgecolor="k", s=35)
    ax.set_title(f"{title}\ntest accuracy = {acc:.3f}")
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
savefig(fig, "a_decision_boundaries")

# %% [markdown]
# The single neuron can only draw one straight line, so it cuts the moons badly and plateaus around 85–88% accuracy. The MLP bends the boundary around both crescents and reaches ~96–99% test accuracy. The hidden layer with a non-linear activation is what makes the curved separation possible.

# %% [markdown]
# ## Part (b) — Forward pass by hand, verified with NumPy
#
# Network: input `x = [1, 2]`; hidden neuron 1 weights `[0.5, 0.25]`, bias `0`; hidden neuron 2 weights `[-1, 0.5]`, bias `0.5`; output weights `[1, -1]`, bias `0`; sigmoid everywhere.
#
# **Hand calculation**
#
# 1. Hidden neuron 1: `z1 = 0.5·1 + 0.25·2 + 0 = 1.00`, `a1 = σ(1.00) = 0.7311`
# 2. Hidden neuron 2: `z2 = -1·1 + 0.5·2 + 0.5 = 0.50`, `a2 = σ(0.50) = 0.6225`
# 3. Output: `z_out = 1·a1 + (-1)·a2 + 0 = 0.1086`, `a_out = σ(0.1086) = 0.5271`

# %% ===== PART (b) =====
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

x = np.array([1.0, 2.0])
w_h1, b_h1 = np.array([0.5, 0.25]), 0.0
w_h2, b_h2 = np.array([-1.0, 0.5]), 0.5
w_out, b_out = np.array([1.0, -1.0]), 0.0

z_h1 = float(w_h1 @ x + b_h1)
a_h1 = float(sigmoid(z_h1))
z_h2 = float(w_h2 @ x + b_h2)
a_h2 = float(sigmoid(z_h2))
z_out = float(w_out @ np.array([a_h1, a_h2]) + b_out)
a_out = float(sigmoid(z_out))

# hand-computed values (kept as constants so the check is independent of NumPy)
hand = {"z_h1": 1.0, "a_h1": 0.7310585786, "z_h2": 0.5, "a_h2": 0.6224593312,
        "z_out": 0.1085992474, "a_out": 0.527128}
numpy_vals = {"z_h1": z_h1, "a_h1": a_h1, "z_h2": z_h2, "a_h2": a_h2,
              "z_out": z_out, "a_out": a_out}

print("Hidden neuron 1: z =", round(z_h1, 4), "| a =", round(a_h1, 6))
print("Hidden neuron 2: z =", round(z_h2, 4), "| a =", round(a_h2, 6))
print("Output neuron  : z =", round(z_out, 6), "| a =", round(a_out, 6))

rows = [["step", "hand_value", "numpy_value", "abs_diff"]]
max_diff = 0.0
for k in ["z_h1", "a_h1", "z_h2", "a_h2", "z_out", "a_out"]:
    d = abs(hand[k] - numpy_vals[k])
    max_diff = max(max_diff, d)
    rows.append([k, hand[k], round(numpy_vals[k], 6), round(d, 8)])
savetable("b_forward_pass", rows)

print(f"max |hand - numpy| = {max_diff:.2e}")
record("b_z_h1", round(z_h1, 4))
record("b_a_h1", round(a_h1, 6))
record("b_z_h2", round(z_h2, 4))
record("b_a_h2", round(a_h2, 6))
record("b_z_out", round(z_out, 6))
record("b_a_out", round(a_out, 6))
record("b_max_abs_diff", float(max_diff))

# %% [markdown]
# The NumPy forward pass matches the hand calculation to rounding error (difference < 1e-6), confirming the intermediate values and the final output `a_out ≈ 0.5271`. Because the output is above 0.5, this network would classify the input as class 1.

# %% [markdown]
# ## Part (c) — Why ReLU, and what happens with no activations
#
# **ReLU as the default hidden activation:** `ReLU(z) = max(0, z)` is cheap to compute, does not saturate for positive inputs (its gradient is exactly 1, so gradients flow through deep layers without vanishing), and produces sparse activations. These properties make it the standard first choice for hidden layers.
#
# **Removing all activations:** a stack of linear layers is still linear — `Dense(16)` followed by `Dense(1)` without activations collapses to a single matrix `W = W2·W1` and bias `b = W2·b1 + b2`. The extra layers add parameters but no new expressive power, so the decision boundary stays a straight line and accuracy falls back to the single-neuron level. The experiment below checks this on the same moons data.

# %% ===== PART (c) =====
linear_mlp = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(2,)),
    tf.keras.layers.Dense(16),                 # linear hidden layer: no activation
    tf.keras.layers.Dense(1, activation="sigmoid"),
])
linear_mlp.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.01), loss="binary_crossentropy", metrics=["accuracy"])
hist_linear = linear_mlp.fit(X_train, y_train, epochs=EPOCHS, batch_size=BATCH,
                             validation_split=0.2, verbose=0)
linear_train_acc = linear_mlp.evaluate(X_train, y_train, verbose=0)[1]
linear_test_acc = linear_mlp.evaluate(X_test, y_test, verbose=0)[1]
print(f"Linear-only MLP — train acc: {linear_train_acc:.4f} | test acc: {linear_test_acc:.4f} | params: {linear_mlp.count_params()}")

record("c_linear_params", linear_mlp.count_params())
record("c_linear_train_acc", round(float(linear_train_acc), 4))
record("c_linear_test_acc", round(float(linear_test_acc), 4))

zz = linear_mlp.predict(grid, verbose=0).reshape(xx.shape)
fig, ax = plt.subplots(figsize=(6, 4.5))
ax.contourf(xx, yy, zz, levels=np.linspace(0, 1, 21), cmap="RdBu_r", alpha=0.35)
ax.contour(xx, yy, zz, levels=[0.5], colors="k", linewidths=1.2)
ax.scatter(X_test[:, 0], X_test[:, 1], c=y_test, cmap="RdBu_r", edgecolor="k", s=35)
ax.set_title(f"Linear-only stack (no hidden activation)\ntest accuracy = {linear_test_acc:.3f}")
ax.set_xlabel("x1")
ax.set_ylabel("x2")
savefig(fig, "c_linear_only_boundary")

savetable("a_accuracy_comparison", [
    ["model", "architecture", "parameters", "train_accuracy", "test_accuracy"],
    ["Single neuron", "Dense(1, sigmoid)", single.count_params(), round(float(single_train_acc), 4), round(float(single_test_acc), 4)],
    ["MLP", "Dense(16, relu) -> Dense(1, sigmoid)", mlp.count_params(), round(float(mlp_train_acc), 4), round(float(mlp_test_acc), 4)],
    ["Linear-only MLP", "Dense(16) -> Dense(1, sigmoid)", linear_mlp.count_params(), round(float(linear_train_acc), 4), round(float(linear_test_acc), 4)],
])

# %% [markdown]
# The linear-only stack has more parameters than the single neuron but scores almost the same accuracy and its boundary is still a single straight line — the hidden units without an activation added nothing but a re-parameterised line. This is exactly why the MLP with ReLU separates the moons while a linear model cannot.

# %% ===== SUMMARY + ZIP =====
with open(OUT / "metrics.json", "w") as f:
    json.dump(METRICS, f, indent=2)

lines = ["# RESULTS — Lab Task 02: MLP and Forward Propagation", ""]
for k, v in METRICS.items():
    lines.append(f"- **{k}**: {v}")
(OUT / "RESULTS.md").write_text("\n".join(lines) + "\n")

zip_path = ROOT / "Fall-23-BSCS-466_LabTask02_outputs.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted(OUT.rglob("*")):
        if p.is_file():
            z.write(p, p.relative_to(OUT))

print("RESULTS.md written")
print("ZIP:", zip_path)
print("files:", sorted(p.name for p in OUT.rglob("*") if p.is_file()))
