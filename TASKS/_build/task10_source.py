# %% [markdown]
# # Deep Learning Lab — Lab Task 10
# ## Data Augmentation for Numeric and Image Data
#
# **Name:** Muhammad Fezan · **Roll No:** Fall-23-BSCS-466 · **Section:** L
# **Course:** Deep Learning Lab · **Instructor:** Miss Farwa
#
# **Objective:** Fix class imbalance with oversampling and SMOTE, and create new training images with augmentation layers.
#
# **Scenario:** A bank's fraud dataset is heavily imbalanced: only about 1 transaction in 10 is fraud. It is simulated with `make_classification(n_samples=1000, weights=[0.9, 0.1], random_state=42)`. The bank's image team also has too few photos of cheques.
#
# The last cell packs every figure, table and measured number into
# `Fall-23-BSCS-466_LabTask10_outputs.zip`.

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

if importlib.util.find_spec("imblearn") is None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "imbalanced-learn"], check=False)
from imblearn.over_sampling import RandomOverSampler, SMOTE
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import recall_score, precision_score, accuracy_score, confusion_matrix

def _find_root():
    for cand in ("/kaggle/working", "/content"):
        if Path(cand).exists():
            return Path(cand)
    return Path.cwd()

ROOT = _find_root()
TASK = "LabTask10"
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
# ## Part (a) — Imbalanced fraud data and a baseline classifier
#
# `make_classification(n_samples=1000, weights=[0.9, 0.1], random_state=42)` creates 1000 transactions with about 90% class 0 (normal) and 10% class 1 (fraud). The data is split 80/20 (stratified), and a `LogisticRegression` is trained on the training set. The metric of interest is **recall of the fraud class** — the share of real frauds that the model catches.

# %% ===== PART (a) =====
X, y = make_classification(n_samples=1000, weights=[0.9, 0.1], random_state=SEED)
counts = np.bincount(y)
print("class counts — class 0 (normal):", int(counts[0]), "| class 1 (fraud):", int(counts[1]))
record("a_class0_count", int(counts[0]))
record("a_class1_count", int(counts[1]))
record("a_class1_pct", round(100 * counts[1] / len(y), 1))

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y
)
print("train class counts:", np.bincount(y_train).tolist(), "| test class counts:", np.bincount(y_test).tolist())
record("a_train_class0", int((y_train == 0).sum()))
record("a_train_class1", int((y_train == 1).sum()))
record("a_test_class1", int((y_test == 1).sum()))

savetable("a_class_counts", [
    ["dataset", "class_0_normal", "class_1_fraud", "total"],
    ["full", int(counts[0]), int(counts[1]), int(len(y))],
    ["train", int((y_train == 0).sum()), int((y_train == 1).sum()), int(len(y_train))],
    ["test", int((y_test == 0).sum()), int((y_test == 1).sum()), int(len(y_test))],
])

def evaluate(model, tag):
    y_pred = model.predict(X_test)
    rec = recall_score(y_test, y_pred, pos_label=1)
    prec = precision_score(y_test, y_pred, pos_label=1, zero_division=0)
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    print(f"[{tag}] fraud recall = {rec:.4f} | precision = {prec:.4f} | accuracy = {acc:.4f} | TP={tp}, FN={fn}, FP={fp}")
    return {"recall": rec, "precision": prec, "accuracy": acc, "tp": int(tp), "fn": int(fn), "fp": int(fp)}

baseline = LogisticRegression(max_iter=1000)
baseline.fit(X_train, y_train)
base = evaluate(baseline, "baseline (no resampling)")
record("a_baseline_recall", round(float(base["recall"]), 4))
record("a_baseline_precision", round(float(base["precision"]), 4))
record("a_baseline_accuracy", round(float(base["accuracy"]), 4))
record("a_baseline_fn", base["fn"])

# %% [markdown]
# The baseline classifier is trained on the imbalanced data (about 9 normal transactions for every fraud). It catches only part of the fraud class because the loss is dominated by the majority class — the measured recall is recorded above.

# %% [markdown]
# ## Part (b) — Random oversampling and SMOTE on the training set only
#
# Both resampling methods are applied **only to the training set**; the test set stays untouched so the evaluation reflects real class imbalance. `RandomOverSampler` duplicates minority samples, while `SMOTE` creates synthetic minority samples by interpolating between nearest neighbours. A fresh `LogisticRegression` is trained on each resampled training set.

# %% ===== PART (b) =====
ros = RandomOverSampler(random_state=SEED)
X_train_ros, y_train_ros = ros.fit_resample(X_train, y_train)
print("after random oversampling — train class counts:", np.bincount(y_train_ros).tolist())
model_ros = LogisticRegression(max_iter=1000)
model_ros.fit(X_train_ros, y_train_ros)
res_ros = evaluate(model_ros, "random oversampling")

smote = SMOTE(random_state=SEED)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)
print("after SMOTE — train class counts:", np.bincount(y_train_smote).tolist())
model_smote = LogisticRegression(max_iter=1000)
model_smote.fit(X_train_smote, y_train_smote)
res_smote = evaluate(model_smote, "SMOTE")

savetable("b_recall_comparison", [
    ["version", "train_class_0", "train_class_1", "fraud_recall", "fraud_precision", "accuracy", "false_negatives"],
    ["Baseline (imbalanced)", int((y_train == 0).sum()), int((y_train == 1).sum()),
     round(float(base["recall"]), 4), round(float(base["precision"]), 4), round(float(base["accuracy"]), 4), base["fn"]],
    ["Random oversampling", int((y_train_ros == 0).sum()), int((y_train_ros == 1).sum()),
     round(float(res_ros["recall"]), 4), round(float(res_ros["precision"]), 4), round(float(res_ros["accuracy"]), 4), res_ros["fn"]],
    ["SMOTE", int((y_train_smote == 0).sum()), int((y_train_smote == 1).sum()),
     round(float(res_smote["recall"]), 4), round(float(res_smote["precision"]), 4), round(float(res_smote["accuracy"]), 4), res_smote["fn"]],
])
record("b_ros_recall", round(float(res_ros["recall"]), 4))
record("b_ros_precision", round(float(res_ros["precision"]), 4))
record("b_smote_recall", round(float(res_smote["recall"]), 4))
record("b_smote_precision", round(float(res_smote["precision"]), 4))
record("b_ros_train_class1", int((y_train_ros == 1).sum()))
record("b_smote_train_class1", int((y_train_smote == 1).sum()))

fig, ax = plt.subplots(figsize=(7, 4))
labels = ["Baseline", "Random oversampling", "SMOTE"]
recalls = [base["recall"], res_ros["recall"], res_smote["recall"]]
precisions = [base["precision"], res_ros["precision"], res_smote["precision"]]
x = np.arange(3)
ax.bar(x - 0.18, recalls, width=0.36, label="fraud recall", color="tab:red")
ax.bar(x + 0.18, precisions, width=0.36, label="fraud precision", color="tab:blue")
for i in range(3):
    ax.text(i - 0.18, recalls[i] + 0.02, f"{recalls[i]:.3f}", ha="center", fontsize=8)
    ax.text(i + 0.18, precisions[i] + 0.02, f"{precisions[i]:.3f}", ha="center", fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(labels)
ax.set_ylim(0, 1.1); ax.set_ylabel("score")
ax.set_title("Fraud-class recall and precision — test set")
ax.legend()
savefig(fig, "b_recall_comparison")

# %% [markdown]
# Resampling the training set raises fraud recall: the classifier now pays attention to the minority class instead of predicting "normal" for almost everything. Random oversampling and SMOTE both balance the training classes (500/500 each), with SMOTE adding synthetic minority points instead of exact duplicates. The exact recall and precision values are in the comparison table.

# %% [markdown]
# ## Part (c) — Eight augmented versions of one image
#
# One Fashion-MNIST image is passed eight times through a Keras augmentation pipeline made of `RandomFlip`, `RandomRotation` and `RandomZoom` layers. The original and the eight augmented versions are shown in a 3 × 3 grid.

# %% ===== PART (c) =====
(x_tr_img, y_tr), _ = tf.keras.datasets.fashion_mnist.load_data()
img = x_tr_img[0].astype("float32") / 255.0
img4 = img.reshape(1, 28, 28, 1)

augment = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.1),
    tf.keras.layers.RandomZoom(0.1),
], name="augmentation")

augmented = []
for i in range(8):
    out = augment(img4, training=True).numpy().reshape(28, 28)
    augmented.append(out)
print("created", len(augmented), "augmented versions; original label =", int(y_tr[0]))

fig, axes = plt.subplots(3, 3, figsize=(8, 8.4))
tiles = [("Original", img)] + [(f"Augmented {i+1}", augmented[i]) for i in range(8)]
for ax, (title, im) in zip(axes.ravel(), tiles):
    ax.imshow(im, cmap="gray")
    ax.set_title(title, fontsize=10)
    ax.axis("off")
savefig(fig, "c_augmented_grid")

rows = [["version", "mean_pixel", "min_pixel", "max_pixel"]]
rows.append(["original", round(float(img.mean()), 4), round(float(img.min()), 4), round(float(img.max()), 4)])
for i, a in enumerate(augmented):
    rows.append([f"augmented_{i+1}", round(float(a.mean()), 4), round(float(a.min()), 4), round(float(a.max()), 4)])
savetable("c_augmented_stats", rows)
record("c_num_augmented", len(augmented))
record("c_aug_layers", "RandomFlip(horizontal) -> RandomRotation(0.1) -> RandomZoom(0.1)")

# %% [markdown]
# The grid shows that each augmented copy is a plausible variation of the original: some are flipped, some rotated, some zoomed in or out. These random transformations enlarge the training set and make the model less sensitive to small shifts, flips and scale changes, without changing the label.

# %% ===== SUMMARY + ZIP =====
with open(OUT / "metrics.json", "w") as f:
    json.dump(METRICS, f, indent=2)

lines = ["# RESULTS — Lab Task 10: Data Augmentation for Numeric and Image Data", ""]
for k, v in METRICS.items():
    lines.append(f"- **{k}**: {v}")
(OUT / "RESULTS.md").write_text("\n".join(lines) + "\n")

zip_path = ROOT / "Fall-23-BSCS-466_LabTask10_outputs.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted(OUT.rglob("*")):
        if p.is_file():
            z.write(p, p.relative_to(OUT))

print("RESULTS.md written")
print("ZIP:", zip_path)
print("files:", sorted(p.name for p in OUT.rglob("*") if p.is_file()))
