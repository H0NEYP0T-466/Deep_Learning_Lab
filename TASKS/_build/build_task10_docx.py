#!/usr/bin/env python3
"""Build Fall-23-BSCS-466_LabTask10.docx from the run outputs."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import docx_kit as K

out_dir = Path(sys.argv[1])
out_docx = Path(sys.argv[2])
M = json.loads((out_dir / "metrics.json").read_text())
FIG, TAB = out_dir / "figures", out_dir / "tables"

doc = K.new_document()
K.header_footer(doc, "10", "Data Augmentation for Numeric and Image Data")
K.cover(doc, "10", "Data Augmentation for Numeric and Image Data")

K.heading(doc, "Objective")
K.para(doc, "Fix class imbalance with oversampling and SMOTE, and create new training images with augmentation layers.", align="justify")
K.para(doc, "**Scenario.** A bank's fraud dataset is heavily imbalanced: only about 1 transaction in 10 is fraud. It is simulated with `make_classification(n_samples=1000, weights=[0.9, 0.1], random_state=42)`. The bank's image team also has too few photos of cheques.", align="justify")
K.para(doc, "The notebook was executed end-to-end; the outputs quoted below were read from the run's outputs zip.", size=10, italic=True)

# ---------------------------------------------------------------- part a
K.heading(doc, "Part (a) — Imbalanced fraud data and a baseline classifier")
K.para(doc, f"`make_classification(n_samples=1000, weights=[0.9, 0.1], random_state=42)` produced {M['a_class0_count']} normal transactions (class 0) and {M['a_class1_count']} fraud transactions (class 1, {M['a_class1_pct']}%). The stratified 80/20 split put {M['a_train_class0']} normal and {M['a_train_class1']} fraud samples in training, with {M['a_test_class1']} fraud samples in the untouched test set.", align="justify")
K.para(doc, "**Class counts**", space_after=2)
K.csv_table(doc, TAB / "a_class_counts.csv", font_size=9)
K.para(doc, "**Baseline LogisticRegression (no resampling)**", space_after=2)
K.table(doc, [
    ["Metric (fraud class = 1)", "Value"],
    ["Recall", f"{M['a_baseline_recall']:.4f}"],
    ["Precision", f"{M['a_baseline_precision']:.4f}"],
    ["Accuracy", f"{M['a_baseline_accuracy']:.4f}"],
    ["False negatives", f"{M['a_baseline_fn']}"],
], font_size=9.5, col_widths=[7.0, 5.0])
K.para(doc, f"The baseline catches only **{M['a_baseline_recall']:.2%}** of the fraud cases (recall {M['a_baseline_recall']:.4f}) — it misses {M['a_baseline_fn']} of the fraud transactions in the test set because the loss is dominated by the 90% normal class.", align="justify")

# ---------------------------------------------------------------- part b
K.heading(doc, "Part (b) — Random oversampling and SMOTE on the training set only")
K.para(doc, "Both resampling methods were applied only to the training set; the test set stayed untouched so evaluation reflects the real class imbalance. `RandomOverSampler` duplicates minority samples and `SMOTE` creates synthetic minority samples by interpolating between nearest neighbours. A fresh `LogisticRegression` was trained on each resampled training set.", align="justify")
K.code_block(doc, '''ros = RandomOverSampler(random_state=42)
X_ros, y_ros = ros.fit_resample(X_train, y_train)
smote = SMOTE(random_state=42)
X_smote, y_smote = smote.fit_resample(X_train, y_train)''')
K.para(doc, "**Fraud recall comparison**", space_after=2)
K.csv_table(doc, TAB / "b_recall_comparison.csv", font_size=8.5)
K.figure(doc, FIG / "b_recall_comparison.png", "Figure 1 — Fraud recall and precision on the test set for the three versions.")
K.para(doc, f"Random oversampling raised fraud recall from {M['a_baseline_recall']:.4f} to **{M['b_ros_recall']:.4f}** and SMOTE to **{M['b_smote_recall']:.4f}**; both balanced the training set to {M['b_ros_train_class1']} fraud and {M['b_ros_train_class1']} normal samples. The gain in recall comes at the cost of precision ({M['a_baseline_precision']:.4f} → {M['b_ros_precision']:.4f} for oversampling, {M['b_smote_precision']:.4f} for SMOTE): the models now flag more transactions as fraud, catching more true frauds but also raising more false alarms. For fraud detection, the higher recall is the desired trade-off.", align="justify")

# ---------------------------------------------------------------- part c
K.heading(doc, "Part (c) — Eight augmented versions of one image")
K.para(doc, "One Fashion-MNIST image was passed eight times through a Keras augmentation pipeline of `RandomFlip`, `RandomRotation` and `RandomZoom` layers. The original and the eight augmented versions are shown in a 3 × 3 grid.", align="justify")
K.code_block(doc, '''augment = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.1),
    tf.keras.layers.RandomZoom(0.1),
])
for i in range(8):
    out = augment(img4, training=True)''')
K.figure(doc, FIG / "c_augmented_grid.png", "Figure 2 — Original image (top-left) and eight augmented versions.", width_in=4.8)
K.para(doc, f"{M['c_num_augmented']} augmented versions were created with the layer stack `{M['c_aug_layers']}`. Each copy is a plausible variation of the original (flipped, rotated or zoomed) with the same label, which enlarges the effective training set and makes the model less sensitive to small shifts, flips and scale changes.", align="justify")

# ---------------------------------------------------------------- conclusion
K.heading(doc, "Conclusion")
K.para(doc, f"On the 90/10 imbalanced fraud data the baseline classifier reached only {M['a_baseline_recall']:.4f} fraud recall. Resampling the training set only lifted recall to {M['b_ros_recall']:.4f} with random oversampling and {M['b_smote_recall']:.4f} with SMOTE, at the cost of lower precision. For images, the Keras augmentation layers produced eight realistic variants of one Fashion-MNIST image, ready to augment the training set.", align="justify")

out_docx.parent.mkdir(parents=True, exist_ok=True)
doc.save(out_docx)
print("wrote", out_docx)
