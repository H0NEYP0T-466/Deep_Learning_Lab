#!/usr/bin/env python3
"""Build Fall-23-BSCS-466_LabTask04.docx from the run outputs."""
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
K.header_footer(doc, "04", "Binary Classification (Sigmoid and Binary Cross-Entropy)")
K.cover(doc, "04", "Binary Classification (Sigmoid and Binary Cross-Entropy)")

K.heading(doc, "Objective")
K.para(doc, "Train a binary classifier and choose a decision threshold that fits a medical use case.", align="justify")
K.para(doc, "**Scenario.** A hospital wants a screening tool that flags possibly malignant tumours from the Breast Cancer Wisconsin data (`sklearn.datasets.load_breast_cancer`). Missing a malignant case is far more dangerous than a false alarm. Malignant is made the positive class: `y = 1 - data.target`.", align="justify")
K.para(doc, "The notebook was executed end-to-end; the outputs quoted below were read from the run's outputs zip.", size=10, italic=True)

# ---------------------------------------------------------------- part a
K.heading(doc, "Part (a) — Class distribution, stratified split and scaling")
K.para(doc, f"The dataset has {M['a_total_samples']} samples and {M['a_features']} features. With `y = 1 - data.target`, class 1 (positive) is malignant and class 0 is benign.", align="justify")
K.para(doc, "**Class distribution**", space_after=2)
K.csv_table(doc, TAB / "a_class_distribution.csv", font_size=9)
K.figure(doc, FIG / "a_class_distribution.png", "Figure 1 — Class distribution (malignant = positive class).", width_in=4.6)
K.para(doc, f"Malignant accounts for {M['a_malignant_pct']:.2f}% ({M['a_malignant_count']} samples) and benign for {M['a_benign_pct']:.2f}% ({M['a_benign_count']} samples), so the split was stratified. The 80/20 split produced {M['a_train_samples']} training and {M['a_test_samples']} test samples, with {M['a_train_malignant']} and {M['a_test_malignant']} malignant cases respectively. `StandardScaler` was fitted on the training set only and then applied to the test set, so the test statistics never leak into training.", align="justify")
K.code_block(doc, '''X_train, X_test, y_train, y_test = train_test_split(
    X_raw, y, test_size=0.2, random_state=42, stratify=y)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)   # fitted on train only
X_test_scaled  = scaler.transform(X_test)''')

# ---------------------------------------------------------------- part b
K.heading(doc, "Part (b) — Build and train the binary classifier")
K.para(doc, f"Architecture: `Dense(32, relu) → Dense(16, relu) → Dense(1, sigmoid)` ({M['b_params']} parameters), compiled with Adam and binary cross-entropy and trained for {M['b_epochs']} epochs (batch {M['b_batch_size']}, validation split 0.2).", align="justify")
K.code_block(doc, '''model = tf.keras.Sequential([
    Input(shape=(30,)),
    Dense(32, activation="relu"),
    Dense(16, activation="relu"),
    Dense(1,  activation="sigmoid"),
])
model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
history = model.fit(X_train_scaled, y_train, epochs=30, batch_size=32,
                    validation_split=0.2)''')
K.figure(doc, FIG / "b_training_curves.png", "Figure 2 — Training and validation loss / accuracy curves.")
K.para(doc, f"Training loss fell to {M['b_final_train_loss']:.4f} (accuracy {M['b_final_train_acc']:.4f}) while validation loss settled at {M['b_final_val_loss']:.4f} (validation accuracy {M['b_final_val_acc']:.4f}). Both curves move together without diverging early, so the model generalises well on this split.", align="justify")

# ---------------------------------------------------------------- part c
K.heading(doc, "Part (c) — Confusion matrix and classification report at thresholds 0.5 and 0.3")
K.para(doc, "The sigmoid output is the probability of malignancy. A sample is predicted malignant when `probability ≥ threshold`. The table and figure compare the test-set confusion matrices at 0.5 and 0.3 (rows = true class, columns = predicted class).", align="justify")
K.para(doc, "**Confusion matrices**", space_after=2)
K.csv_table(doc, TAB / "c_confusion_matrices.csv", font_size=9)
K.figure(doc, FIG / "c_confusion_matrices.png", "Figure 3 — Confusion matrices at threshold 0.5 (left) and 0.3 (right).")
K.para(doc, "**Classification report — threshold 0.5**", space_after=2)
K.csv_table(doc, TAB / "c_classification_report_th5.csv", font_size=9)
K.para(doc, "**Classification report — threshold 0.3**", space_after=2)
K.csv_table(doc, TAB / "c_classification_report_th3.csv", font_size=9)

r05, r03 = M["c_th5_malignant_recall"], M["c_th3_malignant_recall"]
p05, p03 = M["c_th5_malignant_precision"], M["c_th3_malignant_precision"]
K.para(doc, f"**Threshold decision.** At threshold 0.5 the malignant recall is **{r05:.4f}** ({M['c_th5_tp']} of {M['c_th5_tp'] + M['c_th5_fn']} malignant cases caught, {M['c_th5_fn']} missed) with precision {p05:.4f} and {M['c_th5_fp']} false positives. At threshold 0.3 the malignant recall rises to **{r03:.4f}** ({M['c_th3_fn']} missed) while precision slips to {p03:.4f} and false positives rise to {M['c_th3_fp']}. For a hospital screening tool a false negative (missing a malignant tumour) is far more costly than a false positive (an extra follow-up on a benign case), so **threshold 0.3 is the better choice**: it raises recall for the malignant class, which is exactly the objective of screening. The trade-off is one additional false alarm, which is acceptable at this stage.", align="justify")

# ---------------------------------------------------------------- conclusion
K.heading(doc, "Conclusion")
K.para(doc, f"The binary classifier ({M['b_params']} parameters) trained on the scaled, stratified Breast Cancer Wisconsin split reached {M['c_th5_accuracy']:.2%} test accuracy. Comparing thresholds showed the intended recall/precision trade-off: lowering the threshold from 0.5 to 0.3 increased malignant recall from {r05:.4f} to {r03:.4f} (missed malignant cases {M['c_th5_fn']} → {M['c_th3_fn']}) at the cost of one false positive. Threshold 0.3 suits the hospital use case because catching malignant cases matters more than avoiding false alarms.", align="justify")

out_docx.parent.mkdir(parents=True, exist_ok=True)
doc.save(out_docx)
print("wrote", out_docx)
