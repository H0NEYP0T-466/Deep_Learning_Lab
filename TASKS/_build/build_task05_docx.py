#!/usr/bin/env python3
"""Build Fall-23-BSCS-466_LabTask05.docx from the run outputs."""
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
K.header_footer(doc, "05", "Multi-Class Classification (Softmax and Categorical Cross-Entropy)")
K.cover(doc, "05", "Multi-Class Classification (Softmax and Categorical Cross-Entropy)")

K.heading(doc, "Objective")
K.para(doc, "Train a softmax classifier for three classes and read its probability outputs.", align="justify")
K.para(doc, "**Scenario.** A wine distributor receives bottles from three vineyards and wants to identify the vineyard from 13 chemical measurements (`sklearn.datasets.load_wine`: 178 samples, 3 classes).", align="justify")
K.para(doc, "The notebook was executed end-to-end; the outputs quoted below were read from the run's outputs zip.", size=10, italic=True)

# ---------------------------------------------------------------- part a
K.heading(doc, "Part (a) — Split, scale and one-hot encode")
K.para(doc, f"`load_wine()` provides {M['a_samples']} samples with {M['a_features']} chemical features across {M['a_classes']} vineyards; the class counts are {M['a_class_counts']}. The data was split 80/20 with stratification ({M['a_train_samples']} train, {M['a_test_samples']} test) and standardised with a `StandardScaler` fitted on the training set only. Labels were one-hot encoded with `to_categorical(y, num_classes=3)`.", align="justify")
K.code_block(doc, '''X_train, X_test, y_train, y_test = train_test_split(
    X_raw, y, test_size=0.2, random_state=42, stratify=y)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)
y_train_cat = to_categorical(y_train, num_classes=3)''')
K.para(doc, "**First three one-hot encoded training labels**", space_after=2)
K.csv_table(doc, TAB / "a_encoded_labels.csv", font_size=9)
K.para(doc, "Each label becomes a 3-element vector with a 1 at the true class index and 0 elsewhere — the format categorical cross-entropy compares against the softmax output.", align="justify")

# ---------------------------------------------------------------- part b
K.heading(doc, "Part (b) — Build the softmax classifier and count parameters by hand")
K.para(doc, "Architecture: `13 → Dense(16, relu) → Dense(3, softmax)`, compiled with Adam and categorical cross-entropy.", align="justify")
K.bullets(doc, [
    "Dense(16): 13 × 16 + 16 = 208 + 16 = **224**",
    "Dense(3): 16 × 3 + 3 = 48 + 3 = **51**",
    "**Total = 275**",
])
K.code_block(doc, '''model = tf.keras.Sequential([
    Input(shape=(13,)),
    Dense(16, activation="relu"),
    Dense(3,  activation="softmax"),
])
model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
model.summary()''')
K.para(doc, "**Hand calculation vs model.summary()**", space_after=2)
K.csv_table(doc, TAB / "b_param_calculation.csv", font_size=9)
K.para(doc, f"The hand calculation agrees with `model.summary()` on every layer and on the total of **{M['b_model_total_params']}** trainable parameters (match = {M['b_params_match']}).", align="justify")

# ---------------------------------------------------------------- part c
K.heading(doc, "Part (c) — Train, evaluate and read softmax probabilities")
K.para(doc, f"The model was trained for {M['c_epochs']} epochs with batch size {M['c_batch_size']} and a 0.2 validation split. On the {M['a_test_samples']} test samples it reached **{M['c_test_accuracy']:.4f}** test accuracy (test loss {M['c_test_loss']:.4f}); the final training and validation accuracies were {M['c_final_train_acc']:.4f} and {M['c_final_val_acc']:.4f}.", align="justify")
K.figure(doc, FIG / "c_training_curves.png", "Figure 1 — Training and validation accuracy / categorical cross-entropy loss.")
K.para(doc, "**Confusion matrix (test set)**", space_after=2)
K.csv_table(doc, TAB / "c_confusion_matrix.csv", font_size=9)
K.figure(doc, FIG / "c_confusion_matrix.png", "Figure 2 — Confusion matrix for the three wine classes.", width_in=4.4)
K.para(doc, "**Softmax probabilities of the first three test samples**", space_after=2)
K.csv_table(doc, TAB / "c_probabilities.csv", font_size=8.5)
s0, s1, s2 = M["c_sample0_probs"], M["c_sample1_probs"], M["c_sample2_probs"]
K.para(doc, f"Sample 0: probabilities {s0} → predicted class {M['c_sample0_pred']} (true {M['c_sample0_true']}). "
            f"Sample 1: probabilities {s1} → predicted class {M['c_sample1_pred']} (true {M['c_sample1_true']}) — this is the single test error, where the softmax splits its belief between classes 1 and 2. "
            f"Sample 2: probabilities {s2} → predicted class {M['c_sample2_pred']} (true {M['c_sample2_true']}). The predicted class is `argmax` of the probability vector.", align="justify")
K.para(doc, "**When would you use `sparse_categorical_crossentropy` instead?** When the labels stay as integer class indices (0, 1, 2) instead of one-hot vectors. It computes the same loss by reading the log-probability at the true index, without calling `to_categorical`; that saves memory and avoids a large one-hot matrix when there are many classes. The output layer still uses `softmax`.", align="justify")

# ---------------------------------------------------------------- conclusion
K.heading(doc, "Conclusion")
K.para(doc, f"The 275-parameter softmax classifier separated the three wine classes with {M['c_test_accuracy']:.2%} test accuracy (one error out of {M['a_test_samples']} test samples). The softmax outputs were readable class probabilities, the hand parameter count matched `model.summary()`, and `sparse_categorical_crossentropy` was identified as the alternative for integer-labelled data.", align="justify")

out_docx.parent.mkdir(parents=True, exist_ok=True)
doc.save(out_docx)
print("wrote", out_docx)
