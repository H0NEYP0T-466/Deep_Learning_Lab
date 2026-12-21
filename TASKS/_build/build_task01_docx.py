#!/usr/bin/env python3
"""Build Fall-23-BSCS-466_LabTask01.docx from the run outputs."""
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
K.header_footer(doc, "01", "TensorFlow and Keras Basics")
K.cover(doc, "01", "TensorFlow and Keras Basics")

# ---------------------------------------------------------------- objective
K.heading(doc, "Objective")
K.para(doc, "Work with tensors and train a one-neuron Keras model that learns a real-life rule from data.", align="justify")
K.para(doc, "**Scenario.** A taxi company in Lahore charges a fixed Rs. 50 plus Rs. 30 per km. The company has trip records for 1 to 10 km and wants a model that learns this rule from the data instead of hard-coding it.", align="justify")
K.para(doc, "The notebook was executed end-to-end; the outputs quoted below were read from the run's outputs zip.", size=10, italic=True)

# ---------------------------------------------------------------- part a
K.heading(doc, "Part (a) — Float32 tensors, fares and reshaping")
K.para(doc, "Distances 1 to 10 km are created as a `float32` tensor. The fares are computed with TensorFlow operations only (`tf.multiply` and `tf.add`), the shape and dtype are printed, and both tensors are reshaped to `(10, 1)`.", align="justify")
K.code_block(doc, '''distances = tf.constant(np.arange(1, 11), dtype=tf.float32)
fares = tf.add(tf.multiply(distances, tf.constant(30.0, tf.float32)),
               tf.constant(50.0, tf.float32))
print(distances.shape, distances.dtype, fares.shape, fares.dtype)
distances_2d = tf.reshape(distances, (10, 1))
fares_2d = tf.reshape(fares, (10, 1))''')

K.para(doc, "**Tensor outputs.**", space_after=2)
K.csv_table(doc, TAB / "a_fare_tensor.csv", font_size=9)

rows = [
    ["Property", "distances", "fares"],
    ["Shape before reshape", M["a_distance_shape"], M["a_fare_shape"]],
    ["Dtype", M["a_dtype"], M["a_dtype"]],
    ["Shape after reshape", M["a_reshaped_distance_shape"], M["a_reshaped_fare_shape"]],
]
K.table(doc, rows, font_size=9.5, col_widths=[5.0, 4.5, 4.5])
K.para(doc, f"The fare tensor is {M['a_fares']} — the rule 30·km + 50 applied element-wise. Both tensors are `float32` with shape `(10,)`; reshaping to `(10, 1)` gives one column per trip (10 rows, 1 feature), which is what Keras expects.", align="justify")

# ---------------------------------------------------------------- part b
K.heading(doc, "Part (b) — One-neuron Keras model")
K.para(doc, "A `Sequential` model with one `Dense(1)` neuron (one weight, one bias) is compiled with the SGD optimizer (learning rate 0.01) and MSE loss and trained on the 10 records.", align="justify")
K.code_block(doc, '''model = tf.keras.Sequential([Input(shape=(1,)), Dense(1)])
model.compile(optimizer=SGD(learning_rate=0.01), loss="mse")
history = model.fit(distances_2d, fares_2d, epochs=2000, batch_size=10)''')

rows = [
    ["Quantity", "Learned value", "Expected", "Difference"],
    ["Weight (Rs. per km)", f"{M['b_weight']:.4f}", "30", f"{abs(M['b_weight'] - 30):.4f}"],
    ["Bias (fixed charge, Rs.)", f"{M['b_bias']:.4f}", "50", f"{abs(M['b_bias'] - 50):.4f}"],
    ["Final training MSE", f"{M['b_final_loss']:.6f}", "0", "-"],
]
K.table(doc, rows, font_size=9.5, col_widths=[5.0, 3.4, 2.6, 3.0])
K.para(doc, f"The single neuron learned weight = **{M['b_weight']:.4f}** and bias = **{M['b_bias']:.4f}** after {M['b_epochs']} epochs ({M['b_optimizer']}), recovering the taxi rule of Rs. 30 per km plus Rs. 50 fixed charge from the data. The loss fell from {M['b_loss_epoch_1']:.1f} at epoch 1 to {M['b_final_loss']:.6f} at epoch {M['b_epochs']}.", align="justify")

# ---------------------------------------------------------------- part c
K.heading(doc, "Part (c) — Prediction, loss curve and changed setting")
K.para(doc, "The trained model predicts the fare for 12.5 km (true fare = 30 × 12.5 + 50 = Rs. 425). The training loss is plotted, then the learning rate is changed from 0.01 to 0.001 with every other setting kept the same.", align="justify")

rows = [
    ["Quantity", "Value"],
    ["Prediction for 12.5 km", f"Rs. {M['c_prediction_12_5']:.2f}"],
    ["True fare for 12.5 km", f"Rs. {M['c_true_fare_12_5']:.0f}"],
    ["Absolute error", f"Rs. {M['c_abs_error_12_5']:.2f}"],
]
K.table(doc, rows, font_size=9.5, col_widths=[7.0, 5.0])
K.para(doc, f"The prediction is Rs. {M['c_prediction_12_5']:.2f} against the true Rs. {M['c_true_fare_12_5']:.0f} — an error of Rs. {M['c_abs_error_12_5']:.2f} (about {100 * M['c_abs_error_12_5'] / M['c_true_fare_12_5']:.2f}%).", align="justify")

K.figure(doc, FIG / "c_loss_curve.png", "Figure 1 — Training loss of the one-neuron model (SGD lr = 0.01, 2000 epochs).")

K.para(doc, "**Changed setting — learning rate 0.01 → 0.001 (same 2000 epochs):**", space_after=2)
K.csv_table(doc, TAB / "c_setting_comparison.csv", font_size=9)
K.figure(doc, FIG / "c_loss_curve_lr_comparison.png", "Figure 2 — Loss curves for the two learning rates.")
K.para(doc, f"With the lower learning rate the same 2000 epochs end at weight = {M['c_lr001_weight']:.4f}, bias = {M['c_lr001_bias']:.4f}, a 12.5 km prediction of Rs. {M['c_lr001_prediction_12_5']:.2f} and MSE = {M['c_lr001_final_loss']:.1f}, while the original run reached MSE = {M['b_final_loss']:.6f}. A 10× smaller step means the optimizer is still far from the minimum after the same budget — the model underfits. The learning rate therefore controls how quickly (and whether) the network reaches the minimum; too large a value can overshoot, too small a value wastes epochs.", align="justify")

# ---------------------------------------------------------------- conclusion
K.heading(doc, "Conclusion")
K.para(doc, "The notebook demonstrated the TensorFlow tensor workflow (creation, element-wise ops, dtype/shape inspection, reshape) and trained a single linear neuron that recovered the fare rule y = 30x + 50 from 10 data points. The learned weight and bias matched the true coefficients, the 12.5 km prediction was close to Rs. 425, and the learning-rate comparison showed the direct effect of optimizer step size on convergence.", align="justify")

out_docx.parent.mkdir(parents=True, exist_ok=True)
doc.save(out_docx)
print("wrote", out_docx)
