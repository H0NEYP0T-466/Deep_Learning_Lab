#!/usr/bin/env python3
"""Build Fall-23-BSCS-466_LabTask03.docx from the run outputs."""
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
K.header_footer(doc, "03", "Digit Recognition with an MLP on MNIST")
K.cover(doc, "03", "Digit Recognition with an MLP on MNIST")

K.heading(doc, "Objective")
K.para(doc, "Build, check and train an MLP that reads handwritten digits.", align="justify")
K.para(doc, "**Scenario.** Pakistan Post wants to read the handwritten postal codes on envelopes automatically. As a first prototype you will train an MLP on the MNIST digits (28 × 28 grayscale images, 10 classes).", align="justify")
K.para(doc, "The notebook was executed end-to-end; the outputs quoted below were read from the run's outputs zip.", size=10, italic=True)

# ---------------------------------------------------------------- part a
K.heading(doc, "Part (a) — Load, normalise, flatten and display MNIST")
K.para(doc, f"MNIST was loaded with `tf.keras.datasets.mnist`: {M['a_train_samples']:,} training images and {M['a_test_samples']:,} test images of 28 × 28 pixels. Pixels were converted to `float32` and divided by 255 to bring them into [0, 1], then every image was flattened from 28 × 28 to a {M['a_features']}-value vector. The dataset has {M['a_num_classes']} classes (digits 0–9).", align="justify")
K.code_block(doc, '''(x_train_img, y_train), (x_test_img, y_test) = tf.keras.datasets.mnist.load_data()
x_train = (x_train_img.astype("float32") / 255.0).reshape(-1, 784)
x_test  = (x_test_img.astype("float32") / 255.0).reshape(-1, 784)''')
K.figure(doc, FIG / "a_sample_images.png", "Figure 1 — Nine sample MNIST images with their labels.", width_in=4.3)
import csv as _csv
with open(TAB / "a_sample_labels.csv", newline="") as _f:
    _labels = [r[1] for r in list(_csv.reader(_f))[1:]]
K.para(doc, f"Sample labels (first nine training images): {', '.join(_labels)}. Each image is legible and correctly labelled; the input matrix shape is ({M['a_train_samples']}, {M['a_features']}).", align="justify")

# ---------------------------------------------------------------- part b
K.heading(doc, "Part (b) — Build the MLP and count parameters by hand")
K.para(doc, "Architecture: `784 → Dense(128, relu) → Dense(64, relu) → Dense(10, softmax)`. Each Dense layer has `inputs × units` weights plus `units` biases:", align="justify")
K.bullets(doc, [
    "Dense(128): 784 × 128 + 128 = 100,352 + 128 = **100,480**",
    "Dense(64): 128 × 64 + 64 = 8,192 + 64 = **8,256**",
    "Dense(10): 64 × 10 + 10 = 640 + 10 = **650**",
    "**Total = 109,386**",
])
K.code_block(doc, '''model = tf.keras.Sequential([
    Input(shape=(784,)),
    Dense(128, activation="relu"),
    Dense(64,  activation="relu"),
    Dense(10,  activation="softmax"),
])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.summary()''')
K.para(doc, "**Hand calculation vs model.summary()**", space_after=2)
K.csv_table(doc, TAB / "b_param_calculation.csv", font_size=9)
K.para(doc, f"The hand calculation matches `model.summary()` on every layer and on the total: **{M['b_model_total_params']:,}** trainable parameters ({M['b_dense_128_params']:,} + {M['b_dense_64_params']:,} + {M['b_dense_10_params']:,}). Match = {M['b_params_match']}.", align="justify")

# ---------------------------------------------------------------- part c
K.heading(doc, "Part (c) — Train with batch size 64 and 256")
K.para(doc, "Both models use the same architecture, Adam, sparse categorical cross-entropy, 5 epochs and `validation_split=0.1`; only the batch size differs. The curves and the test accuracy are reported for each run.", align="justify")
K.para(doc, "**Comparison table**", space_after=2)
K.csv_table(doc, TAB / "c_batch_comparison.csv", font_size=8.5)
K.figure(doc, FIG / "c_curves_bs64.png", "Figure 2 — Accuracy and loss curves, batch size 64.")
K.figure(doc, FIG / "c_curves_bs256.png", "Figure 3 — Accuracy and loss curves, batch size 256.")
K.figure(doc, FIG / "c_batch_comparison.png", "Figure 4 — Validation accuracy per epoch and final test accuracy for both batch sizes.")
K.para(doc, f"With batch size 64 the model took {M['c_bs64_steps_per_epoch']} optimizer steps per epoch and reached **{M['c_bs64_test_accuracy']:.2%}** test accuracy ({M['c_bs64_test_loss']:.4f} test loss) in {M['c_bs64_time_sec']:.1f} s. With batch size 256 it took only {M['c_bs256_steps_per_epoch']} steps per epoch and reached **{M['c_bs256_test_accuracy']:.2%}** ({M['c_bs256_test_loss']:.4f} test loss) in {M['c_bs256_time_sec']:.1f} s. Smaller batches make more updates per epoch, which gave a {100 * (M['c_bs64_test_accuracy'] - M['c_bs256_test_accuracy']):.2f} percentage-point accuracy edge here; larger batches train faster per epoch but take fewer update steps.", align="justify")

# ---------------------------------------------------------------- conclusion
K.heading(doc, "Conclusion")
K.para(doc, f"The MLP with 109,386 parameters learned MNIST to {M['c_bs64_test_accuracy']:.2%} test accuracy in 5 epochs (batch 64) and {M['c_bs256_test_accuracy']:.2%} with batch 256. The parameter count was verified by hand against `model.summary()`, and the batch-size experiment showed the accuracy/runtime trade-off of fewer, larger updates.", align="justify")

out_docx.parent.mkdir(parents=True, exist_ok=True)
doc.save(out_docx)
print("wrote", out_docx)
