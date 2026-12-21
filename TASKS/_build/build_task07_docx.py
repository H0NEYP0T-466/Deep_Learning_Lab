#!/usr/bin/env python3
"""Build Fall-23-BSCS-466_LabTask07.docx from the run outputs."""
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
K.header_footer(doc, "07", "Image Classification with a CNN on Fashion-MNIST")
K.cover(doc, "07", "Image Classification with a CNN on Fashion-MNIST")

K.heading(doc, "Objective")
K.para(doc, "Train a CNN on clothing images, compare it with an MLP and study its mistakes.", align="justify")
K.para(doc, "**Scenario.** An online clothing store wants to tag product photos automatically into 10 categories (T-shirt, trouser, pullover, dress, coat, sandal, shirt, sneaker, bag, ankle boot) using the Fashion-MNIST dataset.", align="justify")
K.para(doc, "The notebook was executed end-to-end; the outputs quoted below were read from the run's outputs zip.", size=10, italic=True)

# ---------------------------------------------------------------- part a
K.heading(doc, "Part (a) — Load, reshape, normalise and build the CNN")
K.para(doc, f"Fashion-MNIST was loaded with `tf.keras.datasets.fashion_mnist`: {M['a_train_samples']:,} training and {M['a_test_samples']:,} test images of 28 × 28 grayscale pixels in 10 classes. Pixels were scaled to [0, 1] and reshaped to `28 × 28 × 1`.", align="justify")
K.code_block(doc, '''(x_train_img, y_train), (x_test_img, y_test) = tf.keras.datasets.fashion_mnist.load_data()
x_train = (x_train_img.astype("float32") / 255.0).reshape(-1, 28, 28, 1)
x_test  = (x_test_img.astype("float32") / 255.0).reshape(-1, 28, 28, 1)

cnn = tf.keras.Sequential([
    Input(shape=(28, 28, 1)),
    Conv2D(32, (3, 3), activation="relu", padding="same"), MaxPooling2D(2),
    Conv2D(64, (3, 3), activation="relu", padding="same"), MaxPooling2D(2),
    Flatten(),
    Dense(64, activation="relu"),
    Dense(10, activation="softmax"),
])
cnn.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])''')
K.para(doc, f"The model has two `Conv2D + MaxPooling2D` blocks (32 and 64 filters), then `Flatten → Dense(64, relu) → Dense(10, softmax)`, for a total of **{M['a_cnn_params']:,}** trainable parameters.", align="justify")
K.para(doc, "**Model summary**", space_after=2)
K.table(doc, [
    ["Layer", "Output shape", "Parameters"],
    ["Conv2D(32, 3x3, same, relu)", "28 x 28 x 32", "320"],
    ["MaxPooling2D(2)", "14 x 14 x 32", "0"],
    ["Conv2D(64, 3x3, same, relu)", "14 x 14 x 64", "18,496"],
    ["MaxPooling2D(2)", "7 x 7 x 64", "0"],
    ["Flatten", "3136", "0"],
    ["Dense(64, relu)", "64", "200,768"],
    ["Dense(10, softmax)", "10", "650"],
    ["Total", "", f"{M['a_cnn_params']:,}"],
], font_size=9, col_widths=[6.0, 4.0, 3.5])

# ---------------------------------------------------------------- part b
K.heading(doc, "Part (b) — Train the CNN, train an MLP and compare")
K.para(doc, "Both models were trained on the same data for 5 epochs with batch size 128, Adam and sparse categorical cross-entropy. The MLP is `Flatten → Dense(128, relu) → Dense(10, softmax)`.", align="justify")
K.para(doc, "**Comparison table**", space_after=2)
K.csv_table(doc, TAB / "b_model_comparison.csv", font_size=8.5)
K.figure(doc, FIG / "b_training_curves.png", "Figure 1 — Accuracy and loss curves: CNN vs MLP over 5 epochs.")
K.figure(doc, FIG / "b_accuracy_comparison.png", "Figure 2 — Test accuracy after 5 epochs.", width_in=4.6)
K.para(doc, f"The CNN reached **{M['b_cnn_test_accuracy']:.2%}** test accuracy versus **{M['b_mlp_test_accuracy']:.2%}** for the MLP — a gain of {100 * (M['b_cnn_test_accuracy'] - M['b_mlp_test_accuracy']):.2f} percentage points. The CNN uses {M['b_cnn_params']:,} parameters against {M['b_mlp_params']:,} for the MLP and took {M['b_cnn_train_time']:.1f} s to train on CPU versus {M['b_mlp_train_time']:.1f} s. The convolutional filters share weights across all spatial positions and learn local edge/texture patterns, which is why the CNN generalises better on images even though its dense head is smaller (64 units vs 128).", align="justify")

# ---------------------------------------------------------------- part c
K.heading(doc, "Part (c) — Confusion matrix, most confused classes and misclassified images")
K.para(doc, "The 10 × 10 confusion matrix of the CNN's test predictions is shown below (rows = true class, columns = predicted class).", align="justify")
K.figure(doc, FIG / "c_confusion_matrix.png", "Figure 3 — CNN confusion matrix on the Fashion-MNIST test set.", width_in=5.6)
K.para(doc, f"The two classes the CNN confuses most are **{M['c_most_confused_pair']}**: {M['c_most_confused_forward']} T-shirt/top images were predicted as Shirt and {M['c_most_confused_reverse']} Shirt images were predicted as T-shirt/top — **{M['c_most_confused_total']}** confusions in total. The next most confused pair is {M['c_second_confused_pair']} ({M['c_second_confused_total']}). These categories share very similar silhouettes at 28 × 28 resolution.", align="justify")
K.para(doc, "**Five misclassified test images**", space_after=2)
K.csv_table(doc, TAB / "c_misclassified.csv", font_size=9)
K.figure(doc, FIG / "c_misclassified_images.png", "Figure 4 — Five misclassified images with true and predicted labels.")
K.para(doc, "The five errors are all between look-alike garment types (shoes vs sandals, coats vs shirts/pullovers, dresses vs coats), consistent with the confusion-matrix pattern rather than random noise.", align="justify")

# ---------------------------------------------------------------- conclusion
K.heading(doc, "Conclusion")
K.para(doc, f"After 5 epochs the CNN reached {M['b_cnn_test_accuracy']:.2%} test accuracy on Fashion-MNIST compared with {M['b_mlp_test_accuracy']:.2%} for the MLP, confirming the advantage of convolutional weight sharing for images. The confusion matrix showed that the largest errors are between T-shirt/top and Shirt ({M['c_most_confused_total']} confusions), followed by {M['c_second_confused_pair']} ({M['c_second_confused_total']}), and the five misclassified examples illustrate those same visually similar categories.", align="justify")

out_docx.parent.mkdir(parents=True, exist_ok=True)
doc.save(out_docx)
print("wrote", out_docx)
