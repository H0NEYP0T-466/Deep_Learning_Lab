#!/usr/bin/env python3
"""Build Fall-23-BSCS-466_LabTask06.docx from the run outputs."""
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
K.header_footer(doc, "06", "Convolution, Padding, Stride and Pooling by Hand")
K.cover(doc, "06", "Convolution, Padding, Stride and Pooling by Hand")

K.heading(doc, "Objective")
K.para(doc, "Understand what a CNN layer does by computing convolution, pooling and output sizes yourself.", align="justify")
K.para(doc, "**Scenario.** A phone camera app needs to find vertical edges in a photo. The task uses a 5 × 5 image and 3 × 3 kernel for part (a), and a 4 × 4 feature map for part (c).", align="justify")
K.para(doc, "The notebook was executed end-to-end; the outputs quoted below were read from the run's outputs zip.", size=10, italic=True)

# ---------------------------------------------------------------- part a
K.heading(doc, "Part (a) — Convolve the 5 × 5 image with the 3 × 3 kernel by hand")
K.para(doc, "Image (all rows `[0, 0, 10, 10, 10]`):", space_after=2)
K.code_block(doc, '''0  0  10 10 10
0  0  10 10 10
0  0  10 10 10
0  0  10 10 10
0  0  10 10 10

kernel:
-1  0  1
-1  0  1
-1  0  1''')
K.para(doc, "With stride 1 and no padding the output is 3 × 3. Each output cell is the element-wise product of the 3 × 3 patch and the kernel, summed. Every row of the patch is identical, so one row contributes `−1·a + 0·b + 1·c = c − a`:", align="justify")
K.bullets(doc, [
    "Output column 1 (patch columns 0–2 = [0, 0, 10]): 10 − 0 = 10 per row → 10 + 10 + 10 = **30**",
    "Output column 2 (patch columns 1–3 = [0, 10, 10]): 10 − 0 = 10 per row → **30**",
    "Output column 3 (patch columns 2–4 = [10, 10, 10]): 10 − 10 = 0 per row → **0**",
])
K.para(doc, "Output = `[[30, 30, 0], [30, 30, 0], [30, 30, 0]]`.", space_after=2)
K.para(doc, "**Hand output (verified with NumPy loops and `tf.nn.conv2d`)**", space_after=2)
K.csv_table(doc, TAB / "a_conv_output.csv", font_size=9.5)
K.para(doc, f"`tf.nn.conv2d` produced the identical matrix (maximum absolute difference = {M['a_max_diff_vs_tf']}).", align="justify")
K.figure(doc, FIG / "a_convolution_visual.png", "Figure 1 — Input image, kernel and the 3 × 3 output feature map.")
K.para(doc, "**What the result shows.** The kernel is a vertical-edge detector (`−1, 0, +1` across columns). Its output is 30 wherever the window crosses the boundary from dark (0) to bright (10) — the left edge of the bright region — and 0 where the window lies entirely inside the uniform bright area. The feature map therefore highlights the vertical edge and suppresses flat regions; a bright-to-dark transition would produce the same magnitude with the opposite sign.", align="justify")

# ---------------------------------------------------------------- part b
K.heading(doc, "Part (b) — Output shapes and parameters of a small CNN")
K.para(doc, "Input: `28 × 28 × 1`.", space_after=2)
K.bullets(doc, [
    "`Conv2D(32, (3, 3), padding='same')` → output `28 × 28 × 32`; parameters = 3·3·1·32 + 32 = 288 + 32 = **320**",
    "`MaxPooling2D(2)` → output `14 × 14 × 32`; parameters = **0**",
    "`Conv2D(64, (3, 3))` (valid padding) → `floor((14 − 3)/1) + 1 = 12` → output `12 × 12 × 64`; parameters = 3·3·32·64 + 64 = 18,432 + 64 = **18,496**",
    "`MaxPooling2D(2)` → output `6 × 6 × 64`; parameters = **0**",
    "**Total parameters = 18,816**",
])
K.code_block(doc, '''cnn = tf.keras.Sequential([
    Input(shape=(28, 28, 1)),
    Conv2D(32, (3, 3), padding="same", activation="relu"),
    MaxPooling2D(2),
    Conv2D(64, (3, 3), activation="relu"),
    MaxPooling2D(2),
])
cnn.summary()''')
K.para(doc, "**Hand calculation vs model.summary()**", space_after=2)
K.csv_table(doc, TAB / "b_layer_shapes.csv", font_size=9)
K.para(doc, f"`model.summary()` confirms every hand-computed output shape and parameter count: {M['b_conv1_params']} + {M['b_conv2_params']} = **{M['b_total_params']}** parameters, ending at `6 × 6 × 64` (match = {M['b_shapes_match']}).", align="justify")

# ---------------------------------------------------------------- part c
K.heading(doc, "Part (c) — 2 × 2 max pooling with stride 2 on a 4 × 4 feature map")
K.para(doc, "Feature map:", space_after=2)
K.code_block(doc, '''1  3  2  1
4  6  5  2
7  2  9  1
3  8  4  6''')
K.para(doc, "The map is split into four non-overlapping 2 × 2 windows and the maximum of each window is kept:", align="justify")
K.bullets(doc, [
    "top-left [[1, 3], [4, 6]] → **6**",
    "top-right [[2, 1], [5, 2]] → **5**",
    "bottom-left [[7, 2], [3, 8]] → **8**",
    "bottom-right [[9, 1], [4, 6]] → **9**",
])
K.para(doc, "Output = `[[6, 5], [8, 9]]`.", space_after=2)
K.csv_table(doc, TAB / "c_maxpool_output.csv", font_size=9.5)
K.para(doc, f"The hand pooling and `tf.keras.layers.MaxPooling2D(pool_size=2, strides=2)` agree exactly (maximum absolute difference = {M['c_max_diff_vs_tf']}). Pooling halves each spatial dimension, keeps the strongest activation in every 2 × 2 block, and adds no parameters.", align="justify")
K.figure(doc, FIG / "c_maxpool_visual.png", "Figure 2 — 4 × 4 feature map before and after 2 × 2 max pooling with stride 2.", width_in=5.2)

# ---------------------------------------------------------------- conclusion
K.heading(doc, "Conclusion")
K.para(doc, f"The hand convolution produced [[30, 30, 0], [30, 30, 0], [30, 30, 0]] and matched `tf.nn.conv2d` with difference {M['a_max_diff_vs_tf']}, showing how the kernel responds to the vertical edge. The hand-computed CNN layer shapes and parameters matched `model.summary()` (total {M['b_total_params']:,}), and the hand max-pooling produced [[6, 5], [8, 9]] matching TensorFlow exactly.", align="justify")

out_docx.parent.mkdir(parents=True, exist_ok=True)
doc.save(out_docx)
print("wrote", out_docx)
