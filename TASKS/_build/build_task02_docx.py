#!/usr/bin/env python3
"""Build Fall-23-BSCS-466_LabTask02.docx from the run outputs."""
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
K.header_footer(doc, "02", "MLP and Forward Propagation")
K.cover(doc, "02", "Why Hidden Layers Matter: MLP and Forward Propagation")

K.heading(doc, "Objective")
K.para(doc, "See why a single neuron fails on non-linear data, and compute a forward pass of a small network by hand.", align="justify")
K.para(doc, "**Scenario.** A delivery app wants to separate \u201con-time\u201d and \u201clate\u201d orders, but the two groups are curved and mixed like the two-moons dataset. The team also wants an explanation of how the network turns an input into an output.", align="justify")
K.para(doc, "The notebook was executed end-to-end; the outputs quoted below were read from the run's outputs zip.", size=10, italic=True)

# ---------------------------------------------------------------- part a
K.heading(doc, "Part (a) — Single neuron vs MLP on make_moons")
K.para(doc, "`make_moons(n_samples=500, noise=0.2)` creates two interleaved half-circles, so no straight line can separate the classes. The data was split 80/20 (stratified) and both models were trained with the same optimizer (Adam, lr = 0.01), binary cross-entropy, 300 epochs and batch size 32. The only difference is the hidden layer: a single `Dense(1, sigmoid)` neuron versus `Dense(16, relu) → Dense(1, sigmoid)`.", align="justify")
K.code_block(doc, '''X, y = make_moons(n_samples=500, noise=0.2, random_state=42)
single = Sequential([Input((2,)), Dense(1, activation="sigmoid")])
mlp    = Sequential([Input((2,)), Dense(16, activation="relu"),
                     Dense(1, activation="sigmoid")])
# both: optimizer=Adam(lr=0.01), loss="binary_crossentropy",
#       epochs=300, batch_size=32, validation_split=0.2''')

K.para(doc, "**Accuracy comparison**", space_after=2)
K.csv_table(doc, TAB / "a_accuracy_comparison.csv", font_size=9)
K.para(doc, f"The single neuron reaches **{M['a_single_test_acc']:.2%}** test accuracy ({M['a_single_params']} parameters) while the MLP reaches **{M['a_mlp_test_acc']:.2%}** ({M['a_mlp_params']} parameters) on the same split and training budget — a gap of {100 * (M['a_mlp_test_acc'] - M['a_single_test_acc']):.1f} percentage points. The single neuron only draws one straight line and cannot bend around the crescents; the hidden ReLU layer lets the MLP curve the boundary around both moons.", align="justify")
K.figure(doc, FIG / "a_decision_boundaries.png", "Figure 1 — Decision boundaries of the single neuron (left) and the MLP (right); the black line is the 0.5 probability contour.")

# ---------------------------------------------------------------- part b
K.heading(doc, "Part (b) — Forward pass by hand and NumPy verification")
K.para(doc, "Given network: input x = [1, 2]; hidden neuron 1 weights [0.5, 0.25], bias 0; hidden neuron 2 weights [-1, 0.5], bias 0.5; output weights [1, -1], bias 0; sigmoid activation everywhere.", align="justify")
K.para(doc, "**Hand calculation**", space_after=2)
K.bullets(doc, [
    "Hidden neuron 1: z₁ = 0.5·1 + 0.25·2 + 0 = 1.00  →  a₁ = σ(1.00) = 0.7311",
    "Hidden neuron 2: z₂ = −1·1 + 0.5·2 + 0.5 = 0.50  →  a₂ = σ(0.50) = 0.6225",
    "Output neuron: z_out = 1·a₁ + (−1)·a₂ + 0 = 0.7311 − 0.6225 = 0.1086",
    "Final output: a_out = σ(0.1086) = 0.5271",
])
K.para(doc, "**Verification with NumPy** (same weights, sigmoid computed with `1/(1+exp(-z))`):", space_after=2)
K.csv_table(doc, TAB / "b_forward_pass.csv", font_size=9)
K.para(doc, f"NumPy reproduces the hand values to rounding error (maximum absolute difference {M['b_max_abs_diff']:.2e}). The hidden activations are a₁ = {M['b_a_h1']:.4f} and a₂ = {M['b_a_h2']:.4f}; the final output is **{M['b_a_out']:.4f}** (pre-activation {M['b_z_out']:.4f}). Since the output is above 0.5, the network classifies x = [1, 2] as class 1.", align="justify")

# ---------------------------------------------------------------- part c
K.heading(doc, "Part (c) — Why ReLU is the default, and what happens with no activations")
K.para(doc, "**Why ReLU is the default hidden activation.** `ReLU(z) = max(0, z)` is cheap to compute, does not saturate for positive inputs (its gradient is 1, so gradients flow through deep stacks without vanishing), and produces sparse activations. These properties make it the standard first choice for hidden layers.", align="justify")
K.para(doc, "**If all activations are removed** every layer becomes linear. A stack `Dense(16) → Dense(1)` then collapses algebraically to one matrix and one bias (`W = W₂·W₁`, `b = W₂·b₁ + b₂`), so the extra layers add parameters but no expressive power and the decision boundary stays a straight line.", align="justify")
K.para(doc, "**Experiment.** A linear-only stack (`Dense(16)` with no activation → `Dense(1, sigmoid)`) was trained on the same moons split:", align="justify")
K.table(doc, [
    ["Model", "Parameters", "Train accuracy", "Test accuracy"],
    ["Single neuron (part a)", M["a_single_params"], f"{M['a_single_train_acc']:.4f}", f"{M['a_single_test_acc']:.4f}"],
    ["MLP with ReLU (part a)", M["a_mlp_params"], f"{M['a_mlp_train_acc']:.4f}", f"{M['a_mlp_test_acc']:.4f}"],
    ["Linear-only stack (no activation)", M["c_linear_params"], f"{M['c_linear_train_acc']:.4f}", f"{M['c_linear_test_acc']:.4f}"],
], font_size=9.5, col_widths=[5.6, 2.4, 2.6, 2.4])
K.para(doc, f"The linear-only stack has {M['c_linear_params']} parameters (the same count as the ReLU MLP) but scores only **{M['c_linear_test_acc']:.2%}** test accuracy — back at the single-neuron level — and its boundary is still one straight line (Figure 2). Only the non-linear ReLU hidden layer produced the {M['a_mlp_test_acc']:.2%} MLP result.", align="justify")
K.figure(doc, FIG / "c_linear_only_boundary.png", "Figure 2 — Decision boundary of the linear-only stack: still a single straight line.")

# ---------------------------------------------------------------- conclusion
K.heading(doc, "Conclusion")
K.para(doc, f"On the non-linear two-moons data the single neuron was limited to a linear boundary ({M['a_single_test_acc']:.2%} test accuracy), while a 16-unit ReLU hidden layer raised the MLP to {M['a_mlp_test_acc']:.2%}. The hand-computed forward pass (a₁ = 0.7311, a₂ = 0.6225, output 0.5271) matched NumPy to {M['b_max_abs_diff']:.1e}. Removing the activation collapsed the deeper stack back to a linear model ({M['c_linear_test_acc']:.2%}), confirming why non-linear hidden activations such as ReLU are the default.", align="justify")

out_docx.parent.mkdir(parents=True, exist_ok=True)
doc.save(out_docx)
print("wrote", out_docx)
