<p align="center">
  <img src="docs/assets/banner.svg" width="100%" alt="Deep Learning Lab — neural network experiments">
</p>

# 🧠 Deep_Learning_Lab

<p align="center">
  <img alt="GitHub License" src="https://img.shields.io/github/license/H0NEYP0T-466/Deep_Learning_Lab?style=for-the-badge&color=brightgreen">
  <img alt="GitHub Stars" src="https://img.shields.io/github/stars/H0NEYP0T-466/Deep_Learning_Lab?style=for-the-badge&color=yellow">
  <img alt="GitHub Forks" src="https://img.shields.io/github/forks/H0NEYP0T-466/Deep_Learning_Lab?style=for-the-badge&color=blue">
  <img alt="GitHub Issues" src="https://img.shields.io/github/issues/H0NEYP0T-466/Deep_Learning_Lab?style=for-the-badge&color=red">
  <img alt="GitHub Pull Requests" src="https://img.shields.io/github/issues-pr/H0NEYP0T-466/Deep_Learning_Lab?style=for-the-badge&color=orange">
  <img alt="Contributions Welcome" src="https://img.shields.io/badge/Contributions-Welcome-brightgreen?style=for-the-badge">
  <img alt="Last Commit" src="https://img.shields.io/github/last-commit/H0NEYP0T-466/Deep_Learning_Lab?style=for-the-badge&color=purple">
  <img alt="Commit Activity" src="https://img.shields.io/github/commit-activity/m/H0NEYP0T-466/Deep_Learning_Lab?style=for-the-badge&color=teal">
  <img alt="Repo Size" src="https://img.shields.io/github/repo-size/H0NEYP0T-466/Deep_Learning_Lab?style=for-the-badge&color=blueviolet">
  <img alt="Code Size" src="https://img.shields.io/github/languages/code-size/H0NEYP0T-466/Deep_Learning_Lab?style=for-the-badge&color=indigo">
  <img alt="Top Language" src="https://img.shields.io/github/languages/top/H0NEYP0T-466/Deep_Learning_Lab?style=for-the-badge&color=critical">
  <img alt="Languages Count" src="https://img.shields.io/github/languages/count/H0NEYP0T-466/Deep_Learning_Lab?style=for-the-badge&color=success">
  <img alt="Documentation" src="https://img.shields.io/badge/Docs-Available-green?style=for-the-badge&logo=readthedocs&logoColor=white">
  <img alt="Open Source Love" src="https://img.shields.io/badge/Open%20Source-%E2%9D%A4-red?style=for-the-badge">
</p>

🧠 Deep Learning Lab — Lab Tasks 01–12: TensorFlow/Keras basics, MLPs and forward propagation, MNIST and Fashion-MNIST CNNs, binary and multi-class classification, EDA, pre-processing, augmentation and a RAG chatbot. Every task ships an executed notebook (Kaggle or Colab), its outputs archive and a Word manual 📚

## 🔗 Links

[Results gallery](#gallery) · [Task sheet](TASKS/DL%20Lab%20Tasks.pdf) · [Combined manual (PDF)](TASKS/Fall-23-BSCS-466_DL_Lab_Tasks_01-12_Combined.pdf) · [Task index](#tasks) · [Issues](https://github.com/H0NEYP0T-466/Deep_Learning_Lab/issues) · [Contributing](CONTRIBUTING.md)

<a id="gallery"></a>
### From a straight line to a curved boundary

![Lab Task 02 decision boundaries: single neuron vs MLP on two moons](docs/images/task02_decision_boundaries.png)

[Lab Task 02](TASKS/LabTask02) trains a single sigmoid neuron and a 16-unit ReLU MLP on the same two-moons split. The left boundary is one straight line (86% test accuracy); the right one bends around both crescents (98%). The hidden non-linearity is the entire difference.

## 📑 Table of Contents

[Installation](#installation) · [Usage examples](#usage) · [Features](#features) · [Tasks](#tasks) · [Course materials](#materials) · [Folder structure](#structure) · [Contributing](#contribute) · [License](#license-info) · [Security](#security-policy) · [Code of conduct](#conduct) · [Tech stack](#stack) · [Dependencies](#packages)

<a id="installation"></a>
## 🚀 Installation

For a first run, use Git and Python 3 with a virtual environment. These Bash commands install the packages for exploring the output figures and running a notebook editor.

```bash
git clone https://github.com/H0NEYP0T-466/Deep_Learning_Lab.git
cd Deep_Learning_Lab
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy pandas matplotlib seaborn scikit-learn tensorflow jupyterlab
```

On Windows, activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell. Tasks 10–12 additionally need `imbalanced-learn`, `sentence-transformers`, `faiss-cpu`, `transformers`, `gradio` and `playwright`; the notebooks install what they miss themselves. Nothing in this repository trains on a local machine by design — the submitted runs executed on Kaggle CPU kernels (odd tasks) and Google Colab runtimes (even tasks, Task 12 on a T4).

<a id="usage"></a>
## ⚡ Usage Examples

**Inspect a result without retraining.** Run this Bash example from the repository root. It reads a figure straight out of the Task 07 outputs archive and displays the Fashion-MNIST confusion matrix.

```bash
python - <<'PYTHON'
from pathlib import Path
from zipfile import ZipFile
from PIL import Image
import matplotlib.pyplot as plt

with ZipFile(next(Path("TASKS/LabTask07").glob("*_outputs.zip"))) as archive:
    name = next(n for n in archive.namelist() if n.endswith("c_confusion_matrix.png"))
    with archive.open(name) as stream:
        image = Image.open(stream).convert("RGB")

print(image.size)
plt.figure(figsize=(8, 7))
plt.imshow(image)
plt.axis("off")
plt.tight_layout()
plt.show()
PYTHON
```

On a server without a display, replace `plt.show()` with `plt.savefig("confusion.png")`. The same figures are already extracted under `TASKS/LabTaskNN/outputs/figures/`, and every measured number lives in `outputs/metrics.json`.

**Re-run a task.** Open `TASKS/LabTaskNN/Fall-23-BSCS-466_LabTaskNN.ipynb` in Jupyter, Colab or Kaggle and run all cells top to bottom. Each notebook is self-contained: it loads its dataset, writes `figures/`, `tables/`, `metrics.json` and `RESULTS.md`, then zips them. The delivered copies already carry the outputs of the submitted run.

**Rebuild the manuals.** With `python-docx` installed, `python TASKS/_build/build_taskNN_docx.py <outputs_dir> <out.docx>` regenerates a Word report from a run's outputs, and `python TASKS/_build/combine_docx_to_pdf.py TASKS <out.pdf>` prints all twelve into one A4 PDF (headless Chromium/Brave; no office suite required).

<a id="features"></a>
## ✨ Features

- **Twelve complete lab tasks** against the official task sheet, each with parts (a)/(b)/(c) answered under separate headings in the manual.
- **Executed notebooks with visible outputs** — every code cell carries the stdout and figures of the submitted run, on the platform stated on the manual's cover.
- **Outputs archives plus extracted copies** — `*_outputs.zip` and `outputs/` hold the same figures, CSV tables, `metrics.json` and `RESULTS.md`.
- **Hand calculations verified by code** — forward propagation, parameter counts, convolution and pooling are computed by hand in the notebook and checked against NumPy/TensorFlow.
- **Measured, not asserted** — every number in a manual is read from that run's metrics/tables; where a run contradicted the prose (Task 11's retrieval ranks) the prose was corrected.
- **A RAG chatbot with a browser interface** — Task 12 ships a Gradio screenshot, the prompt template and a five-question with/without-RAG evaluation.
- **One combined PDF** of all twelve manuals (53 pages, A4) for printing or submission.

### Where the model gets it wrong

![Fashion-MNIST confusion matrix](docs/images/task07_confusion_matrix.png)

[Lab Task 07](TASKS/LabTask07) reads the CNN's mistakes off the confusion matrix: T-shirt/top ↔ Shirt accounts for 203 confusions, and the five misclassified images shown in the manual are all look-alike garments — errors with a mechanism, not noise.

<a id="tasks"></a>
### Tasks

| Task | Topic | Platform | Headline result | Artifacts |
|---|---|---|---|---|
| [01](TASKS/LabTask01) | TensorFlow & Keras basics (taxi fare rule) | Kaggle CPU | weight 30.0014 / bias 49.99; 12.5 km → Rs. 425.01 | [nb](TASKS/LabTask01/Fall-23-BSCS-466_LabTask01.ipynb) · [zip](TASKS/LabTask01/Fall-23-BSCS-466_LabTask01_outputs.zip) · [docx](TASKS/LabTask01/Fall-23-BSCS-466_LabTask01.docx) |
| [02](TASKS/LabTask02) | Hidden layers, MLP, forward propagation | Colab CPU | moons 86% single neuron vs 98% MLP; hand pass 0.5271 verified | [nb](TASKS/LabTask02/Fall-23-BSCS-466_LabTask02.ipynb) · [zip](TASKS/LabTask02/Fall-23-BSCS-466_LabTask02_outputs.zip) · [docx](TASKS/LabTask02/Fall-23-BSCS-466_LabTask02.docx) |
| [03](TASKS/LabTask03) | MNIST digit MLP | Kaggle CPU | 109,386 params; 97.39% (bs 64) vs 97.02% (bs 256) | [nb](TASKS/LabTask03/Fall-23-BSCS-466_LabTask03.ipynb) · [zip](TASKS/LabTask03/Fall-23-BSCS-466_LabTask03_outputs.zip) · [docx](TASKS/LabTask03/Fall-23-BSCS-466_LabTask03.docx) |
| [04](TASKS/LabTask04) | Binary classification, threshold choice | Colab CPU | malignant recall 0.9286 → 0.9524 at threshold 0.3 | [nb](TASKS/LabTask04/Fall-23-BSCS-466_LabTask04.ipynb) · [zip](TASKS/LabTask04/Fall-23-BSCS-466_LabTask04_outputs.zip) · [docx](TASKS/LabTask04/Fall-23-BSCS-466_LabTask04.docx) |
| [05](TASKS/LabTask05) | Multi-class softmax (wine) | Kaggle CPU | 275 params; 97.22% test accuracy | [nb](TASKS/LabTask05/Fall-23-BSCS-466_LabTask05.ipynb) · [zip](TASKS/LabTask05/Fall-23-BSCS-466_LabTask05_outputs.zip) · [docx](TASKS/LabTask05/Fall-23-BSCS-466_LabTask05.docx) |
| [06](TASKS/LabTask06) | Convolution, padding, stride, pooling by hand | Colab CPU | conv [[30,30,0]]×3 and pool [[6,5],[8,9]] exact vs TF; 18,816 params | [nb](TASKS/LabTask06/Fall-23-BSCS-466_LabTask06.ipynb) · [zip](TASKS/LabTask06/Fall-23-BSCS-466_LabTask06_outputs.zip) · [docx](TASKS/LabTask06/Fall-23-BSCS-466_LabTask06.docx) |
| [07](TASKS/LabTask07) | Fashion-MNIST CNN vs MLP | Kaggle CPU | CNN 90.34% vs MLP 86.21%; T-shirt/top ↔ Shirt 203 confusions | [nb](TASKS/LabTask07/Fall-23-BSCS-466_LabTask07.ipynb) · [zip](TASKS/LabTask07/Fall-23-BSCS-466_LabTask07_outputs.zip) · [docx](TASKS/LabTask07/Fall-23-BSCS-466_LabTask07.docx) |
| [08](TASKS/LabTask08) | Titanic EDA | Colab CPU | 891×15, 107 duplicates; female survival 74.2% vs male 18.9% | [nb](TASKS/LabTask08/Fall-23-BSCS-466_LabTask08.ipynb) · [zip](TASKS/LabTask08/Fall-23-BSCS-466_LabTask08_outputs.zip) · [docx](TASKS/LabTask08/Fall-23-BSCS-466_LabTask08.docx) |
| [09](TASKS/LabTask09) | Cleaning, encoding, scaling | Kaggle CPU | 784 clean rows; 102 fare outliers capped; train (627,11)/test (157,11) | [nb](TASKS/LabTask09/Fall-23-BSCS-466_LabTask09.ipynb) · [zip](TASKS/LabTask09/Fall-23-BSCS-466_LabTask09_outputs.zip) · [docx](TASKS/LabTask09/Fall-23-BSCS-466_LabTask09.docx) |
| [10](TASKS/LabTask10) | Oversampling, SMOTE, image augmentation | Colab CPU | fraud recall 0.381 → 0.714 / 0.667; 8 augmented images | [nb](TASKS/LabTask10/Fall-23-BSCS-466_LabTask10.ipynb) · [zip](TASKS/LabTask10/Fall-23-BSCS-466_LabTask10_outputs.zip) · [docx](TASKS/LabTask10/Fall-23-BSCS-466_LabTask10.docx) |
| [11](TASKS/LabTask11) | RAG: chunking, embeddings, FAISS retrieval | Kaggle CPU | 12 chunks (300/50); top-1 Attendance Policy, score 0.5791 | [nb](TASKS/LabTask11/Fall-23-BSCS-466_LabTask11.ipynb) · [zip](TASKS/LabTask11/Fall-23-BSCS-466_LabTask11_outputs.zip) · [docx](TASKS/LabTask11/Fall-23-BSCS-466_LabTask11.docx) |
| [12](TASKS/LabTask12) | RAG chatbot, Gradio UI, evaluation | Colab T4 | Qwen2.5-0.5B; both out-of-handbook questions refused with RAG | [nb](TASKS/LabTask12/Fall-23-BSCS-466_LabTask12.ipynb) · [zip](TASKS/LabTask12/Fall-23-BSCS-466_LabTask12_outputs.zip) · [docx](TASKS/LabTask12/Fall-23-BSCS-466_LabTask12.docx) |

<a id="materials"></a>
### Course materials

- [Task sheet (PDF)](TASKS/DL%20Lab%20Tasks.pdf) — the twelve tasks with marks and submission rules.
- [Combined manual (PDF, 53 pages)](TASKS/Fall-23-BSCS-466_DL_Lab_Tasks_01-12_Combined.pdf) — all twelve Word manuals in one A4 document.
- Reference notebooks supplied with the course: [binary vs multi-class](TASKS/DL_Lab_Binary_vs_MultiClass_Classification%20(1).ipynb), [CNN lab](TASKS/CNN_Lab%20(1).ipynb), [breast cancer](TASKS/Binary_Classification_Breast_Cancer.ipynb), [diabetes](TASKS/Binary_Classification_Diabetes.ipynb), [digits](TASKS/MultiClass_Classification_Digits.ipynb), plus the earlier [submitted CNN](TASKS/Fall-23-BSCS-466_Muhammad_Fezan_CNN_Lab.ipynb) and [classification tasks](TASKS/Fall-23-BSCS-466_Muhammad_Fezan_DL_Lab_Tasks.ipynb) notebooks.
- [EDA / pre-processing / augmentation lab](QUIZ/EDA_Preprocessing_Augmentation_Numeric_and_Image.ipynb) and [RAG from scratch](QUIZ/RAG_Chatbot_from_Scratch.ipynb) — the notebooks Tasks 08–12 build on.
- [Quiz revision (PDF)](QUIZ/DL_Lab_Quiz_Revision.pdf) and the [25 Nov lab notebook](DL_lab_25_nov.ipynb).

<a id="structure"></a>
## 📂 Folder Structure

```
Deep_Learning_Lab/
├── TASKS/
│   ├── DL Lab Tasks.pdf                  # official task sheet
│   ├── Fall-23-BSCS-466_DL_Lab_Tasks_01-12_Combined.pdf
│   ├── LabTask01/ … LabTask12/
│   │   ├── Fall-23-BSCS-466_LabTaskNN.ipynb      # executed, outputs visible
│   │   ├── Fall-23-BSCS-466_LabTaskNN_outputs.zip
│   │   ├── Fall-23-BSCS-466_LabTaskNN.docx       # Word manual
│   │   └── outputs/                            # extracted figures/tables/metrics
│   ├── _build/                           # notebook sources, report builders, Kaggle drivers
│   └── (reference notebooks)
├── QUIZ/                                 # quiz revision + EDA/RAG reference notebooks
├── DL_lab_25_nov.ipynb
├── docs/images/                          # README gallery
└── .github/                              # issue forms + PR template
```

<a id="contribute"></a>
## 🤝 Contributing

Contributions are welcome. Read [CONTRIBUTING.md](CONTRIBUTING.md) for the issue forms, branch naming and the verification steps expected before a pull request.

<a id="license-info"></a>
## 📜 License

Distributed under the MIT License. See [LICENSE](LICENSE) for details.

<a id="security-policy"></a>
## 🛡 Security

Review notebook cells before running them, especially install/download commands. Report vulnerabilities privately per [SECURITY.md](SECURITY.md).

<a id="conduct"></a>
## 📏 Code of Conduct

This project follows the [Contributor Covenant](CODE_OF_CONDUCT.md).

<a id="stack"></a>
## 🛠 Tech Stack

- **Languages:** Python 3 (notebooks + builders), Markdown, YAML.
- **Deep learning:** TensorFlow / Keras (Sequential, Dense, Conv2D, MaxPooling2D, preprocessing layers).
- **Classical ML / data:** scikit-learn, imbalanced-learn (RandomOverSampler, SMOTE), pandas, NumPy.
- **Retrieval / generation:** sentence-transformers (all-MiniLM-L6-v2), FAISS (IndexFlatIP), transformers (Qwen2.5-0.5B-Instruct), Gradio.
- **Execution platforms:** Kaggle CPU kernels (driver + nbclient), Google Colab CPU/T4 via the official `colab` CLI.
- **Reporting:** python-docx manuals; docx → HTML → headless Chromium/Brave for the combined PDF; Playwright for the Gradio screenshot.

<a id="packages"></a>
## 📦 Dependencies & Packages

### Runtime dependencies

`numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn`, `tensorflow` (Tasks 01–07, 10), `imbalanced-learn` (Task 10), `sentence-transformers`, `faiss-cpu` (Tasks 11–12), `transformers`, `accelerate`, `torch` (Task 12), `gradio`, `playwright` (Task 12).

### Development and report generation

`python-docx`, `Pillow`, `nbformat`, `nbclient` (Kaggle driver), and a Chromium-family browser (`brave`/`chrome`) for printing the combined PDF.

### Optional and task-specific packages

Datasets ship with scikit-learn/Keras/seaborn or download at run time (MNIST, Fashion-MNIST, Titanic, all-MiniLM-L6-v2, Qwen2.5-0.5B-Instruct); no private data or credentials are stored in this repository.

---

<p align="center">Made with ❤️ by <a href="https://github.com/H0NEYP0T-466">honeypot</a></p>
