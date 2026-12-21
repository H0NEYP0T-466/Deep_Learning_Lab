# %% [markdown]
# # Deep Learning Lab — Lab Task 08
# ## Exploratory Data Analysis of Tabular Data
#
# **Name:** Muhammad Fezan · **Roll No:** Fall-23-BSCS-466 · **Section:** L
# **Course:** Deep Learning Lab · **Instructor:** Miss Farwa
#
# **Objective:** Explore a real dataset and turn what you find into a cleaning plan.
#
# **Scenario:** A travel museum is preparing an exhibit on the Titanic and wants to know who survived and why. The data is loaded with `sns.load_dataset('titanic')` and explored before any modelling.
#
# The last cell packs every figure, table and measured number into
# `Fall-23-BSCS-466_LabTask08_outputs.zip`.

# %% ===== SETUP =====
import os, json, csv, random, zipfile, importlib.util, subprocess, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)

def _find_root():
    for cand in ("/kaggle/working", "/content"):
        if Path(cand).exists():
            return Path(cand)
    return Path.cwd()

ROOT = _find_root()
TASK = "LabTask08"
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

print("output dir:", OUT)

# %% [markdown]
# ## Part (a) — First look at the data
#
# Shape, `info()`, `describe()`, missing values per column and the number of duplicate rows.

# %% ===== PART (a) =====
try:
    titanic = sns.load_dataset("titanic")
except Exception as e:
    print("seaborn download failed, reading the GitHub CSV instead:", type(e).__name__)
    titanic = pd.read_csv("https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv")

print("shape:", titanic.shape)
print("\n--- info() ---")
titanic.info()
print("\n--- describe() ---")
print(titanic.describe().round(3).to_string())
print("\n--- missing values per column ---")
missing = titanic.isna().sum()
missing_pct = (100 * missing / len(titanic)).round(2)
miss_df = pd.DataFrame({"column": titanic.columns, "missing": missing.values, "missing_pct": missing_pct.values})
print(miss_df.to_string(index=False))
dups = int(titanic.duplicated().sum())
print("\nduplicate rows:", dups)
print("columns:", titanic.columns.tolist())

record("a_rows", int(titanic.shape[0]))
record("a_cols", int(titanic.shape[1]))
record("a_duplicate_rows", dups)
record("a_total_missing_cells", int(missing.sum()))
record("a_missing_columns", int((missing > 0).sum()))

savetable("a_missing_values", [["column", "missing", "missing_pct"]] +
          [[r.column, int(r.missing), float(r.missing_pct)] for r in miss_df.itertuples()])

desc = titanic.describe().round(3).reset_index().rename(columns={"index": "statistic"})
savetable("a_describe", [list(desc.columns)] + desc.astype(str).values.tolist())

# %% [markdown]
# The table has 891 passengers and 15 columns. Several columns contain missing values — most notably `age`, `deck` and the two `embarked` fields — and there are duplicate rows. `describe()` shows wide ranges for `fare` and `age`, which the next plots examine.

# %% [markdown]
# ## Part (b) — Univariate and bivariate analysis
#
# Histograms of `age` and `fare`, count plots of `class` and `sex`, and the survival rate grouped by sex and by class.

# %% ===== PART (b) =====
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].hist(titanic["age"].dropna(), bins=20, color="tab:blue", edgecolor="k")
axes[0].set_title("Age distribution"); axes[0].set_xlabel("age"); axes[0].set_ylabel("count")
axes[1].hist(titanic["fare"].dropna(), bins=30, color="tab:orange", edgecolor="k")
axes[1].set_title("Fare distribution"); axes[1].set_xlabel("fare"); axes[1].set_ylabel("count")
savefig(fig, "b_age_fare_hist")

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
sns.countplot(data=titanic, x="class", ax=axes[0])
axes[0].set_title("Passenger class counts")
sns.countplot(data=titanic, x="sex", ax=axes[1])
axes[1].set_title("Sex counts")
savefig(fig, "b_class_sex_count")

surv_sex = titanic.groupby("sex")["survived"].agg(["count", "sum", "mean"]).reset_index()
surv_sex.columns = ["sex", "passengers", "survived", "survival_rate"]
surv_class = titanic.groupby("class", observed=True)["survived"].agg(["count", "sum", "mean"]).reset_index()
surv_class.columns = ["class", "passengers", "survived", "survival_rate"]
print("\nsurvival rate by sex:")
print(surv_sex.to_string(index=False))
print("\nsurvival rate by class:")
print(surv_class.to_string(index=False))

savetable("b_survival_by_sex", [["sex", "passengers", "survived", "survival_rate"]] +
          [[r["sex"], int(r["passengers"]), int(r["survived"]), round(float(r["survival_rate"]), 4)] for _, r in surv_sex.iterrows()])
savetable("b_survival_by_class", [["class", "passengers", "survived", "survival_rate"]] +
          [[r["class"], int(r["passengers"]), int(r["survived"]), round(float(r["survival_rate"]), 4)] for _, r in surv_class.iterrows()])

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].bar(surv_sex["sex"], surv_sex["survival_rate"], color=["tab:blue", "tab:red"])
for i, v in enumerate(surv_sex["survival_rate"]):
    axes[0].text(i, v + 0.02, f"{v:.3f}", ha="center")
axes[0].set_ylim(0, 1); axes[0].set_ylabel("survival rate"); axes[0].set_title("Survival rate by sex")
axes[1].bar(surv_class["class"].astype(str), surv_class["survival_rate"], color=["tab:green", "tab:olive", "tab:brown"])
for i, v in enumerate(surv_class["survival_rate"]):
    axes[1].text(i, v + 0.02, f"{v:.3f}", ha="center")
axes[1].set_ylim(0, 1); axes[1].set_ylabel("survival rate"); axes[1].set_title("Survival rate by class")
savefig(fig, "b_survival_rates")

for _, r in surv_sex.iterrows():
    record(f"b_survival_rate_{r['sex']}", round(float(r["survival_rate"]), 4))
for _, r in surv_class.iterrows():
    record(f"b_survival_rate_class_{r['class']}", round(float(r["survival_rate"]), 4))

print("\nage stats: mean =", round(float(titanic['age'].mean()), 2), "| median =", round(float(titanic['age'].median()), 2))
print("fare stats: mean =", round(float(titanic['fare'].mean()), 2), "| median =", round(float(titanic['fare'].median()), 2),
      "| max =", round(float(titanic['fare'].max()), 2))
record("b_age_mean", round(float(titanic["age"].mean()), 2))
record("b_age_median", round(float(titanic["age"].median()), 2))
record("b_fare_mean", round(float(titanic["fare"].mean()), 2))
record("b_fare_median", round(float(titanic["fare"].median()), 2))
record("b_fare_max", round(float(titanic["fare"].max()), 2))

# %% [markdown]
# **Observations.** Age is roughly bell-shaped around the mid-20s to 30s with missing values. Fare is strongly right-skewed: most tickets cost little and a few cost hundreds. Females survived at a much higher rate than males, and 1st-class passengers survived at a much higher rate than 3rd-class passengers — sex and class are the two strongest signals in the data.

# %% [markdown]
# ## Part (c) — Correlation heatmap and five cleaning to-dos
#
# A correlation heatmap of the numeric columns shows which features move together and which correlate with `survived`. The findings are turned into a five-item cleaning to-do list for the next task (pre-processing).

# %% ===== PART (c) =====
num_cols = titanic.select_dtypes(include=np.number).columns.tolist()
print("numeric columns:", num_cols)
corr = titanic[num_cols].corr().round(3)
print(corr.to_string())
savetable("c_correlation", [[""] + num_cols] + [[c] + [round(float(corr.loc[c, k]), 3) for k in num_cols] for c in num_cols])

fig, ax = plt.subplots(figsize=(9, 7))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, annot_kws={"size": 7}, ax=ax)
ax.set_title("Correlation heatmap — numeric columns (Titanic)")
savefig(fig, "c_correlation_heatmap")

corr_surv = corr["survived"].drop("survived").sort_values(key=lambda s: s.abs(), ascending=False)
print("\ncorrelation with survived (sorted by |r|):")
print(corr_surv.to_string())
record("c_top_corr_with_survived", f"{corr_surv.index[0]} ({corr_surv.iloc[0]:.3f})")
record("c_corr_pclass_survived", round(float(corr.loc["pclass", "survived"]), 3))
record("c_corr_fare_survived", round(float(corr.loc["fare", "survived"]), 3))
record("c_corr_age_survived", round(float(corr.loc["age", "survived"]), 3))
record("c_corr_sibsp_parch", round(float(corr.loc["sibsp", "parch"]), 3))

# five findings -> cleaning to-do list for Task 09
age_missing = int(titanic["age"].isna().sum())
deck_missing = int(titanic["deck"].isna().sum())
emb_missing = int(titanic["embarked"].isna().sum())
fare_q1, fare_q3 = titanic["fare"].quantile(0.25), titanic["fare"].quantile(0.75)
fare_iqr = fare_q3 - fare_q1
fare_upper = fare_q3 + 1.5 * fare_iqr
fare_outliers = int((titanic["fare"] > fare_upper).sum())

todo = [
    ["1", f"age has {age_missing} missing values ({100*age_missing/len(titanic):.1f}%)",
     "Fill missing age with the median in Task 09 (robust to the skewed distribution)."],
    ["2", f"deck has {deck_missing} missing values ({100*deck_missing/len(titanic):.1f}%)",
     "Drop the deck column in Task 09 — too sparse to use."],
    ["3", f"embarked has {emb_missing} missing values",
     "Fill the two missing embarked values with the mode ('S') in Task 09."],
    ["4", f"{dups} duplicate rows found",
     "Remove duplicate rows before splitting in Task 09."],
    ["5", f"fare is right-skewed with {fare_outliers} outliers above the IQR upper fence (Rs-style long tail; Q3 + 1.5*IQR = {fare_upper:.2f})",
     "Cap fare outliers at the IQR bounds in Task 09, then build family_size and scale."],
]
print("\nCleaning to-do list:")
for row in todo:
    print(f"  {row[0]}. {row[1]} -> {row[2]}")
savetable("c_cleaning_todo", [["no", "finding", "action_for_task09"]] + todo)
record("c_fare_iqr_upper", round(float(fare_upper), 2))
record("c_fare_outliers", fare_outliers)

# %% [markdown]
# **Five findings → cleaning to-do list for Task 09:**
#
# 1. `age` is missing for a large share of passengers → fill with the median.
# 2. `deck` is missing for the large majority of rows → drop the column.
# 3. `embarked` has only a couple of missing values → fill with the mode.
# 4. Duplicate rows exist → remove them before the split.
# 5. `fare` is right-skewed with high outliers → detect with the IQR rule and cap them.
#
# The heatmap also shows that `pclass` and `fare` are negatively correlated (higher class number = cheaper ticket) and that `survived` correlates most with `pclass`/`fare` among numeric columns, while `sex` (categorical) carried the largest survival gap in part (b).

# %% ===== SUMMARY + ZIP =====
with open(OUT / "metrics.json", "w") as f:
    json.dump(METRICS, f, indent=2)

lines = ["# RESULTS — Lab Task 08: Exploratory Data Analysis of Tabular Data (Titanic)", ""]
for k, v in METRICS.items():
    lines.append(f"- **{k}**: {v}")
(OUT / "RESULTS.md").write_text("\n".join(lines) + "\n")

zip_path = ROOT / "Fall-23-BSCS-466_LabTask08_outputs.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted(OUT.rglob("*")):
        if p.is_file():
            z.write(p, p.relative_to(OUT))

print("RESULTS.md written")
print("ZIP:", zip_path)
print("files:", sorted(p.name for p in OUT.rglob("*") if p.is_file()))
