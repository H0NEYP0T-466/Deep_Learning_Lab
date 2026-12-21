# %% [markdown]
# # Deep Learning Lab — Lab Task 09
# ## Data Pre-processing: Cleaning, Encoding and Scaling
#
# **Name:** Muhammad Fezan · **Roll No:** Fall-23-BSCS-466 · **Section:** L
# **Course:** Deep Learning Lab · **Instructor:** Miss Farwa
#
# **Objective:** Clean and prepare a dataset for a model without leaking test information.
#
# **Scenario:** Continue with the Titanic data from Task 08. The museum's data scientist needs a clean, model-ready table to predict survival.
#
# The last cell packs every figure, table and measured number into
# `Fall-23-BSCS-466_LabTask09_outputs.zip`.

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

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def _find_root():
    for cand in ("/kaggle/working", "/content"):
        if Path(cand).exists():
            return Path(cand)
    return Path.cwd()

ROOT = _find_root()
TASK = "LabTask09"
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
# ## Part (a) — Remove duplicates, fill missing values, drop deck
#
# **Justification (one line each):**
#
# - **Remove duplicates:** identical rows add no new information and would let the same passenger appear in both train and test, inflating the score.
# - **Fill `age` with the median:** age is numeric and slightly skewed with outliers, so the median is a robust centre (the mean would be pulled by extreme ages).
# - **Fill `embarked` with the mode:** embarked is categorical and only two values are missing, so the most frequent port is the natural replacement (`embark_town`, its text twin with the same two gaps, is filled the same way).
# - **Drop `deck`:** about 77% of its values are missing, so any fill would invent most of the column; dropping it avoids fabricating data.

# %% ===== PART (a) =====
try:
    titanic = sns.load_dataset("titanic")
except Exception as e:
    print("seaborn download failed, reading the GitHub CSV instead:", type(e).__name__)
    titanic = pd.read_csv("https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv")

print("BEFORE — shape:", titanic.shape)
print("BEFORE — missing values:")
print(titanic.isna().sum().to_string())
print("BEFORE — duplicate rows:", int(titanic.duplicated().sum()))

before_rows = [
    ["metric", "before"],
    ["rows", int(titanic.shape[0])],
    ["columns", int(titanic.shape[1])],
    ["duplicate_rows", int(titanic.duplicated().sum())],
    ["total_missing_cells", int(titanic.isna().sum().sum())],
    ["age_missing", int(titanic["age"].isna().sum())],
    ["embarked_missing", int(titanic["embarked"].isna().sum())],
    ["deck_missing", int(titanic["deck"].isna().sum())],
]
savetable("a_before", before_rows)
record("a_rows_before", int(titanic.shape[0]))
record("a_cols_before", int(titanic.shape[1]))
record("a_duplicates_before", int(titanic.duplicated().sum()))
record("a_missing_before", int(titanic.isna().sum().sum()))
record("a_age_missing_before", int(titanic["age"].isna().sum()))
record("a_embarked_missing_before", int(titanic["embarked"].isna().sum()))
record("a_deck_missing_before", int(titanic["deck"].isna().sum()))

# 1) remove duplicates
df = titanic.drop_duplicates().copy()
removed_dups = int(titanic.shape[0] - df.shape[0])

# 2) fill age with median
age_median = float(df["age"].median())
df["age"] = df["age"].fillna(age_median)

# 3) fill embarked with mode (and its text twin embark_town, same 2 missing rows)
embarked_mode = df["embarked"].mode()[0]
df["embarked"] = df["embarked"].fillna(embarked_mode)
df["embark_town"] = df["embark_town"].fillna(df["embark_town"].mode()[0])

# 4) drop deck
df = df.drop(columns=["deck"])

print("\nAFTER — shape:", df.shape)
print("duplicates removed:", removed_dups)
print("age median used:", round(age_median, 2), "| embarked mode used:", embarked_mode)
print("AFTER — remaining missing values:", int(df.isna().sum().sum()))

after_rows = [
    ["metric", "after"],
    ["rows", int(df.shape[0])],
    ["columns", int(df.shape[1])],
    ["duplicate_rows", int(df.duplicated().sum())],
    ["total_missing_cells", int(df.isna().sum().sum())],
    ["age_missing", int(df["age"].isna().sum())],
    ["embarked_missing", int(df["embarked"].isna().sum())],
    ["deck_present", "deck" in df.columns],
]
savetable("a_after", after_rows)
record("a_rows_after", int(df.shape[0]))
record("a_cols_after", int(df.shape[1]))
record("a_duplicates_removed", removed_dups)
record("a_age_median_fill", round(age_median, 2))
record("a_embarked_mode_fill", str(embarked_mode))
record("a_missing_after", int(df.isna().sum().sum()))

savetable("a_before_after", [
    ["metric", "before", "after"],
    ["rows", int(titanic.shape[0]), int(df.shape[0])],
    ["columns", int(titanic.shape[1]), int(df.shape[1])],
    ["duplicate_rows", int(titanic.duplicated().sum()), 0],
    ["missing_cells", int(titanic.isna().sum().sum()), 0],
    ["age_missing", int(titanic["age"].isna().sum()), 0],
    ["embarked_missing", int(titanic["embarked"].isna().sum()), 0],
    ["deck_column", "present (688 missing)", "dropped"],
])

# %% [markdown]
# After cleaning, the table has no duplicates and no missing values, and the sparse `deck` column is gone.

# %% [markdown]
# ## Part (b) — Outlier detection in fare with the IQR method
#
# The IQR method flags values outside `[Q1 − 1.5·IQR, Q3 + 1.5·IQR]`. The bounds are computed on the cleaned `fare` column, the number of outliers is reported, and the values are capped (clipped) to the bounds.

# %% ===== PART (b) =====
fare = df["fare"].astype(float)
q1 = float(fare.quantile(0.25))
q3 = float(fare.quantile(0.75))
iqr = q3 - q1
lower = q1 - 1.5 * iqr
upper = q3 + 1.5 * iqr
outliers = fare[(fare < lower) | (fare > upper)]
n_outliers = int(outliers.shape[0])
print(f"Q1 = {q1:.4f}")
print(f"Q3 = {q3:.4f}")
print(f"IQR = {iqr:.4f}")
print(f"lower bound = Q1 - 1.5*IQR = {lower:.4f}")
print(f"upper bound = Q3 + 1.5*IQR = {upper:.4f}")
print(f"number of outliers = {n_outliers} (below lower: {int((fare < lower).sum())}, above upper: {int((fare > upper).sum())})")

fare_capped = fare.clip(lower=lower, upper=upper)
df["fare"] = fare_capped
print(f"fare before capping: min = {fare.min():.2f}, max = {fare.max():.2f}")
print(f"fare after capping : min = {df['fare'].min():.2f}, max = {df['fare'].max():.2f}")

record("b_q1", round(q1, 4))
record("b_q3", round(q3, 4))
record("b_iqr", round(iqr, 4))
record("b_lower_bound", round(lower, 4))
record("b_upper_bound", round(upper, 4))
record("b_outliers", n_outliers)
record("b_fare_max_before", round(float(fare.max()), 2))
record("b_fare_max_after", round(float(df["fare"].max()), 2))

savetable("b_iqr", [
    ["statistic", "value"],
    ["Q1", round(q1, 4)],
    ["Q3", round(q3, 4)],
    ["IQR", round(iqr, 4)],
    ["lower_bound (Q1 - 1.5*IQR)", round(lower, 4)],
    ["upper_bound (Q3 + 1.5*IQR)", round(upper, 4)],
    ["outliers (before capping)", n_outliers],
    ["fare max before", round(float(fare.max()), 2)],
    ["fare max after capping", round(float(df["fare"].max()), 2)],
])

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
axes[0].hist(fare, bins=30, color="tab:orange", edgecolor="k")
axes[0].axvline(upper, color="red", linestyle="--", label=f"upper bound {upper:.2f}")
axes[0].set_title("Fare before capping"); axes[0].set_xlabel("fare"); axes[0].legend()
axes[1].hist(df["fare"], bins=30, color="tab:green", edgecolor="k")
axes[1].set_title("Fare after IQR capping"); axes[1].set_xlabel("fare")
savefig(fig, "b_fare_capping")

# %% [markdown]
# The IQR rule flags the long right tail of expensive tickets. Because the lower bound is negative, only the upper tail is capped; the capped column keeps every passenger but limits extreme fares to the upper fence.

# %% [markdown]
# ## Part (c) — Feature engineering, one-hot encoding, split and scaling
#
# `family_size = sibsp + parch + 1` counts the passenger plus siblings/spouses and parents/children. `sex` and `embarked` are one-hot encoded with `pd.get_dummies`. The data is split 80/20 with `stratify=y`, and `StandardScaler` is fitted on the training set only, then applied to the test set.

# %% ===== PART (c) =====
df["family_size"] = df["sibsp"] + df["parch"] + 1
df_enc = pd.get_dummies(df, columns=["sex", "embarked"], dtype=int)
print("columns after one-hot encoding:", df_enc.columns.tolist())

feature_cols = ["pclass", "age", "sibsp", "parch", "fare", "family_size",
                "sex_female", "sex_male", "embarked_C", "embarked_Q", "embarked_S"]
X = df_enc[feature_cols]
y = df_enc["survived"].astype(int)
print("X shape:", X.shape, "| y shape:", y.shape)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y
)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)   # fitted on the training set only
X_test_scaled = scaler.transform(X_test)         # test set is only transformed

print("X_train:", X_train_scaled.shape, "| X_test:", X_test_scaled.shape)
print("train survived rate:", round(float(y_train.mean()), 4), "| test survived rate:", round(float(y_test.mean()), 4))
print("train mean after scaling (first 4 features):", np.round(X_train_scaled.mean(axis=0)[:4], 4))
print("test mean after scaling  (first 4 features):", np.round(X_test_scaled.mean(axis=0)[:4], 4))

record("c_train_shape", str(X_train_scaled.shape))
record("c_test_shape", str(X_test_scaled.shape))
record("c_features", len(feature_cols))
record("c_train_survived_rate", round(float(y_train.mean()), 4))
record("c_test_survived_rate", round(float(y_test.mean()), 4))
record("c_family_size_max", int(df["family_size"].max()))

savetable("c_final_shapes", [
    ["split", "rows", "columns"],
    ["X_train", int(X_train_scaled.shape[0]), int(X_train_scaled.shape[1])],
    ["X_test", int(X_test_scaled.shape[0]), int(X_test_scaled.shape[1])],
])
savetable("c_feature_columns", [["feature"]] + [[f] for f in feature_cols])

clean_out = df_enc[["survived"] + feature_cols].copy()
clean_out.to_csv(TAB / "c_clean_dataset.csv", index=False)
print("saved cleaned dataset:", clean_out.shape)

# %% [markdown]
# **Why the scaler is fitted on the training set only.** `StandardScaler` learns a mean and standard deviation from the data it sees. If it were fitted on the full dataset (or on train + test), the test set's statistics would influence the training features — a form of data leakage that makes the test score optimistic. Fitting on `X_train` only and calling `transform` on `X_test` keeps the test set truly unseen.

# %% ===== SUMMARY + ZIP =====
with open(OUT / "metrics.json", "w") as f:
    json.dump(METRICS, f, indent=2)

lines = ["# RESULTS — Lab Task 09: Data Pre-processing (Titanic)", ""]
for k, v in METRICS.items():
    lines.append(f"- **{k}**: {v}")
(OUT / "RESULTS.md").write_text("\n".join(lines) + "\n")

zip_path = ROOT / "Fall-23-BSCS-466_LabTask09_outputs.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted(OUT.rglob("*")):
        if p.is_file():
            z.write(p, p.relative_to(OUT))

print("RESULTS.md written")
print("ZIP:", zip_path)
print("files:", sorted(p.name for p in OUT.rglob("*") if p.is_file()))
