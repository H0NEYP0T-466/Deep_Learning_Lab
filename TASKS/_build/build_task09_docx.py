#!/usr/bin/env python3
"""Build Fall-23-BSCS-466_LabTask09.docx from the run outputs."""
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
K.header_footer(doc, "09", "Data Pre-processing: Cleaning, Encoding and Scaling")
K.cover(doc, "09", "Data Pre-processing: Cleaning, Encoding and Scaling")

K.heading(doc, "Objective")
K.para(doc, "Clean and prepare a dataset for a model without leaking test information.", align="justify")
K.para(doc, "**Scenario.** Continue with the Titanic data from Task 08. The museum's data scientist needs a clean, model-ready table to predict survival.", align="justify")
K.para(doc, "The notebook was executed end-to-end; the outputs quoted below were read from the run's outputs zip.", size=10, italic=True)

# ---------------------------------------------------------------- part a
K.heading(doc, "Part (a) — Remove duplicates, fill missing values, drop deck")
K.para(doc, "**Before vs after**", space_after=2)
K.csv_table(doc, TAB / "a_before_after.csv", font_size=9)
K.para(doc, f"The table had {M['a_rows_before']} rows × {M['a_cols_before']} columns, {M['a_duplicates_before']} duplicate rows and {M['a_missing_before']} missing cells (age {M['a_age_missing_before']}, deck {M['a_deck_missing_before']}, embarked {M['a_embarked_missing_before']}). After cleaning it has {M['a_rows_after']} rows × {M['a_cols_after']} columns, no duplicates and {M['a_missing_after']} missing values.", align="justify")
K.para(doc, "**Justification (one line per choice):**", space_after=2)
K.bullets(doc, [
    "**Remove duplicates:** identical rows add no new information and would let the same passenger appear in both train and test, inflating the score.",
    f"**Fill `age` with the median ({M['a_age_median_fill']}):** age is numeric and slightly skewed with outliers, so the median is a robust centre (the mean would be pulled by extreme ages).",
    f"**Fill `embarked` with the mode ({M['a_embarked_mode_fill']}):** it is categorical and only two values are missing, so the most frequent port is the natural replacement (`embark_town`, its text twin with the same two gaps, is filled the same way).",
    f"**Drop `deck`:** {M['a_deck_missing_before']} of {M['a_rows_before']} values are missing (~77%), so any fill would invent most of the column; dropping it avoids fabricating data.",
])
K.code_block(doc, '''df = titanic.drop_duplicates().copy()
df["age"] = df["age"].fillna(df["age"].median())
df["embarked"] = df["embarked"].fillna(df["embarked"].mode()[0])
df = df.drop(columns=["deck"])''')

# ---------------------------------------------------------------- part b
K.heading(doc, "Part (b) — Outlier detection in fare with the IQR method")
K.para(doc, "The IQR method flags values outside `[Q1 − 1.5·IQR, Q3 + 1.5·IQR]`. The bounds were computed on the cleaned `fare` column, the outliers were counted and the values were capped (clipped) to the bounds.", align="justify")
K.code_block(doc, '''q1, q3 = fare.quantile(0.25), fare.quantile(0.75)
iqr = q3 - q1
lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
df["fare"] = fare.clip(lower=lower, upper=upper)''')
K.para(doc, "**IQR calculation**", space_after=2)
K.csv_table(doc, TAB / "b_iqr.csv", font_size=9)
K.para(doc, f"Q1 = {M['b_q1']:.4f}, Q3 = {M['b_q3']:.4f}, IQR = {M['b_iqr']:.4f}; lower bound = {M['b_lower_bound']:.4f} (negative, so no low outliers) and upper bound = {M['b_upper_bound']:.4f}. There are **{M['b_outliers']} outliers** above the upper fence; capping reduced the maximum fare from Rs. {M['b_fare_max_before']:.2f} to Rs. {M['b_fare_max_after']:.2f} while keeping every row.", align="justify")
K.figure(doc, FIG / "b_fare_capping.png", "Figure 1 — Fare distribution before (left) and after (right) IQR capping; dashed line = upper bound.")

# ---------------------------------------------------------------- part c
K.heading(doc, "Part (c) — Feature engineering, one-hot encoding, split and scaling")
K.para(doc, f"`family_size = sibsp + parch + 1` was added (maximum family size in the cleaned data = {M['c_family_size_max']}). `sex` and `embarked` were one-hot encoded with `pd.get_dummies`, giving {M['c_features']} model features in total: `pclass, age, sibsp, parch, fare, family_size, sex_female, sex_male, embarked_C, embarked_Q, embarked_S`.", align="justify")
K.code_block(doc, '''df["family_size"] = df["sibsp"] + df["parch"] + 1
df_enc = pd.get_dummies(df, columns=["sex", "embarked"], dtype=int)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)   # fit on train only
X_test_scaled  = scaler.transform(X_test)        # transform test only''')
K.para(doc, "**Final train/test shapes**", space_after=2)
K.csv_table(doc, TAB / "c_final_shapes.csv", font_size=9)
K.para(doc, f"The 80/20 stratified split produced **X_train {M['c_train_shape']}** and **X_test {M['c_test_shape']}**. Stratification kept the survival rate almost identical in both sets ({M['c_train_survived_rate']:.4f} train vs {M['c_test_survived_rate']:.4f} test).", align="justify")
K.para(doc, "**Why the scaler is fitted on the training set only.** `StandardScaler` learns a mean and standard deviation from the data it sees. If it were fitted on the full dataset (or on train + test), the test set's statistics would influence the training features — a form of data leakage that makes the test score optimistic. Fitting on `X_train` only and calling `transform` on `X_test` keeps the test set truly unseen.", align="justify")

# ---------------------------------------------------------------- conclusion
K.heading(doc, "Conclusion")
K.para(doc, f"Cleaning removed {M['a_duplicates_removed']} duplicate rows, imputed age and embarked, and dropped the sparse deck column, leaving {M['a_rows_after']} complete rows. The IQR rule found {M['b_outliers']} fare outliers and capped them at Rs. {M['b_upper_bound']:.2f}. Feature engineering produced {M['c_features']} encoded features, split into X_train {M['c_train_shape']} and X_test {M['c_test_shape']} with the scaler fitted on the training set only to avoid leakage.", align="justify")

out_docx.parent.mkdir(parents=True, exist_ok=True)
doc.save(out_docx)
print("wrote", out_docx)
