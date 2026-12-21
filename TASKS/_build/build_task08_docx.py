#!/usr/bin/env python3
"""Build Fall-23-BSCS-466_LabTask08.docx from the run outputs."""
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
K.header_footer(doc, "08", "Exploratory Data Analysis of Tabular Data")
K.cover(doc, "08", "Exploratory Data Analysis of Tabular Data")

K.heading(doc, "Objective")
K.para(doc, "Explore a real dataset and turn what you find into a cleaning plan.", align="justify")
K.para(doc, "**Scenario.** A travel museum is preparing an exhibit on the Titanic and wants to know who survived and why. The data is loaded with `sns.load_dataset('titanic')` and explored before any modelling.", align="justify")
K.para(doc, "The notebook was executed end-to-end; the outputs quoted below were read from the run's outputs zip.", size=10, italic=True)

# ---------------------------------------------------------------- part a
K.heading(doc, "Part (a) — First look at the data")
K.para(doc, f"The Titanic table has **{M['a_rows']} rows and {M['a_cols']} columns**. `info()` shows a mix of numeric and categorical/object columns, `describe()` summarises the numeric ones, and the missing-value scan found {M['a_total_missing_cells']} missing cells spread over {M['a_missing_columns']} columns. There are **{M['a_duplicate_rows']} duplicate rows**.", align="justify")
K.para(doc, "**Missing values per column**", space_after=2)
K.csv_table(doc, TAB / "a_missing_values.csv", font_size=9)
K.para(doc, "**`describe()` — numeric columns**", space_after=2)
K.csv_table(doc, TAB / "a_describe.csv", font_size=7.5)
K.para(doc, f"Observation: `age` is missing for 177 passengers (19.87%), `deck` for 688 (77.22%), `embarked`/`embark_town` for 2 each. `fare` ranges from 0 to {M['b_fare_max']} with mean {M['b_fare_mean']} and median {M['b_fare_median']}, a clear right skew. Duplicate rows ({M['a_duplicate_rows']}) must be handled before modelling.", align="justify")

# ---------------------------------------------------------------- part b
K.heading(doc, "Part (b) — Univariate and bivariate analysis")
K.para(doc, "**Histograms of age and fare**", space_after=2)
K.figure(doc, FIG / "b_age_fare_hist.png", "Figure 1 — Age and fare distributions.")
K.para(doc, f"Observation: age is roughly bell-shaped around a mean of {M['b_age_mean']} (median {M['b_age_median']}); fare is heavily right-skewed — most passengers paid a small amount and a few paid up to {M['b_fare_max']}.", align="justify")
K.para(doc, "**Count plots of class and sex**", space_after=2)
K.figure(doc, FIG / "b_class_sex_count.png", "Figure 2 — Passenger counts by class and by sex.")
K.para(doc, "Observation: third class holds the largest group of passengers and there are more males than females on board.", align="justify")
K.para(doc, "**Survival rate by sex**", space_after=2)
K.csv_table(doc, TAB / "b_survival_by_sex.csv", font_size=9)
K.para(doc, "**Survival rate by class**", space_after=2)
K.csv_table(doc, TAB / "b_survival_by_class.csv", font_size=9)
K.figure(doc, FIG / "b_survival_rates.png", "Figure 3 — Survival rate by sex (left) and by passenger class (right).")
K.para(doc, f"Observation: females survived at **{M['b_survival_rate_female']:.1%}** versus **{M['b_survival_rate_male']:.1%}** for males, and 1st-class passengers survived at **{M['b_survival_rate_class_First']:.1%}** versus **{M['b_survival_rate_class_Second']:.1%}** (2nd) and **{M['b_survival_rate_class_Third']:.1%}** (3rd). Sex and class are the two strongest survival signals in the data.", align="justify")

# ---------------------------------------------------------------- part c
K.heading(doc, "Part (c) — Correlation heatmap and five cleaning to-dos")
K.figure(doc, FIG / "c_correlation_heatmap.png", "Figure 4 — Correlation heatmap of the numeric columns.", width_in=5.8)
K.para(doc, f"Observation: `pclass` has the strongest correlation with `survived` ({M['c_corr_pclass_survived']}), followed by `fare` ({M['c_corr_fare_survived']:+.3f}); `age` is weakly correlated ({M['c_corr_age_survived']:+.3f}). `pclass` and `fare` move together negatively, and `sibsp`/`parch` are positively correlated ({M['c_corr_sibsp_parch']:+.3f}), which motivates the combined `family_size` feature in Task 09.", align="justify")
K.para(doc, "**Five findings — cleaning to-do list for Task 09**", space_after=2)
K.csv_table(doc, TAB / "c_cleaning_todo.csv", font_size=8.5)
K.para(doc, "The to-do list drives the next task: remove duplicates, fill missing age with the median and embarked with the mode, drop deck, and cap the fare outliers using the IQR bounds before encoding and scaling.", align="justify")

# ---------------------------------------------------------------- conclusion
K.heading(doc, "Conclusion")
K.para(doc, f"Exploration of the {M['a_rows']}×{M['a_cols']} Titanic table found {M['a_duplicate_rows']} duplicates, missing values in {M['a_missing_columns']} columns (age, deck, embarked, embark_town) and a right-skewed fare distribution with {M['c_fare_outliers']} IQR outliers. Survival was strongly associated with sex ({M['b_survival_rate_female']:.1%} female vs {M['b_survival_rate_male']:.1%} male) and class ({M['b_survival_rate_class_First']:.1%} 1st vs {M['b_survival_rate_class_Third']:.1%} 3rd), giving the cleaning plan for Task 09.", align="justify")

out_docx.parent.mkdir(parents=True, exist_ok=True)
doc.save(out_docx)
print("wrote", out_docx)
