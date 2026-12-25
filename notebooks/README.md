# Notebooks

`01_original_exploration.ipynb` is the first, exploratory version of the project (EDA,
model comparison, SHAP). It is kept for reference; its
evaluation has the problems listed in `../docs/REVIEW.md`. The maintained pipeline is in
`../src/credit_risk/`.

`02_colab_run.ipynb` runs the maintained pipeline end to end on Colab: tests, training on the
real data, two experiments (a more mature split and a lender view without Lending Club's
grade / rate), calibration / stability / PSI / missing-value / SHAP analysis, batch scoring,
an API smoke test, and it writes the results into the README.
It carries an embedded copy of `src/`; rebuild it after changing the code, or set
`CODE_SOURCE = "github"` in its Settings cell.
