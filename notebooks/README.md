# Notebook execution order

Run from the project root with the project kernel selected in VS Code.

1. `00_extract_scope_split.ipynb`
2. `01_data_cleaning.ipynb`
3. `02_detailed_eda.ipynb`
4. `03_feature_engineering_encoding.ipynb`
5. `04_business_baselines.ipynb`
6. `05_linear_regression_regularization.ipynb`
7. `06_tree_based_regression.ipynb`
8. `07_hyperparameter_tuning.ipynb`
9. `08_explainability_error_analysis.ipynb`
10. `09_final_holdout.ipynb` — run only after development decisions are frozen.
11. `10_aws_export.ipynb` — dry-run by default.

Notebooks 00–08 must never read `data/processed/aa_dfw_model/holdout_untouched.csv`. Notebook 09 opens it exactly once for final evaluation.
