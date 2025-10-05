# Usage

This repository contains instructional notebooks. The docs summarize key APIs used.

## Quick Start
- Browse notebook docs in `docs/notebooks/` to understand each workflow.
- Refer to `docs/api/` for callable utilities and transformer patterns.

## Reproducing Examples
- Open the notebooks in Jupyter/Kaggle.
- Ensure required packages: pandas, numpy, scikit-learn, matplotlib, scipy, ydata-profiling.
- For `apply_transform`, ensure a Titanic-like `df` with `Fare` and target column.

## Common Patterns
- Use `ColumnTransformer` to combine imputers, encoders, and custom transforms.
- Prefer `OrdinalEncoder` for ordinal categories and `OneHotEncoder` for nominal categories.
- Validate transformations with cross-validation.
