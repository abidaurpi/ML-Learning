# apply_transform(transform)

Defined in: notebook `notebookfd1a321ee6.ipynb`

## Summary
Evaluates a given 1-D transform function on the `Fare` feature in a Titanic-like dataset using `ColumnTransformer`, trains a `LogisticRegression`, reports cross-validated accuracy, and plots QQ-plots before/after transform.

## Signature
```
apply_transform(transform: Callable[[ndarray], ndarray]) -> None
```

- **transform**: a vectorized function (e.g., `np.log1p`, `np.sqrt`, `np.sin`) applied to the `Fare` column.

## Behavior
- Splits features `X=df.iloc[:,1:3]` and label `y=df.iloc[:,0]`.
- Builds `ColumnTransformer([('log', FunctionTransformer(transform), ['Fare'])], remainder='passthrough')`.
- Transforms `X`, evaluates `LogisticRegression` with `cross_val_score(..., cv=10)`, prints mean accuracy.
- Plots normal probability plots for `Fare` before and after transformation.

## Requirements
- Assumes a `df` DataFrame in scope with columns `['Survived','Fare', ...]` aligned to Titanic schema.
- Requires: `numpy`, `scipy.stats as stats`, `matplotlib.pyplot as plt`, `sklearn.compose.ColumnTransformer`, `sklearn.preprocessing.FunctionTransformer`, `sklearn.linear_model.LogisticRegression`, `sklearn.model_selection.cross_val_score`.

## Example
```python
# Given df with Titanic-like schema
from sklearn.preprocessing import FunctionTransformer
import numpy as np
apply_transform(np.log1p)
```

## Notes
- Ensure `transform` handles non-positive inputs when necessary (e.g., use `np.log1p` instead of `np.log`).
- Model settings (regularization, CV folds) can be parameterized by adapting the notebook cell.
