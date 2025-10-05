# notebookfd1a321ee6.ipynb

Titanic-style feature engineering and transform evaluation.

## Public Function
See `../api/apply_transform.md`.

## Other Components
- `ColumnTransformer` usage for applying a function to `Fare` and passing through other columns.
- Logistic regression evaluation with `cross_val_score`.
- QQ plots before/after transformation to inspect normality.

## Example
```python
apply_transform(np.log1p)
```
