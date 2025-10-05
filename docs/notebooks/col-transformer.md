# col-transformer.ipynb

Demonstrates imputation, ordinal encoding, one-hot encoding, and assembling them with `ColumnTransformer`.

## Key Steps
- Load dataset with columns like `age`, `gender`, `fever`, `cough`, `city`, `has_covid`.
- Preprocessing:
  - `SimpleImputer()` for `fever`
  - `OrdinalEncoder(categories=[["Mild","Strong"]])` for `cough`
  - `OneHotEncoder(drop='first', sparse=False)` for `gender`, `city`
- Assemble with `ColumnTransformer(..., remainder='passthrough')`.

## Example Snippet
```python
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from sklearn.compose import ColumnTransformer

transformer = ColumnTransformer(transformers=[
    ('tnf1', SimpleImputer(), ['fever']),
    ('tnf2', OrdinalEncoder(categories=[["Mild","Strong"]]), ['cough']),
    ('tnf3', OneHotEncoder(sparse=False, drop='first'), ['gender','city'])
], remainder='passthrough')

X_tr = transformer.fit_transform(X)
```

## Usage Notes
- Keep category order explicit for ordinal features.
- Ensure `sparse=False` when downstream models expect dense arrays.
- Use train/test splits to avoid leakage.
