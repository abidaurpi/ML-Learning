# Transformer and Encoder Usage

This project demonstrates common scikit-learn preprocessing components.

## ColumnTransformer
Combine heterogeneous preprocessing for columns.

Example (from `notebookfd1a321ee6.ipynb`):
```python
from sklearn.preprocessing import FunctionTransformer
from sklearn.compose import ColumnTransformer
trf = ColumnTransformer([
    ('log', FunctionTransformer(np.log1p), ['Fare'])
], remainder='passthrough')
X_trans = trf.fit_transform(X)
```

Example (from `col-transformer.ipynb`):
```python
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
transformer = ColumnTransformer(transformers=[
    ('tnf1', SimpleImputer(), ['fever']),
    ('tnf2', OrdinalEncoder(categories=[["Mild","Strong"]]), ['cough']),
    ('tnf3', OneHotEncoder(sparse=False, drop='first'), ['gender','city'])
], remainder='passthrough')
```

## OrdinalEncoder
Specify an order for categories.
```python
from sklearn.preprocessing import OrdinalEncoder
oe = OrdinalEncoder(categories=[["Poor","Average","Good"],["School","UG","PG"]])
X_tr = oe.fit_transform(X[["review","education"]])
```

## OneHotEncoder
Create binary indicators for categorical columns. Use `drop='first'` to avoid multicollinearity.
```python
ohe = OneHotEncoder(drop='first', sparse=False)
X_tr = ohe.fit_transform(X[['gender','city']])
```

## Power/Function Transforms
Notebook `day-31-power-transformer.ipynb` explores power/log transforms and model performance.
Use `FunctionTransformer` for custom elementwise transforms.

```python
from sklearn.preprocessing import FunctionTransformer
ft = FunctionTransformer(np.log1p)
X_log = ft.fit_transform(X[['Fare']])
```

## Profiling
From `day22-pandas-profiling.ipynb` using ydata-profiling:
```python
from ydata_profiling import ProfileReport
profile = ProfileReport(df)
profile.to_file("output.html")
```

## Tips
- Ensure transformers get proper column names and dtypes.
- Prefer `np.log1p` for non-negative skewed features.
- Set `remainder='passthrough'` to keep untransformed columns.
