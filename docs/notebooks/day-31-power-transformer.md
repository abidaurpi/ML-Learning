# day-31-power-transformer.ipynb

Explores transforming skewed numeric features (e.g., log/power transforms) and measuring impact on model accuracy.

## Concepts
- Skew reduction with `np.log1p`, `np.sqrt`, custom functions via `FunctionTransformer`.
- Evaluate transforms with cross-validation (`cross_val_score`) and compare accuracy.
- Visualize distribution changes (e.g., QQ plots).

## Example Pattern
```python
from sklearn.preprocessing import FunctionTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.compose import ColumnTransformer
import numpy as np

trf = ColumnTransformer([
    ('log', FunctionTransformer(np.log1p), ['Fare'])
], remainder='passthrough')
X_trans = trf.fit_transform(X)
acc = cross_val_score(LogisticRegression(), X_trans, y, scoring='accuracy', cv=10).mean()
print("Accuracy", acc)
```

## Tips
- Use `np.log1p` to safely handle zero values.
- Always validate with CV; transformations can overfit without proper evaluation.
