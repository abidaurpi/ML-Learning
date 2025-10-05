# ordinal-encoding.ipynb

Shows how to encode categorical variables with an explicit order using `OrdinalEncoder`.

## Example
```python
from sklearn.preprocessing import OrdinalEncoder

# Define category order per column
oe = OrdinalEncoder(categories=[["Poor","Average","Good"],["School","UG","PG"]])
X_enc = oe.fit_transform(X[["review","education"]])
```

## Notes
- Category lists must include all possible values; unseen values at transform time will error by default.
- Consider `handle_unknown` and `unknown_value` if productionizing.
