# day22-pandas-profiling.ipynb

Generates a data profiling report using `ydata_profiling`.

## Steps
```python
from ydata_profiling import ProfileReport
profile = ProfileReport(df)
profile.to_file("output.html")
```

## Notes
- Ensure `df` is a pandas DataFrame.
- The output HTML file can be opened locally for EDA.
- For large datasets, consider minimal mode or sampling.
