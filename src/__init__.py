"""
Top‑level package for the *hurricane_lstm* project.

Exports most‑used symbols so notebooks can simply do:
```python
from src import split_data, Norm, get_model_data, fields
```
"""

# Re‑export public API
from .handler import split_data, Norm, get_model_data, fields
