# hurricane_lstm

## Quick‑start guide (VS Code + Jupyter notebooks)

1️⃣ **Create a Python environment**
```bash
python -m venv .venv
source .venv/bin/activate   # macOS / Linux
# or: .\\venv\\Scripts\\activate  # Windows PowerShell
pip install --upgrade pip
pip install -r requirements.txt
```
This installs the exact libraries used by the project (`numpy`, `pandas`, `torch`, `scikit-learn`, `matplotlib`, `geopy`, `pytest`).

2️⃣ **Open a notebook in VS Code**
- Install the *Python* and *Jupyter* extensions if you haven't already.
- Open either `notebooks/lstm_cell_cyclone_path_with_handler.ipynb` or `notebooks/cyclone_path_prediction.ipynb`.
- The interpreter selector (bottom‑left of VS Code) should automatically show the virtual‑env Python (`.venv`). If not, click it and choose the one under `.venv/bin/python`.

3️⃣ **Run the notebooks**
- All cells will now have access to the packages from `requirements.txt` as well as the `src` package (thanks to the docstring and re‑exports in `src/__init__.py`).
- The notebooks expect the CSV/XLSX files under the `data/` folder. If you don't have them, create a small dummy CSV with the required columns (`ID`, `DATETIME`, `LAT`, `LON`, plus the 55 predictor fields listed in `src.handler.fields`).

4️⃣ **Run the test suite**
```bash
pytest -q
```
All tests should pass, confirming that the helper functions (`split_data`, `Norm`, `get_model_data`) behave as expected.

---
Feel free to explore the code under `src/` or add new notebooks. The package exports the most‑used symbols so you can simply write:
```python
from src import split_data, Norm, get_model_data, fields
```
Happy hacking!
