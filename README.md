# AMLB HW4

Tested on Apple Silicon with Python 3.12.2. From this directory, create a virtual environment and install the pinned numerical stack once.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
```

Place the course-supplied `data/` directory beside `make_vectors.py`. It must contain `companies.csv`, `manager_info.csv`, `holdings.csv` and `filings.csv`. Run the following offline. The script writes both output tables beside itself.

```sh
python make_vectors.py
```

To replay the historical comparisons and regenerate the same tables, run `python make_vectors.py --validate`. The four cutoffs share two outcome quarters and were used for model selection. The generator uses deterministic full SVD with canonical signs and has no random sampling step.

To check the outputs, place the official `check_tables.py` next to `data/` and run `python check_tables.py stocks.csv managers.csv`.
