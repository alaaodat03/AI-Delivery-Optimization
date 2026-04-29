# Contributing

Thanks for your interest in this project!

## Getting set up

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install pytest
```

## Running things

```bash
python main.py              # full pipeline
python main.py --skip-simulation
streamlit run dashboard/app.py
pytest tests/ -q
```

## Code style

- Python 3.11+, PEP-8.
- One module per pipeline stage in `src/`.
- Docstring at the top of every module explaining what it does.
- Type hints on public functions where it adds clarity.

## Adding a new pipeline stage

1. Create `src/<your_module>.py` with a `main()` entry point.
2. Add a step in `run_pipeline.py` and a notebook under `notebooks/`.
3. Add unit tests under `tests/test_<your_module>.py`.
4. Document any new artifacts in the README's data-dictionary table.

## Pull-request checklist

- [ ] `pytest tests/ -q` passes locally.
- [ ] `python main.py` runs end-to-end without errors.
- [ ] New CSV exports are listed in the README data dictionary.
- [ ] If you changed model features, the demand R² is still >= 0.80.
