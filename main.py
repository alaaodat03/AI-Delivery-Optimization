"""Top-level entry point. Thin wrapper around run_pipeline so users can do
either ``python main.py`` or ``python run_pipeline.py``."""
from run_pipeline import main

if __name__ == "__main__":
    main()
