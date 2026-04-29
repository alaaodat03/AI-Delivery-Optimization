"""Tests for DataCleaner class."""

from src.data_cleaning import DataCleaner


def test_data_cleaning_run_creates_analytical_view():
    cleaner = DataCleaner()
    result = cleaner.run()
    assert "analytical_view" in result
    assert len(result["analytical_view"]) > 0
