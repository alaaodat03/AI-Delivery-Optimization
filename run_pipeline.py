"""Pipeline orchestrator."""

from __future__ import annotations

import argparse
import logging
import logging.config
import time

from src import automation, data_cleaning, data_simulator, demand_model, driver_analytics, eda_report, feature_engineering, route_optimizer
from src.config import LOGGING_CONFIG

logging.config.dictConfig(LOGGING_CONFIG)
LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run full AI delivery pipeline.")
    parser.add_argument("--skip-data-gen", action="store_true", help="Skip synthetic data generation step.")
    parser.add_argument("--quick-mode", action="store_true", help="Generate smaller sample for faster iteration.")
    parser.add_argument("--verbose", action="store_true", help="Enable debug-style logs.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    target_orders = 12_000 if args.quick_mode else 50_000
    started = time.perf_counter()

    LOGGER.info("Starting AI Delivery Pipeline...")
    if not args.skip_data_gen:
        LOGGER.info("Generating synthetic data...")
        data_simulator.run_and_save(target_orders=target_orders)
    else:
        LOGGER.info("Skipping data generation, reusing existing raw data.")

    LOGGER.info("Cleaning data...")
    data_cleaning.main()
    LOGGER.info("Engineering features...")
    feature_engineering.main()
    LOGGER.info("Generating EDA report...")
    eda_report.main()
    LOGGER.info("Training demand prediction model...")
    demand_model.main()
    LOGGER.info("Running route optimization...")
    route_optimizer.main()
    LOGGER.info("Analyzing driver performance...")
    driver_analytics.main()
    LOGGER.info("Setting up automation...")
    automation.main()

    elapsed = time.perf_counter() - started
    LOGGER.info("Pipeline completed in %.2f seconds.", elapsed)


if __name__ == "__main__":
    main()
