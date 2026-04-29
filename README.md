# AI-Powered Delivery Optimization & Demand Prediction

End-to-end data-science project that simulates an Uber-Eats / Talabat-style
delivery platform, then predicts hourly order demand, optimizes multi-stop
delivery routes, scores drivers, and ships an interactive Streamlit
dashboard with smart alerting.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8-orange)
![XGBoost](https://img.shields.io/badge/XGBoost-3.2-darkgreen)
![Streamlit](https://img.shields.io/badge/Streamlit-1.56-red)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

---

## What's inside

| Module | What it does |
| --- | --- |
| **Data simulator** | 6 months of orders, drivers, restaurants, weather, with realistic peaks, weekend uplift, weather effects, Ramadan / public-holiday flags. |
| **Cleaning + feature engineering** | Outlier removal, lag features (1h, 2h, 24h, 168h), rolling means (3h, 24h, 168h), cyclical hour/weekday encodings. |
| **Demand prediction** | Linear Regression (baseline) vs Random Forest vs XGBoost on chronological 80/20 split. |
| **Route optimization** | FIFO baseline vs greedy nearest-neighbor vs 2-opt vs Dijkstra on a complete graph. Renders interactive Folium maps. |
| **Driver analytics** | Composite 0-100 performance score from 6 KPIs + K-Means clustering into Elite / Average / Struggling segments. |
| **Automation** | Capacity-utilization alerts, z-score anomaly detection, donor-to-receiver driver reassignment recommendations. |
| **Dashboard** | Streamlit app with KPIs, demand heatmaps, predicted-vs-actual, driver leaderboard, route savings, live alerts. |

---

## Architecture

```
data/raw  --simulator-->  data/raw/*.csv
                         |
                         v
                  data_cleaning.py   ----> data/processed/*.csv
                         |
        +----------------+-----------------+----------------+
        v                v                 v                v
   demand_model    route_optimizer   driver_analytics   automation
        |                |                 |                |
        +----------------+-----------------+----------------+
                         |
                         v
                  eda_report.py  ----> data/exports/*.csv  +  reports/figures/*
                         |
                         v
                  dashboard/app.py (Streamlit)
```

---

## Folder structure

```
AI-Delivery-Optimization/
|-- data/
|   |-- raw/           # simulated orders, drivers, restaurants, weather
|   |-- processed/     # cleaned + feature-engineered tables
|   `-- exports/       # BI-ready CSVs (star schema + spec-named exports)
|-- src/
|   |-- config.py
|   |-- data_simulator.py
|   |-- data_cleaning.py
|   |-- demand_model.py
|   |-- route_optimizer.py
|   |-- driver_analytics.py
|   |-- automation.py
|   `-- eda_report.py
|-- notebooks/         # 5 Jupyter notebooks, one per major module
|-- tests/             # pytest unit tests
|-- models/            # demand_model.joblib + demand_metrics.json
|-- reports/
|   |-- figures/       # PNG charts + Folium .html route maps
|   `-- alerts.log     # human-readable alert log
|-- dashboard/app.py   # Streamlit dashboard
|-- main.py            # entry point (alias for run_pipeline.py)
|-- run_pipeline.py    # full pipeline orchestrator
|-- requirements.txt
|-- README.md
|-- DASHBOARD_GUIDE.md
|-- CONTRIBUTING.md
`-- LICENSE
```

---

## Getting started

```bash
# 1. Install
python -m venv .venv
source .venv/bin/activate          # on Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Run the full pipeline (simulate -> clean -> train -> optimize -> alerts -> exports)
python main.py

# 3. Launch the dashboard
streamlit run dashboard/app.py

# 4. Run the unit tests
pytest tests/ -q
```

To skip the slow simulation step on subsequent runs:

```bash
python main.py --skip-simulation
```

---

## Sample results

### Demand prediction (chronological 80/20 split, 8 zones x 4,368 hours)

| Model | MAE | RMSE | MAPE | R² |
| --- | --- | --- | --- | --- |
| Linear Regression | 2.99 | 4.08 | 68.5% | 0.774 |
| Random Forest | 2.61 | 3.91 | 45.3% | 0.793 |
| **XGBoost (winner)** | **2.66** | **3.80** | 54.8% | **0.804** |

> XGBoost wins on R² and RMSE. With ~5 orders/zone-hour on average and Poisson noise, R² north of 0.80 is what the signal-to-noise ceiling allows here.

### Route optimization

| Strategy | Avg total km | Saving vs FIFO |
| --- | --- | --- |
| FIFO baseline | 100% | -- |
| Greedy nearest-neighbor | 57.1% | **+42.9%** |
| Greedy + 2-opt | 54.8% | **+45.2%** |
| Dijkstra (complete graph) | 57.1% | +42.9% |

### Driver clustering (K-Means, k=3)

- **Elite (45 drivers)** — 7,000+ orders, sub-17-min average delivery, 96% success.
- **Average (9 drivers)** — solid mid-tier performers.
- **Struggling (6 drivers)** — inactive or sparse-volume drivers.

### Automation

- 192 forecast cells over the next 24 hours
- 20 cells flagged for capacity reinforcement (5 CRITICAL, 15 HIGH)
- 102 historical demand anomalies (|z| >= 3.0) detected
- 30 driver-reassignment recommendations generated

---

## Key business insights

1. **Dinner peak (8 PM) drives ~3x the lunch peak in Ramadan months**, vs the usual breakfast/lunch/dinner triple-peak pattern.
2. **Rain bumps order volume by ~20%**, especially in residential zones.
3. **Friday-Saturday weekends** show 25-35% higher demand than mid-week.
4. **Downtown and University zones** generate ~3x the airport zone's volume per hour.
5. **2-opt squeezes another 2-3 percentage points** out of greedy routing on 10-stop tours, in a few milliseconds.

---

## Data dictionary (BI exports)

| File | Purpose |
| --- | --- |
| `fact_orders.csv` | One row per order, fully denormalized (zone, restaurant, driver, weather). |
| `fact_demand_hourly.csv` | One row per zone x hour with weather + lag features. |
| `dim_zone.csv` | Zone master with center lat/lng. |
| `dim_driver.csv` | Driver scorecard with cluster + tier. |
| `hourly_demand_by_area.csv` | Spec-named subset of `fact_demand_hourly`. |
| `predictions_vs_actual.csv` | Test-set predictions for the demand model. |
| `demand_forecast_24h.csv` | Forward 24-hour forecast per zone. |
| `demand_alerts.csv` | Capacity utilization + alert level per forecast cell. |
| `demand_anomalies.csv` | Historical hour-zone cells with |z| >= 3.0. |
| `driver_assignments.csv` | Recommended driver reassignments. |
| `route_optimization_summary.csv` | Per-driver km comparison across strategies. |
| `kpi_summary.csv` | One-row dashboard KPI snapshot. |
| `heatmap_data.csv` | Zone-centroid intensity for map visuals. |

---

## Future work

- Plug a real road-network graph (OSMnx) into the Dijkstra layer.
- Replace simulated weather with a live forecast API.
- Add a temporal-fusion / LightGBM ensemble for the demand model.
- Model probabilistic ETAs (quantile regression) for SLA monitoring.

---

## License

MIT — see [LICENSE](LICENSE).
