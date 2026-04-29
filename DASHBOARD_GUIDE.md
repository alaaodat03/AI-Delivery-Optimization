# Dashboard Guide

Two ways to consume the data this project produces:

1. **Streamlit dashboard** — already implemented at `dashboard/app.py`.
2. **Power BI / Tableau** — build your own off the CSVs in `data/exports/`.

---

## 1. Streamlit (zero-config)

```bash
streamlit run dashboard/app.py
```

Tabs:

| Tab | What you'll see |
| --- | --- |
| **Demand** | Daily orders per zone, average orders by hour-of-day. |
| **Heatmap** | Zone x hour and weekday x hour intensity heatmaps. |
| **Prediction vs Actual** | Model leaderboard, predicted vs actual time series, 24h forward forecast. |
| **Drivers** | Sortable scorecard, score-distribution histogram, top-10 KPI breakdown. |
| **Routes** | Greedy / 2-opt / Dijkstra distance comparison + saving %. |
| **Alerts & Automation** | Capacity alerts, recommended driver reassignments. |

The five KPI tiles at the top read from `kpi_summary.csv`.

---

## 2. Power BI / Tableau — recommended visuals

Drop these CSVs into your tool of choice and build the model as a small star
schema (fact + dim).

### Star schema

```
fact_orders          .---  dim_zone   (zone -> zone_lat, zone_lon)
fact_demand_hourly   .---  dim_driver (driver_id -> name, score, cluster)
```

### Suggested visuals

1. **KPI cards** — read from `kpi_summary.csv`:
   - Total Orders, Successful Orders, Success Rate %, Avg Delivery Min,
     Total Revenue, Active Drivers.

2. **Demand heatmap (Map visualization)**
   - Source: `heatmap_data.csv`
   - Lat: `lat`, Lng: `lng`, Bubble size: `intensity`
   - One bubble per zone, scaled by avg orders/hr.

3. **Hourly demand line chart**
   - Source: `hourly_demand_by_area.csv`
   - X-axis: `hour_bucket`, Y-axis: `orders`, Series/legend: `area`.
   - Add a slicer on `area` so the user can pick a zone.

4. **Predicted vs Actual line chart**
   - Source: `predictions_vs_actual.csv`
   - X-axis: `hour_bucket`, Y-axis: `orders` and `predicted_orders`.
   - Slicer on `zone`.

5. **24-hour forecast bar chart**
   - Source: `demand_forecast_24h.csv`
   - X-axis: `hour_bucket`, Y-axis: `predicted_orders`, color by `zone`.

6. **Driver leaderboard table**
   - Source: `driver_performance_summary.csv`
   - Columns: `rank`, `driver_id`, `vehicle_type`, `home_zone`,
     `total_orders`, `avg_delivery_min`, `success_rate`,
     `avg_customer_rating`, `performance_score`, `tier`, `cluster`.

7. **Driver cluster donut**
   - Source: `driver_performance_summary.csv`
   - Group by `cluster`, count drivers.

8. **Route savings bar chart**
   - Source: `route_optimization_summary.csv`
   - X-axis: `driver_id`, Y-axis: `baseline_km`, `greedy_km`, `two_opt_km`
     side-by-side.

9. **Active alerts table**
   - Source: `demand_alerts.csv`
   - Filter `alert_level in ('WARN', 'HIGH', 'CRITICAL')`.
   - Columns: `hour_bucket`, `zone`, `predicted_orders`, `zone_capacity`,
     `utilization`, `alert_level`.

10. **Anomaly timeline**
    - Source: `demand_anomalies.csv`
    - Scatter: `hour_bucket` x `z_score`, color by `anomaly_kind`.

### Power BI tips

- Set the **date hierarchy** on `hour_bucket` and use the hour level.
- Mark `zone` as a category in `dim_zone` and tie it to the maps.
- Use a **What-if parameter** on the alert utilization threshold so business
  users can re-tune it interactively.
