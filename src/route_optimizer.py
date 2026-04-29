"""Route optimization algorithms and reporting."""

from __future__ import annotations

import logging
import logging.config
import math
import time
from typing import Any

import folium
import networkx as nx
import numpy as np
import pandas as pd

from src.config import DATA_PATHS, FIGURES_DIR, LOGGING_CONFIG

logging.config.dictConfig(LOGGING_CONFIG)
LOGGER = logging.getLogger(__name__)


def haversine_distance(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """Compute distance in kilometers."""
    radius = 6371.0
    lat1, lng1, lat2, lng2 = map(math.radians, [lat1, lng1, lat2, lng2])
    dlat = lat2 - lat1
    dlng = lng2 - lng1
    a = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlng / 2) ** 2
    return 2 * radius * math.asin(math.sqrt(a))


def build_distance_matrix(points: list[tuple[float, float]]) -> np.ndarray:
    """Build pairwise distance matrix for points."""
    n_points = len(points)
    matrix = np.zeros((n_points, n_points))
    for i in range(n_points):
        for j in range(n_points):
            if i != j:
                matrix[i, j] = haversine_distance(*points[i], *points[j])
    return matrix


def total_route_distance(route: list[int], points: list[tuple[float, float]]) -> float:
    """Calculate total route distance for an index route."""
    if len(route) < 2:
        return 0.0
    return float(sum(haversine_distance(*points[route[i]], *points[route[i + 1]]) for i in range(len(route) - 1)))


def dijkstra_route(graph: nx.Graph, start: int, end: int) -> list[int]:
    """Find shortest path using Dijkstra algorithm."""
    return nx.dijkstra_path(graph, source=start, target=end, weight="weight")


def greedy_route(start: int, points: list[tuple[float, float]]) -> list[int]:
    """Build route via nearest-neighbor heuristic."""
    unvisited = set(range(len(points)))
    route = [start]
    unvisited.remove(start)
    while unvisited:
        current = route[-1]
        next_node = min(unvisited, key=lambda node: haversine_distance(*points[current], *points[node]))
        route.append(next_node)
        unvisited.remove(next_node)
    return route


def two_opt(route: list[int], points: list[tuple[float, float]]) -> list[int]:
    """Improve route through iterative edge swaps."""
    best = route.copy()
    improved = True
    while improved:
        improved = False
        for i in range(1, len(best) - 2):
            for j in range(i + 1, len(best) - 1):
                candidate = best[:i] + best[i : j + 1][::-1] + best[j + 1 :]
                if total_route_distance(candidate, points) < total_route_distance(best, points):
                    best = candidate
                    improved = True
    return best


def assign_driver(order: pd.Series, available_drivers: pd.DataFrame) -> str | None:
    """Assign driver based on distance, rating, and current load."""
    if available_drivers.empty:
        return None
    drivers = available_drivers.copy()
    drivers["distance_score"] = drivers.apply(
        lambda row: haversine_distance(
            order["pickup_lat"], order["pickup_lng"], row["last_lat"], row["last_lng"]
        ),
        axis=1,
    )
    drivers["load_score"] = drivers["current_load"] / drivers["current_load"].max().clip(lower=1)
    drivers["composite_score"] = (
        (1 / (drivers["distance_score"] + 0.1)) * 0.45
        + drivers["rating"] * 0.35
        + (1 - drivers["load_score"]) * 0.20
    )
    return str(drivers.sort_values("composite_score", ascending=False).iloc[0]["driver_id"])


def compare_algorithms(points: list[tuple[float, float]]) -> pd.DataFrame:
    """Run and compare greedy and 2-opt route variants."""
    rows: list[dict[str, Any]] = []

    t0 = time.perf_counter()
    greedy = greedy_route(0, points)
    greedy_distance = total_route_distance(greedy, points)
    rows.append({"algorithm": "greedy", "distance_km": greedy_distance, "runtime_ms": (time.perf_counter() - t0) * 1000})

    t1 = time.perf_counter()
    improved = two_opt(greedy, points)
    improved_distance = total_route_distance(improved, points)
    rows.append({"algorithm": "two_opt", "distance_km": improved_distance, "runtime_ms": (time.perf_counter() - t1) * 1000})

    graph = nx.Graph()
    for i in range(len(points)):
        graph.add_node(i)
    for i in range(len(points)):
        for j in range(i + 1, len(points)):
            graph.add_edge(i, j, weight=haversine_distance(*points[i], *points[j]))

    t2 = time.perf_counter()
    dijkstra_path = dijkstra_route(graph, 0, len(points) - 1)
    dijkstra_distance = total_route_distance(dijkstra_path, points)
    rows.append(
        {"algorithm": "dijkstra_path", "distance_km": dijkstra_distance, "runtime_ms": (time.perf_counter() - t2) * 1000}
    )
    return pd.DataFrame(rows)


def render_map(points: list[tuple[float, float]], route: list[int], out_file: str) -> None:
    fmap = folium.Map(location=points[0], zoom_start=12)
    ordered_points = [points[idx] for idx in route]
    folium.PolyLine(ordered_points, color="#1f77b4", weight=4).add_to(fmap)
    for idx, pt in enumerate(ordered_points):
        folium.Marker(pt, popup=f"Stop {idx + 1}").add_to(fmap)
    fmap.save(str(FIGURES_DIR / out_file))


def main() -> None:
    orders = pd.read_csv(DATA_PATHS["processed"] / "orders_clean.csv")
    sample = orders.head(10)
    points = list(zip(sample["pickup_lat"], sample["pickup_lng"]))
    summary = compare_algorithms(points)
    DATA_PATHS["exports"].mkdir(parents=True, exist_ok=True)
    summary.to_csv(DATA_PATHS["exports"] / "route_optimization_summary.csv", index=False)
    greedy = greedy_route(0, points)
    render_map(points, greedy, "route_optimization_map.html")
    LOGGER.info("Route optimization completed.")


if __name__ == "__main__":
    main()
