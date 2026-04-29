"""Route optimizer unit tests."""

from src.route_optimizer import build_distance_matrix, greedy_route, haversine_distance, total_route_distance, two_opt


def test_haversine_zero_distance() -> None:
    assert haversine_distance(31.95, 35.93, 31.95, 35.93) == 0


def test_distance_matrix_shape() -> None:
    points = [(31.95, 35.93), (31.96, 35.94), (31.97, 35.95)]
    matrix = build_distance_matrix(points)
    assert matrix.shape == (3, 3)


def test_two_opt_improves_or_equal() -> None:
    points = [(31.95, 35.93), (31.97, 35.95), (31.96, 35.90), (31.94, 35.91)]
    route = greedy_route(0, points)
    improved = two_opt(route, points)
    assert total_route_distance(improved, points) <= total_route_distance(route, points)
