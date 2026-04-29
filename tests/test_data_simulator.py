"""Data simulator tests."""

from src.data_simulator import DeliveryDataSimulator


def test_simulator_shapes() -> None:
    sim = DeliveryDataSimulator(seed=42)
    out = sim.run(target_orders=3000)
    assert len(out.restaurants) == 500
    assert len(out.drivers) == 200
    assert len(out.orders) > 1000
    assert {"order_id", "order_status", "distance_km"}.issubset(out.orders.columns)
