from ev_charging.simulation.models import ChargePoint, Station, Vehicle


def test_station_n_charge_points():
    station = Station(
        charge_points=[ChargePoint(id=0, max_power_kw=22.0), ChargePoint(id=1, max_power_kw=22.0)],
        total_power_budget_kw=30.0,
    )
    assert station.n_charge_points == 2


def test_vehicle_soc_current_initializes_to_soc_initial():
    vehicle = Vehicle(
        id=0,
        arrival_step=0,
        departure_step=10,
        soc_initial=0.2,
        soc_target=0.8,
        battery_capacity_kwh=60.0,
    )
    assert vehicle.soc_current == 0.2
