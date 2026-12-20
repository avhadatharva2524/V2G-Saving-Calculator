"""Unit tests for KPI calculation, CSV export, and Plotly chart builders."""

from __future__ import annotations

from datetime import date, datetime, time
import io

import pandas as pd
import pytest

from calculator import calculate_simulation_results
from charts import (
    create_dispatch_and_profit_chart,
    create_hourly_price_chart,
    create_soc_trajectory_chart,
)
from optimizer import optimize_v2g_schedule
from utils import (
    BatteryConfig,
    GERMANY_TZ,
    ValidationError,
    dataframe_to_csv_bytes,
)


def test_calculator_exact_two_hour_hand_verified_math() -> None:
    """Verify exact cost, revenue, net profit, weighted prices, and EFC on a 2-hour cycle."""
    config = BatteryConfig(
        capacity_kwh=50.0,
        charger_power_kw=10.0,
        charge_efficiency=0.90,
        discharge_efficiency=0.90,
        initial_soc_pct=50.0,
        min_soc_pct=20.0,
    )
    # Hour 0: Charge 10 kWh from grid at 0.05 EUR/kWh -> cost = 0.50 EUR, cell_in = 9.0 kWh
    # Hour 1: Sell 8.1 kWh to grid at 0.25 EUR/kWh -> revenue = 2.025 EUR, cell_out = 9.0 kWh
    timestamps = pd.date_range(
        start=datetime.combine(date(2026, 5, 1), time(0, 0), tzinfo=GERMANY_TZ),
        periods=2,
        freq="1h",
    )
    schedule_df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "hour_label": ["00:00", "01:00"],
            "price_eur_mwh": [50.0, 250.0],
            "price_eur_kwh": [0.05, 0.25],
            "price_ct_kwh": [5.0, 25.0],
            "action": ["Charge", "Discharge"],
            "charge_power_kw": [10.0, 0.0],
            "discharge_power_kw": [0.0, 8.1],
            "energy_charged_kwh": [10.0, 0.0],
            "energy_discharged_kwh": [0.0, 8.1],
            "battery_energy_in_kwh": [9.0, 0.0],
            "battery_energy_out_kwh": [0.0, 9.0],
            "soc_start_kwh": [25.0, 34.0],
            "soc_end_kwh": [34.0, 25.0],
            "soc_start_pct": [50.0, 68.0],
            "soc_end_pct": [68.0, 50.0],
        }
    )

    enriched_df, kpis = calculate_simulation_results(schedule_df, config)

    assert kpis.charging_cost_eur == pytest.approx(0.50)
    assert kpis.selling_revenue_eur == pytest.approx(2.025)
    assert kpis.net_profit_eur == pytest.approx(1.525)
    assert kpis.energy_charged_kwh == pytest.approx(10.0)
    assert kpis.energy_discharged_kwh == pytest.approx(8.1)
    assert kpis.avg_buy_price_eur_kwh == pytest.approx(0.05)
    assert kpis.avg_sell_price_eur_kwh == pytest.approx(0.25)
    # EFC = 0.5 * (9.0 + 9.0) / 50.0 = 0.18
    assert kpis.estimated_battery_cycles == pytest.approx(0.18)
    assert kpis.charging_hours == 1
    assert kpis.discharging_hours == 1
    assert kpis.idle_hours == 0
    assert enriched_df["cumulative_profit_eur"].iloc[-1] == pytest.approx(1.525)


def test_calculator_handles_zero_throughput_idle_day(
    default_battery_config: BatteryConfig,
) -> None:
    """Zero-division is avoided when no energy is charged or discharged."""
    timestamps = pd.date_range(
        start=datetime.combine(date(2026, 5, 1), time(0, 0), tzinfo=GERMANY_TZ),
        periods=3,
        freq="1h",
    )
    idle_df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "price_eur_mwh": [100.0, 100.0, 100.0],
            "price_eur_kwh": [0.10, 0.10, 0.10],
            "action": ["Idle", "Idle", "Idle"],
            "charge_power_kw": [0.0, 0.0, 0.0],
            "discharge_power_kw": [0.0, 0.0, 0.0],
            "energy_charged_kwh": [0.0, 0.0, 0.0],
            "energy_discharged_kwh": [0.0, 0.0, 0.0],
            "battery_energy_in_kwh": [0.0, 0.0, 0.0],
            "battery_energy_out_kwh": [0.0, 0.0, 0.0],
            "soc_start_kwh": [30.0, 30.0, 30.0],
            "soc_end_kwh": [30.0, 30.0, 30.0],
            "soc_start_pct": [50.0, 50.0, 50.0],
            "soc_end_pct": [50.0, 50.0, 50.0],
        }
    )
    _, kpis = calculate_simulation_results(idle_df, default_battery_config)

    assert kpis.net_profit_eur == 0.0
    assert kpis.avg_buy_price_eur_kwh == 0.0
    assert kpis.avg_sell_price_eur_kwh == 0.0
    assert kpis.estimated_battery_cycles == 0.0
    assert kpis.idle_hours == 3


def test_calculator_rejects_missing_columns(default_battery_config: BatteryConfig) -> None:
    """Missing schedule columns raise ValidationError."""
    bad_df = pd.DataFrame({"timestamp": [datetime.now(tz=GERMANY_TZ)]})
    with pytest.raises(ValidationError, match="missing required columns"):
        calculate_simulation_results(bad_df, default_battery_config)


def test_csv_export_and_plotly_charts_integration(
    sample_24h_price_df: pd.DataFrame,
    default_battery_config: BatteryConfig,
) -> None:
    """Verify end-to-end pipeline produces valid CSV bytes and interactive Plotly figures."""
    opt_res = optimize_v2g_schedule(sample_24h_price_df, default_battery_config)
    sim_df, kpis = calculate_simulation_results(opt_res.schedule_df, default_battery_config)

    csv_bytes = dataframe_to_csv_bytes(sim_df)
    parsed_csv = pd.read_csv(io.BytesIO(csv_bytes))
    assert len(parsed_csv) == 24
    assert "net_hourly_profit_eur" in parsed_csv.columns
    assert "soc_end_pct" in parsed_csv.columns

    price_fig = create_hourly_price_chart(sim_df, kpis)
    soc_fig = create_soc_trajectory_chart(sim_df, default_battery_config)
    dispatch_fig = create_dispatch_and_profit_chart(sim_df)

    assert len(price_fig.data) >= 3
    assert len(soc_fig.data) >= 2
    assert len(dispatch_fig.data) == 3
