"""Unit tests for the MILP V2G battery dispatch optimizer."""

from __future__ import annotations

from datetime import date, datetime, time

import numpy as np
import pandas as pd
import pytest

from optimizer import optimize_v2g_schedule
from utils import BatteryConfig, GERMANY_TZ, ValidationError


def test_optimizer_charges_low_and_discharges_high(
    sample_24h_price_df: pd.DataFrame,
    default_battery_config: BatteryConfig,
) -> None:
    """Optimizer buys during cheap troughs, sells during peaks, and respects all bounds."""
    result = optimize_v2g_schedule(sample_24h_price_df, default_battery_config)
    df = result.schedule_df

    assert result.status == "optimal"
    assert result.objective_value_eur > 5.0

    # Physical bounds check across every hour.
    assert (df["charge_power_kw"] >= 0.0).all()
    assert (df["discharge_power_kw"] >= 0.0).all()
    assert (df["charge_power_kw"] <= default_battery_config.charger_power_kw + 1e-6).all()
    assert (df["discharge_power_kw"] <= default_battery_config.charger_power_kw + 1e-6).all()
    assert (df["soc_end_kwh"] >= default_battery_config.min_soc_kwh - 1e-6).all()
    assert (df["soc_end_kwh"] <= default_battery_config.capacity_kwh + 1e-6).all()

    # Energy-neutral end-of-day SoC check.
    assert df["soc_end_kwh"].iloc[-1] >= default_battery_config.initial_soc_kwh - 1e-5

    # Verify the optimizer charges at full power during the cheapest solar trough
    # (12:00-14:00) and discharges at full power during the evening peak (18:00-20:00),
    # achieving a strictly profitable volume-weighted spread after efficiency losses.
    assert np.allclose(
        df.loc[12:14, "charge_power_kw"], default_battery_config.charger_power_kw
    )
    assert np.allclose(
        df.loc[18:20, "discharge_power_kw"], default_battery_config.charger_power_kw
    )

    avg_buy_mwh = float(
        np.average(df["price_eur_mwh"], weights=df["energy_charged_kwh"])
    )
    avg_sell_mwh = float(
        np.average(df["price_eur_mwh"], weights=df["energy_discharged_kwh"])
    )
    assert avg_buy_mwh < avg_sell_mwh * default_battery_config.round_trip_efficiency


def test_optimizer_stays_idle_when_spread_below_efficiency_losses(
    default_battery_config: BatteryConfig,
) -> None:
    """When price spread cannot overcome 81% round-trip efficiency, battery stays idle."""
    start_dt = datetime.combine(date(2026, 5, 16), time(0, 0), tzinfo=GERMANY_TZ)
    timestamps = pd.date_range(start=start_dt, periods=24, freq="1h")
    # 95 EUR/MWh trough vs 100 EUR/MWh peak -> 100 * 0.81 = 81 < 95 -> unprofitable!
    prices_mwh = np.where(np.arange(24) < 12, 95.0, 100.0)

    flat_ish_df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "price_eur_mwh": prices_mwh,
            "price_eur_kwh": prices_mwh / 1000.0,
            "price_ct_kwh": prices_mwh / 10.0,
        }
    )

    result = optimize_v2g_schedule(flat_ish_df, default_battery_config)
    df = result.schedule_df

    assert (df["action"] == "Idle").all()
    assert result.objective_value_eur == pytest.approx(0.0, abs=1e-6)


def test_optimizer_prevents_simultaneous_charge_discharge_at_negative_prices(
    default_battery_config: BatteryConfig,
) -> None:
    """During negative German solar spot prices, MILP prevents simultaneous import/export."""
    start_dt = datetime.combine(date(2026, 6, 21), time(0, 0), tzinfo=GERMANY_TZ)
    timestamps = pd.date_range(start=start_dt, periods=24, freq="1h")
    prices_mwh = np.full(24, 60.0, dtype=float)
    prices_mwh[11:16] = -85.0  # Deep negative solar PV prices
    prices_mwh[19:22] = 175.0

    neg_price_df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "price_eur_mwh": prices_mwh,
            "price_eur_kwh": prices_mwh / 1000.0,
            "price_ct_kwh": prices_mwh / 10.0,
        }
    )

    result = optimize_v2g_schedule(neg_price_df, default_battery_config)
    df = result.schedule_df

    # Mutual exclusivity: never charge and discharge in the same hour.
    simultaneous = (df["charge_power_kw"] > 0.0) & (df["discharge_power_kw"] > 0.0)
    assert not simultaneous.any()
    assert result.objective_value_eur > 0.0


def test_optimizer_without_final_soc_constraint_drains_to_min_soc(
    sample_24h_price_df: pd.DataFrame,
) -> None:
    """When enforce_final_soc is False, end-of-day SoC can drop down to min_soc_pct."""
    flexible_config = BatteryConfig(
        capacity_kwh=60.0,
        charger_power_kw=11.0,
        charge_efficiency=0.92,
        discharge_efficiency=0.92,
        initial_soc_pct=60.0,
        min_soc_pct=20.0,
        enforce_final_soc=False,
    )
    result = optimize_v2g_schedule(sample_24h_price_df, flexible_config)
    df = result.schedule_df

    assert df["soc_end_pct"].iloc[-1] == pytest.approx(20.0, abs=1e-3)


def test_optimizer_rejects_invalid_inputs(sample_24h_price_df: pd.DataFrame) -> None:
    """Invalid battery configurations or malformed DataFrames raise ValidationError."""
    bad_config = BatteryConfig(initial_soc_pct=15.0, min_soc_pct=25.0)
    with pytest.raises(ValidationError, match="Initial SoC"):
        optimize_v2g_schedule(sample_24h_price_df, bad_config)

    empty_df = sample_24h_price_df.iloc[0:0]
    with pytest.raises(ValidationError, match="cannot be empty"):
        optimize_v2g_schedule(empty_df, BatteryConfig())

    nan_df = sample_24h_price_df.copy()
    nan_df.loc[3, "price_eur_kwh"] = np.nan
    with pytest.raises(ValidationError, match="NaN"):
        optimize_v2g_schedule(nan_df, BatteryConfig())
