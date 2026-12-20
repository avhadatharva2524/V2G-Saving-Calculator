"""Financial cashflow and battery lifecycle KPI calculations for V2G simulations.

Enriches the hourly dispatch schedule produced by ``optimizer.py`` with hourly
costs, revenues, and cumulative profit, and aggregates portfolio-grade KPIs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from utils import (
    BatteryConfig,
    KPIMetrics,
    ValidationError,
    get_logger,
    validate_battery_config,
)

logger = get_logger("calculator")


def calculate_simulation_results(
    schedule_df: pd.DataFrame,
    config: BatteryConfig,
) -> tuple[pd.DataFrame, KPIMetrics]:
    """Compute hourly financial series and summary KPIs from an optimized schedule.

    Args:
        schedule_df: Hourly DataFrame returned in ``OptimizationResult.schedule_df``.
        config: ``BatteryConfig`` used for the simulation.

    Returns:
        Tuple of ``(enriched_df, kpi_metrics)`` where ``enriched_df`` adds
        ``hourly_cost_eur``, ``hourly_revenue_eur``, ``hourly_profit_eur``, and
        ``cumulative_profit_eur``.

    Raises:
        ValidationError: If required schedule columns are missing or ``config`` is invalid.
    """
    validate_battery_config(config)
    _validate_schedule_columns(schedule_df)

    df = schedule_df.copy().reset_index(drop=True)

    if "price_ct_kwh" not in df.columns:
        df["price_ct_kwh"] = df["price_eur_kwh"] * 100.0
    if "hour_label" not in df.columns:
        df["hour_label"] = pd.to_datetime(df["timestamp"]).dt.strftime("%H:%M")

    # Grid-side cashflows:
    # - Charging at positive price incurs positive cost; at negative spot price,
    #   drawing energy from the grid yields a negative cost (i.e., grid pays EV).
    # - Discharging at positive price yields positive revenue.
    df["hourly_cost_eur"] = df["energy_charged_kwh"] * df["price_eur_kwh"]
    df["hourly_revenue_eur"] = df["energy_discharged_kwh"] * df["price_eur_kwh"]
    df["hourly_wear_cost_eur"] = (
        df["battery_energy_in_kwh"] + df["battery_energy_out_kwh"]
    ) * config.degradation_cost_eur_kwh
    df["hourly_profit_eur"] = (
        df["hourly_revenue_eur"] - df["hourly_cost_eur"] - df["hourly_wear_cost_eur"]
    )
    df["cumulative_profit_eur"] = df["hourly_profit_eur"].cumsum()

    charging_cost_eur = float(df["hourly_cost_eur"].sum())
    selling_revenue_eur = float(df["hourly_revenue_eur"].sum())
    battery_wear_cost_eur = float(df["hourly_wear_cost_eur"].sum())
    net_profit_eur = float(
        selling_revenue_eur - charging_cost_eur - battery_wear_cost_eur
    )

    energy_charged_kwh = float(df["energy_charged_kwh"].sum())
    energy_discharged_kwh = float(df["energy_discharged_kwh"].sum())

    # Volume-weighted average buy and sell prices (EUR/kWh).
    avg_buy_price_eur_kwh = (
        charging_cost_eur / energy_charged_kwh if energy_charged_kwh > 1e-9 else 0.0
    )
    avg_sell_price_eur_kwh = (
        selling_revenue_eur / energy_discharged_kwh
        if energy_discharged_kwh > 1e-9
        else 0.0
    )

    # Equivalent Full Cycles (EFC): half of total internal battery energy throughput
    # (charged into cells + discharged from cells) divided by nominal capacity.
    total_cell_throughput_kwh = float(
        df["battery_energy_in_kwh"].sum() + df["battery_energy_out_kwh"].sum()
    )
    estimated_battery_cycles = (0.5 * total_cell_throughput_kwh) / config.capacity_kwh

    charging_hours = int((df["action"] == "Charge").sum())
    discharging_hours = int((df["action"] == "Discharge").sum())
    idle_hours = int((df["action"] == "Idle").sum())

    metrics = KPIMetrics(
        charging_cost_eur=charging_cost_eur,
        selling_revenue_eur=selling_revenue_eur,
        net_profit_eur=net_profit_eur,
        energy_charged_kwh=energy_charged_kwh,
        energy_discharged_kwh=energy_discharged_kwh,
        avg_buy_price_eur_kwh=avg_buy_price_eur_kwh,
        avg_sell_price_eur_kwh=avg_sell_price_eur_kwh,
        estimated_battery_cycles=estimated_battery_cycles,
        charging_hours=charging_hours,
        discharging_hours=discharging_hours,
        idle_hours=idle_hours,
        round_trip_efficiency_pct=config.round_trip_efficiency * 100.0,
        battery_wear_cost_eur=battery_wear_cost_eur,
    )

    logger.debug(
        "Calculated KPIs: cost=%.2f EUR, revenue=%.2f EUR, net=%.2f EUR, cycles=%.3f",
        metrics.charging_cost_eur,
        metrics.selling_revenue_eur,
        metrics.net_profit_eur,
        metrics.estimated_battery_cycles,
    )
    return df, metrics


def _validate_schedule_columns(schedule_df: pd.DataFrame) -> None:
    """Ensure the optimizer schedule DataFrame has all required numeric columns."""
    if schedule_df is None or schedule_df.empty:
        raise ValidationError("Schedule DataFrame cannot be empty.")

    required_cols = {
        "timestamp",
        "price_eur_kwh",
        "price_eur_mwh",
        "action",
        "charge_power_kw",
        "discharge_power_kw",
        "energy_charged_kwh",
        "energy_discharged_kwh",
        "battery_energy_in_kwh",
        "battery_energy_out_kwh",
        "soc_start_kwh",
        "soc_end_kwh",
        "soc_start_pct",
        "soc_end_pct",
    }
    missing = required_cols - set(schedule_df.columns)
    if missing:
        raise ValidationError(
            f"Schedule DataFrame is missing required columns: {sorted(missing)}"
        )

    if not np.all(np.isfinite(schedule_df["price_eur_kwh"].to_numpy(dtype=float))):
        raise ValidationError("Schedule DataFrame contains non-finite price values.")
