"""Mixed-Integer Linear Programming (MILP) V2G battery dispatch optimizer.

Determines the globally optimal hourly charging and discharging schedule that
maximizes net electricity arbitrage profit while strictly respecting:
- Usable battery capacity and minimum State of Charge (SoC) bounds,
- Bidirectional charger power limits,
- Asymmetric charging and discharging conversion efficiencies,
- Mutual exclusivity of charging and discharging within the same hour (preventing
  unphysical simultaneous import/export during negative spot price hours), and
- Optional end-of-day energy neutrality (``SoC_final >= SoC_initial``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

from utils import (
    BatteryConfig,
    OptimizationResult,
    ValidationError,
    get_logger,
    validate_battery_config,
)

logger = get_logger("optimizer")

# Small tie-breaking penalty (EUR/kWh) to avoid zero-profit micro-cycling on flat prices.
MICRO_CYCLE_TIEBREAKER_EUR_KWH = 1e-6
POWER_ACTIVE_THRESHOLD_KW = 1e-3


def optimize_v2g_schedule(
    price_df: pd.DataFrame,
    config: BatteryConfig,
    dt_hours: float = 1.0,
) -> OptimizationResult:
    """Compute the profit-maximizing hourly V2G charging and discharging schedule.

    Formulates a Mixed-Integer Linear Program solved via SciPy's HiGHS solver:
    For each time step ``t in {0, ..., T-1}``:
      - ``c_t >= 0``: grid-side charging power in kW
      - ``d_t >= 0``: grid-side discharging power in kW
      - ``z_t in {0, 1}``: binary mode indicator (``1`` = charge permitted,
        ``0`` = discharge permitted)

    State of Charge evolution (kWh):
        ``SoC_{t+1} = SoC_t + (eta_c * c_t - d_t / eta_d) * dt_hours``

    Objective (maximize net profit, minimized in standard MILP form):
        ``maximize sum_t dt_hours * [ p_t * (d_t - c_t) - wear_cost * (eta_c * c_t + d_t / eta_d) ]``

    Args:
        price_df: DataFrame containing at least ``timestamp``, ``price_eur_kwh``,
            ``price_eur_mwh``, and ``price_ct_kwh``.
        config: Validated ``BatteryConfig`` describing battery and charger limits.
        dt_hours: Duration of each interval in hours (defaults to ``1.0``).

    Returns:
        ``OptimizationResult`` containing the optimal hourly dispatch DataFrame
        and solver diagnostics.

    Raises:
        ValidationError: If ``price_df`` is empty/invalid or ``config`` is invalid.
        RuntimeError: If the MILP solver fails to converge.
    """
    validate_battery_config(config)
    _validate_price_dataframe(price_df)

    if dt_hours <= 0:
        raise ValidationError("Time step duration dt_hours must be strictly positive.")

    n_steps = len(price_df)
    prices = price_df["price_eur_kwh"].to_numpy(dtype=float)

    eta_c = config.charge_efficiency
    eta_d = config.discharge_efficiency
    p_max = config.charger_power_kw
    soc_0 = config.initial_soc_kwh
    soc_min = config.min_soc_kwh
    soc_max = config.capacity_kwh
    wear = config.degradation_cost_eur_kwh + MICRO_CYCLE_TIEBREAKER_EUR_KWH

    # Decision vector x of length 3 * n_steps:
    #   x[0 : n_steps]             -> c_t (charging power from grid, kW)
    #   x[n_steps : 2 * n_steps]   -> d_t (discharging power to grid, kW)
    #   x[2 * n_steps : 3 * n_steps] -> z_t (binary mode selector in {0, 1})
    #
    # Minimize negative profit:
    #   cost(c_t) = dt * (p_t + wear * eta_c) * c_t
    #   cost(d_t) = dt * (-p_t + wear / eta_d) * d_t
    c_obj = np.zeros(3 * n_steps, dtype=float)
    c_obj[:n_steps] = dt_hours * (prices + wear * eta_c)
    c_obj[n_steps : 2 * n_steps] = dt_hours * (-prices + wear / eta_d)

    integrality = np.zeros(3 * n_steps, dtype=int)
    integrality[2 * n_steps :] = 1  # z_t is binary

    lb = np.zeros(3 * n_steps, dtype=float)
    ub = np.concatenate(
        [
            np.full(n_steps, p_max, dtype=float),
            np.full(n_steps, p_max, dtype=float),
            np.ones(n_steps, dtype=float),
        ]
    )
    bounds = Bounds(lb=lb, ub=ub)

    # 1) Cumulative SoC constraints for step k = 0 .. n_steps - 1:
    #    soc_min - soc_0 <= sum_{t=0}^k dt * (eta_c * c_t - d_t / eta_d) <= soc_max - soc_0
    tril = np.tril(np.ones((n_steps, n_steps), dtype=float))
    a_soc = np.hstack(
        [
            tril * (eta_c * dt_hours),
            tril * (-dt_hours / eta_d),
            np.zeros((n_steps, n_steps), dtype=float),
        ]
    )
    soc_lower = np.full(n_steps, soc_min - soc_0, dtype=float)
    soc_upper = np.full(n_steps, soc_max - soc_0, dtype=float)

    if config.enforce_final_soc:
        # Require end-of-horizon SoC >= initial SoC (energy-neutral arbitrage).
        soc_lower[-1] = max(soc_lower[-1], 0.0)

    # 2) Mutual exclusivity of charging and discharging in each hour t:
    #    c_t - p_max * z_t <= 0          ==> z_t = 0 forces c_t = 0
    #    d_t + p_max * z_t <= p_max      ==> z_t = 1 forces d_t = 0
    eye = np.eye(n_steps, dtype=float)
    zeros = np.zeros((n_steps, n_steps), dtype=float)

    a_charge_gate = np.hstack([eye, zeros, -p_max * eye])
    charge_gate_lower = np.full(n_steps, -np.inf, dtype=float)
    charge_gate_upper = np.zeros(n_steps, dtype=float)

    a_discharge_gate = np.hstack([zeros, eye, p_max * eye])
    discharge_gate_lower = np.full(n_steps, -np.inf, dtype=float)
    discharge_gate_upper = np.full(n_steps, p_max, dtype=float)

    a_full = np.vstack([a_soc, a_charge_gate, a_discharge_gate])
    b_lower = np.concatenate([soc_lower, charge_gate_lower, discharge_gate_lower])
    b_upper = np.concatenate([soc_upper, charge_gate_upper, discharge_gate_upper])

    constraints = LinearConstraint(a_full, b_lower, b_upper)
    res = milp(c=c_obj, integrality=integrality, bounds=bounds, constraints=constraints)

    if not res.success or res.x is None:
        logger.error("MILP optimization failed (status=%s): %s", res.status, res.message)
        raise RuntimeError(
            f"Optimization solver failed to find an optimal schedule: {res.message}"
        )

    raw_c = np.clip(res.x[:n_steps], 0.0, p_max)
    raw_d = np.clip(res.x[n_steps : 2 * n_steps], 0.0, p_max)

    # Zero out numerical solver dust below 1 Watt.
    charge_kw = np.where(raw_c >= POWER_ACTIVE_THRESHOLD_KW, raw_c, 0.0)
    discharge_kw = np.where(raw_d >= POWER_ACTIVE_THRESHOLD_KW, raw_d, 0.0)

    # Compute exact SoC trajectory across all intervals.
    delta_soc_kwh = (eta_c * charge_kw - discharge_kw / eta_d) * dt_hours
    soc_end_kwh = soc_0 + np.cumsum(delta_soc_kwh)
    soc_end_kwh = np.clip(soc_end_kwh, soc_min - 1e-9, soc_max + 1e-9)
    soc_start_kwh = np.empty(n_steps, dtype=float)
    soc_start_kwh[0] = soc_0
    soc_start_kwh[1:] = soc_end_kwh[:-1]

    actions = np.where(
        charge_kw > 0.0,
        "Charge",
        np.where(discharge_kw > 0.0, "Discharge", "Idle"),
    )

    schedule_df = price_df.copy().reset_index(drop=True)
    schedule_df["action"] = actions
    schedule_df["charge_power_kw"] = charge_kw
    schedule_df["discharge_power_kw"] = discharge_kw
    schedule_df["net_grid_power_kw"] = discharge_kw - charge_kw
    schedule_df["energy_charged_kwh"] = charge_kw * dt_hours
    schedule_df["energy_discharged_kwh"] = discharge_kw * dt_hours
    schedule_df["battery_energy_in_kwh"] = schedule_df["energy_charged_kwh"] * eta_c
    schedule_df["battery_energy_out_kwh"] = schedule_df["energy_discharged_kwh"] / eta_d
    schedule_df["soc_start_kwh"] = np.clip(soc_start_kwh, 0.0, soc_max)
    schedule_df["soc_end_kwh"] = np.clip(soc_end_kwh, 0.0, soc_max)
    schedule_df["soc_start_pct"] = (schedule_df["soc_start_kwh"] / soc_max) * 100.0
    schedule_df["soc_end_pct"] = (schedule_df["soc_end_kwh"] / soc_max) * 100.0

    # Pure electricity market profit (excluding internal tie-breaker).
    market_profit_eur = float(
        np.sum((discharge_kw - charge_kw) * dt_hours * prices)
    )

    logger.info(
        "Optimized %d-hour V2G schedule: %d charge hrs, %d discharge hrs, net=%.2f EUR",
        n_steps,
        int(np.sum(charge_kw > 0)),
        int(np.sum(discharge_kw > 0)),
        market_profit_eur,
    )

    return OptimizationResult(
        schedule_df=schedule_df,
        status="optimal",
        solver_message=str(res.message),
        objective_value_eur=market_profit_eur,
    )


def _validate_price_dataframe(price_df: pd.DataFrame) -> None:
    """Verify required columns and finiteness of hourly electricity prices."""
    if price_df is None or price_df.empty:
        raise ValidationError("Electricity price DataFrame cannot be empty.")

    required_cols = {"timestamp", "price_eur_kwh", "price_eur_mwh"}
    missing = required_cols - set(price_df.columns)
    if missing:
        raise ValidationError(
            f"Price DataFrame is missing required columns: {sorted(missing)}"
        )

    if price_df["price_eur_kwh"].isna().any() or not np.all(
        np.isfinite(price_df["price_eur_kwh"].to_numpy(dtype=float))
    ):
        raise ValidationError(
            "Price DataFrame contains NaN or infinite electricity price values."
        )
