"""Utility models, validation logic, logging configuration, and formatting helpers.

This module centralizes domain dataclasses, custom exceptions, input validation,
and formatting utilities shared across the V2G Savings Calculator Germany app.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
import logging
import sys
from zoneinfo import ZoneInfo

import pandas as pd

GERMANY_TIMEZONE = "Europe/Berlin"
GERMANY_TZ = ZoneInfo(GERMANY_TIMEZONE)
BIDDING_ZONE = "DE-LU"
# The DE-LU bidding zone split from DE-AT-LU on 2018-10-01.
MIN_SUPPORTED_DATE = date(2018, 10, 1)


class V2GAppError(Exception):
    """Base exception for all V2G Savings Calculator domain errors."""


class ValidationError(V2GAppError):
    """Raised when user configuration or input data fails validation."""


class EnergyChartsAPIError(V2GAppError):
    """Raised when communication with the Fraunhofer ISE Energy-Charts API fails."""


class DataNotAvailableError(EnergyChartsAPIError):
    """Raised when electricity price data is unavailable for the requested date."""


@dataclass(frozen=True, slots=True)
class BatteryConfig:
    """Configuration parameters for an EV battery and bidirectional V2G charger.

    Attributes:
        capacity_kwh: Total nominal usable battery capacity in kWh (> 0).
        charger_power_kw: Maximum bidirectional AC/DC charger power rating in kW (> 0).
        charge_efficiency: Grid-to-battery charging efficiency as a fraction in (0, 1].
        discharge_efficiency: Battery-to-grid discharging efficiency as a fraction in (0, 1].
        initial_soc_pct: Initial battery State of Charge at hour 00:00 in percent [0, 100].
        min_soc_pct: Minimum allowed State of Charge safety floor in percent [0, 100).
        enforce_final_soc: If True, requires end-of-day SoC >= initial SoC so arbitrage
            is energy-neutral rather than depleting pre-existing stored energy.
        degradation_cost_eur_kwh: Optional battery wear cost hurdle in EUR per kWh of
            battery throughput (>= 0). Defaults to 0.0.
    """

    capacity_kwh: float = 60.0
    charger_power_kw: float = 11.0
    charge_efficiency: float = 0.92
    discharge_efficiency: float = 0.92
    initial_soc_pct: float = 50.0
    min_soc_pct: float = 20.0
    enforce_final_soc: bool = True
    degradation_cost_eur_kwh: float = 0.0

    @property
    def initial_soc_kwh(self) -> float:
        """Initial battery energy level in kWh."""
        return self.capacity_kwh * (self.initial_soc_pct / 100.0)

    @property
    def min_soc_kwh(self) -> float:
        """Minimum allowed battery energy reserve in kWh."""
        return self.capacity_kwh * (self.min_soc_pct / 100.0)

    @property
    def usable_flex_capacity_kwh(self) -> float:
        """Flexible capacity above minimum SoC floor in kWh."""
        return max(0.0, self.capacity_kwh - self.min_soc_kwh)

    @property
    def round_trip_efficiency(self) -> float:
        """Combined grid-to-battery-to-grid round-trip efficiency in (0, 1]."""
        return self.charge_efficiency * self.discharge_efficiency


@dataclass(frozen=True, slots=True)
class OptimizationResult:
    """Output produced by the V2G hourly dispatch optimizer.

    Attributes:
        schedule_df: Hourly DataFrame containing timestamps, prices, power dispatch,
            and State of Charge trajectories.
        status: Human-readable solver status (e.g., ``"optimal"``).
        solver_message: Detailed diagnostic message returned by the solver.
        objective_value_eur: Optimal net objective value in EUR.
    """

    schedule_df: pd.DataFrame
    status: str
    solver_message: str
    objective_value_eur: float


@dataclass(frozen=True, slots=True)
class KPIMetrics:
    """Financial and energetic Key Performance Indicators for a V2G simulation."""

    charging_cost_eur: float
    selling_revenue_eur: float
    net_profit_eur: float
    energy_charged_kwh: float
    energy_discharged_kwh: float
    avg_buy_price_eur_kwh: float
    avg_sell_price_eur_kwh: float
    estimated_battery_cycles: float
    charging_hours: int
    discharging_hours: int
    idle_hours: int
    round_trip_efficiency_pct: float
    battery_wear_cost_eur: float = 0.0


def configure_logging(level: int = logging.INFO) -> None:
    """Configure application-wide structured logging once."""
    root_logger = logging.getLogger("v2g_calculator")
    if not root_logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        root_logger.addHandler(handler)
    root_logger.setLevel(level)


def get_logger(name: str) -> logging.Logger:
    """Return a child logger scoped under the ``v2g_calculator`` namespace."""
    configure_logging()
    return logging.getLogger(f"v2g_calculator.{name}")


def current_german_date() -> date:
    """Return today's calendar date in the ``Europe/Berlin`` timezone."""
    return datetime.now(tz=GERMANY_TZ).date()


def validate_battery_config(config: BatteryConfig) -> None:
    """Validate physical and logical constraints on a ``BatteryConfig`` instance.

    Args:
        config: Battery and charger configuration to validate.

    Raises:
        ValidationError: If any parameter violates physical bounds or consistency rules.
    """
    if config.capacity_kwh <= 0 or config.capacity_kwh > 1000:
        raise ValidationError(
            "Battery capacity must be greater than 0 kWh and at most 1,000 kWh."
        )

    if config.charger_power_kw <= 0 or config.charger_power_kw > 500:
        raise ValidationError(
            "Charger power must be greater than 0 kW and at most 500 kW."
        )

    if not (0.0 < config.charge_efficiency <= 1.0):
        raise ValidationError(
            "Charging efficiency must be strictly above 0% and at most 100%."
        )

    if not (0.0 < config.discharge_efficiency <= 1.0):
        raise ValidationError(
            "Discharging efficiency must be strictly above 0% and at most 100%."
        )

    if not (0.0 <= config.min_soc_pct < 100.0):
        raise ValidationError(
            "Minimum State of Charge must be between 0% and less than 100%."
        )

    if not (0.0 <= config.initial_soc_pct <= 100.0):
        raise ValidationError(
            "Initial State of Charge must be between 0% and 100%."
        )

    if config.initial_soc_pct < config.min_soc_pct:
        raise ValidationError(
            f"Initial SoC ({config.initial_soc_pct:.1f}%) cannot be lower than "
            f"Minimum SoC ({config.min_soc_pct:.1f}%)."
        )

    if config.degradation_cost_eur_kwh < 0.0:
        raise ValidationError("Battery degradation cost cannot be negative.")


def validate_selected_date(
    target_date: date,
    reference_today: date | None = None,
) -> None:
    """Validate that the requested simulation date falls within supported bounds.

    Day-ahead EPEX SPOT prices for ``DE-LU`` are available starting 2018-10-01 and
    up to tomorrow (published daily around 12:45-13:00 CET/CEST).

    Args:
        target_date: Calendar date selected by the user.
        reference_today: Optional override for today's date in ``Europe/Berlin``.

    Raises:
        ValidationError: If ``target_date`` precedes ``2018-10-01`` or is more than
            one day ahead of ``reference_today``.
    """
    if not isinstance(target_date, date):
        raise ValidationError("Selected date must be a valid calendar date.")

    today = reference_today or current_german_date()
    max_supported_date = today + timedelta(days=1)

    if target_date < MIN_SUPPORTED_DATE:
        raise ValidationError(
            f"Selected date ({target_date.isoformat()}) precedes the DE-LU bidding zone "
            f"launch date ({MIN_SUPPORTED_DATE.isoformat()})."
        )

    if target_date > max_supported_date:
        raise ValidationError(
            f"Selected date ({target_date.isoformat()}) is too far in the future. "
            f"Day-ahead prices are only published up to {max_supported_date.isoformat()}."
        )


def format_eur(amount: float, signed: bool = False) -> str:
    """Format a monetary value in Euros with two decimal places."""
    if signed and abs(amount) >= 0.005:
        sign = "+" if amount > 0 else "-"
        return f"{sign}€{abs(amount):,.2f}"
    if amount < 0 and abs(amount) >= 0.005:
        return f"-€{abs(amount):,.2f}"
    return f"€{abs(amount):,.2f}"


def format_price_ct(price_eur_kwh: float) -> str:
    """Format an electricity price in Euro cents per kWh."""
    return f"{price_eur_kwh * 100.0:.2f} ct/kWh"


def format_kwh(energy_kwh: float) -> str:
    """Format an energy quantity in kilowatt-hours."""
    return f"{energy_kwh:,.2f} kWh"


def build_export_dataframe(simulation_df: pd.DataFrame) -> pd.DataFrame:
    """Prepare a clean, human-readable DataFrame suitable for CSV report export.

    Args:
        simulation_df: Enriched hourly simulation DataFrame from ``calculator.py``.

    Returns:
        Formatted DataFrame with explicit column units and ISO-8601 local timestamps.
    """
    export_df = pd.DataFrame()
    export_df["timestamp_local"] = simulation_df["timestamp"].dt.strftime(
        "%Y-%m-%dT%H:%M:%S%z"
    )
    export_df["hour"] = simulation_df["hour_label"]
    export_df["action"] = simulation_df["action"]
    export_df["spot_price_eur_mwh"] = simulation_df["price_eur_mwh"].round(2)
    export_df["spot_price_ct_kwh"] = simulation_df["price_ct_kwh"].round(3)
    export_df["spot_price_eur_kwh"] = simulation_df["price_eur_kwh"].round(5)
    export_df["charge_power_kw"] = simulation_df["charge_power_kw"].round(3)
    export_df["discharge_power_kw"] = simulation_df["discharge_power_kw"].round(3)
    export_df["energy_charged_kwh"] = simulation_df["energy_charged_kwh"].round(3)
    export_df["energy_discharged_kwh"] = simulation_df["energy_discharged_kwh"].round(3)
    export_df["soc_start_kwh"] = simulation_df["soc_start_kwh"].round(3)
    export_df["soc_end_kwh"] = simulation_df["soc_end_kwh"].round(3)
    export_df["soc_start_pct"] = simulation_df["soc_start_pct"].round(2)
    export_df["soc_end_pct"] = simulation_df["soc_end_pct"].round(2)
    export_df["charging_cost_eur"] = simulation_df["hourly_cost_eur"].round(4)
    export_df["selling_revenue_eur"] = simulation_df["hourly_revenue_eur"].round(4)
    export_df["net_hourly_profit_eur"] = simulation_df["hourly_profit_eur"].round(4)
    export_df["cumulative_profit_eur"] = simulation_df["cumulative_profit_eur"].round(4)
    return export_df


def dataframe_to_csv_bytes(simulation_df: pd.DataFrame) -> bytes:
    """Serialize the hourly simulation report into UTF-8 CSV bytes."""
    export_df = build_export_dataframe(simulation_df)
    return export_df.to_csv(index=False).encode("utf-8")
