"""Shared pytest fixtures and path setup for the V2G Savings Calculator test suite."""

from __future__ import annotations

from datetime import date, datetime, time
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils import BatteryConfig, GERMANY_TZ  # noqa: E402


@pytest.fixture
def default_battery_config() -> BatteryConfig:
    """Return a standard 60 kWh / 11 kW bidirectional EV battery configuration."""
    return BatteryConfig(
        capacity_kwh=60.0,
        charger_power_kw=11.0,
        charge_efficiency=0.90,
        discharge_efficiency=0.90,
        initial_soc_pct=50.0,
        min_soc_pct=20.0,
        enforce_final_soc=True,
        degradation_cost_eur_kwh=0.0,
    )


@pytest.fixture
def sample_24h_price_df() -> pd.DataFrame:
    """Create a deterministic 24-hour German price DataFrame with clear troughs and peaks."""
    target_date = date(2026, 5, 15)
    start_dt = datetime.combine(target_date, time(0, 0), tzinfo=GERMANY_TZ)
    timestamps = pd.date_range(start=start_dt, periods=24, freq="1h")

    # Cheap midday solar hours (10 EUR/MWh = 1 ct/kWh) and expensive evening peak
    # hours (200 EUR/MWh = 20 ct/kWh), baseline 80 EUR/MWh.
    prices_mwh = np.full(24, 80.0, dtype=float)
    prices_mwh[2:5] = 20.0     # Cheap night hours
    prices_mwh[7:9] = 160.0    # Morning peak
    prices_mwh[12:15] = 10.0   # Deep solar trough
    prices_mwh[18:21] = 200.0  # Evening peak

    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "hour_label": timestamps.strftime("%H:%M"),
            "price_eur_mwh": prices_mwh,
            "price_eur_kwh": prices_mwh / 1000.0,
            "price_ct_kwh": prices_mwh / 10.0,
            "data_source": "Fixture",
        }
    )
