"""Data ingestion and normalization for German day-ahead electricity prices.

Fetches spot market electricity prices for the Germany-Luxembourg (``DE-LU``)
bidding zone from the Fraunhofer ISE Energy-Charts public API, normalizes sub-hourly
(15-minute) or hourly intervals to local ``Europe/Berlin`` hourly averages, and
caches responses with ``streamlit.cache_data``.
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
from typing import Any

import numpy as np
import pandas as pd
import requests
import streamlit as st

from utils import (
    BIDDING_ZONE,
    DataNotAvailableError,
    EnergyChartsAPIError,
    GERMANY_TZ,
    ValidationError,
    get_logger,
    validate_selected_date,
)

logger = get_logger("data_loader")

ENERGY_CHARTS_PRICE_URL = "https://api.energy-charts.info/price"
DEFAULT_TIMEOUT_SECONDS = 12
MAX_INTERPOLATED_HOURS = 2


def fetch_raw_price_payload(
    target_date: date,
    bidding_zone: str = BIDDING_ZONE,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
    session: requests.Session | None = None,
) -> dict[str, Any]:
    """Query the Fraunhofer ISE Energy-Charts ``/price`` endpoint for a single date.

    Args:
        target_date: Local calendar date in ``Europe/Berlin`` to query.
        bidding_zone: Market bidding zone identifier (defaults to ``"DE-LU"``).
        timeout: HTTP request timeout in seconds.
        session: Optional ``requests.Session`` for connection reuse or test mocking.

    Returns:
        Parsed JSON dictionary returned by the Energy-Charts API.

    Raises:
        EnergyChartsAPIError: On network errors, timeouts, non-200 HTTP status codes,
            or malformed JSON payloads.
        DataNotAvailableError: When the API returns HTTP 404 or empty price series.
    """
    date_str = target_date.isoformat()
    params = {
        "bzn": bidding_zone,
        "start": date_str,
        "end": date_str,
    }
    headers = {
        "Accept": "application/json",
        "User-Agent": "V2G-Savings-Calculator-Germany/1.0 (+https://api.energy-charts.info)",
    }

    http_client = session or requests
    logger.info(
        "Fetching Energy-Charts day-ahead prices for zone=%s date=%s",
        bidding_zone,
        date_str,
    )

    try:
        response = http_client.get(
            ENERGY_CHARTS_PRICE_URL,
            params=params,
            headers=headers,
            timeout=timeout,
        )
    except requests.exceptions.Timeout as exc:
        logger.error("Timeout querying Energy-Charts API for %s: %s", date_str, exc)
        raise EnergyChartsAPIError(
            "Request to the Fraunhofer ISE Energy-Charts API timed out. "
            "Please check your internet connection or try again in a moment."
        ) from exc
    except requests.exceptions.ConnectionError as exc:
        logger.error("Connection error reaching Energy-Charts API: %s", exc)
        raise EnergyChartsAPIError(
            "Unable to connect to the Fraunhofer ISE Energy-Charts API. "
            "Please check your network connection or use the offline demo profile."
        ) from exc
    except requests.exceptions.RequestException as exc:
        logger.error("Unexpected HTTP error querying Energy-Charts API: %s", exc)
        raise EnergyChartsAPIError(
            f"Unexpected network error while fetching electricity prices: {exc}"
        ) from exc

    if response.status_code == 404:
        raise DataNotAvailableError(
            f"No day-ahead electricity price data found for {date_str} ({bidding_zone}). "
            "Tomorrow's prices are typically published after 13:00 CET/CEST."
        )
    if response.status_code == 429:
        raise EnergyChartsAPIError(
            "The Energy-Charts API rate limit was temporarily reached (HTTP 429). "
            "Please wait a few seconds and try again."
        )
    if response.status_code >= 400:
        raise EnergyChartsAPIError(
            f"Energy-Charts API returned HTTP {response.status_code} for {date_str}."
        )

    try:
        payload = response.json()
    except ValueError as exc:
        logger.error("Malformed JSON received from Energy-Charts API: %s", exc)
        raise EnergyChartsAPIError(
            "Received an invalid JSON response from the Energy-Charts API."
        ) from exc

    if not isinstance(payload, dict):
        raise EnergyChartsAPIError(
            "Unexpected JSON structure returned by the Energy-Charts API."
        )

    return payload


def parse_energy_charts_payload(
    payload: dict[str, Any],
    target_date: date,
) -> pd.DataFrame:
    """Transform raw Energy-Charts JSON payload into a clean hourly DataFrame.

    Handles both 60-minute and 15-minute Market Time Units (MTU), DST transitions
    (23, 24, or 25 local hours in ``Europe/Berlin``), unit conversion from
    ``EUR / MWh`` to ``EUR / kWh`` and ``ct / kWh``, and minor missing-value gaps.

    Args:
        payload: Raw JSON dictionary containing ``unix_seconds`` and ``price`` arrays.
        target_date: Requested local calendar date in ``Europe/Berlin``.

    Returns:
        Hourly DataFrame sorted chronologically with columns:
        ``timestamp``, ``hour_label``, ``price_eur_mwh``, ``price_eur_kwh``,
        ``price_ct_kwh``, and ``data_source``.

    Raises:
        DataNotAvailableError: If price arrays are missing, empty, or predominantly null.
        EnergyChartsAPIError: If array lengths mismatch or timestamps are invalid.
    """
    unix_seconds = payload.get("unix_seconds")
    prices = payload.get("price")

    if not unix_seconds or prices is None or len(unix_seconds) == 0:
        raise DataNotAvailableError(
            f"Day-ahead prices for {target_date.isoformat()} are not yet available "
            "from Fraunhofer ISE Energy-Charts. Note that tomorrow's auction results "
            "are published daily around 13:00 CET/CEST."
        )

    if len(unix_seconds) != len(prices):
        raise EnergyChartsAPIError(
            "Mismatched timestamp and price array lengths in Energy-Charts response "
            f"({len(unix_seconds)} timestamps vs {len(prices)} prices)."
        )

    try:
        timestamps_utc = pd.to_datetime(unix_seconds, unit="s", utc=True)
    except (ValueError, TypeError, OverflowError) as exc:
        raise EnergyChartsAPIError(
            f"Invalid UNIX timestamps in Energy-Charts response: {exc}"
        ) from exc

    timestamps_local = timestamps_utc.tz_convert(GERMANY_TZ)
    raw_df = pd.DataFrame(
        {
            "timestamp": timestamps_local,
            "price_eur_mwh": pd.to_numeric(prices, errors="coerce"),
        }
    ).sort_values("timestamp")

    # Filter strictly to the target local date in Europe/Berlin.
    raw_df = raw_df.loc[raw_df["timestamp"].dt.date == target_date].copy()
    if raw_df.empty:
        raise DataNotAvailableError(
            f"Energy-Charts returned no records matching local date {target_date.isoformat()} "
            "in Europe/Berlin."
        )

    # Resample sub-hourly (e.g., 15-minute SDAC intervals) to 1-hour mean prices
    # on the timezone-aware index so 23h/24h/25h DST days remain exact.
    hourly_series = (
        raw_df.set_index("timestamp")["price_eur_mwh"]
        .resample("1h")
        .mean()
    )
    hourly_df = hourly_series.reset_index()
    hourly_df = hourly_df.loc[hourly_df["timestamp"].dt.date == target_date].copy()

    missing_hours = int(hourly_df["price_eur_mwh"].isna().sum())
    total_hours = len(hourly_df)

    if total_hours < 20 or missing_hours == total_hours:
        raise DataNotAvailableError(
            f"Incomplete day-ahead price series for {target_date.isoformat()} "
            f"(received {total_hours - missing_hours} valid hours). "
            "Please choose a completed historical date or today's date."
        )

    if missing_hours > MAX_INTERPOLATED_HOURS:
        raise DataNotAvailableError(
            f"Price data for {target_date.isoformat()} contains {missing_hours} missing "
            "hours, exceeding the safe interpolation threshold."
        )

    if missing_hours > 0:
        logger.warning(
            "Interpolating %d missing hour(s) for %s",
            missing_hours,
            target_date.isoformat(),
        )
        hourly_df["price_eur_mwh"] = (
            hourly_df["price_eur_mwh"]
            .interpolate(method="linear", limit_direction="both")
        )

    hourly_df = hourly_df.reset_index(drop=True)
    hourly_df["price_eur_mwh"] = hourly_df["price_eur_mwh"].astype(float)
    hourly_df["price_eur_kwh"] = hourly_df["price_eur_mwh"] / 1000.0
    hourly_df["price_ct_kwh"] = hourly_df["price_eur_mwh"] / 10.0
    hourly_df["hour_label"] = _format_hour_labels(hourly_df["timestamp"])
    hourly_df["data_source"] = "Fraunhofer ISE Energy-Charts (DE-LU)"

    return hourly_df


def _format_hour_labels(timestamps: pd.Series) -> pd.Series:
    """Format hourly labels, disambiguating duplicate 02:00 hours on autumn DST days."""
    base_labels = timestamps.dt.strftime("%H:%M")
    if not base_labels.duplicated().any():
        return base_labels

    # Disambiguate repeated hour (e.g. 02:00 CEST vs 02:00 CET) with timezone abbr.
    return timestamps.dt.strftime("%H:%M %Z")


@st.cache_data(ttl=3600, show_spinner=False)
def load_german_electricity_prices(
    target_date: date,
    bidding_zone: str = BIDDING_ZONE,
) -> pd.DataFrame:
    """Fetch and cache hourly German day-ahead electricity prices for ``target_date``.

    Cached for 1 hour via ``@st.cache_data`` to avoid redundant calls to the
    Fraunhofer ISE Energy-Charts API while keeping day-ahead updates fresh.

    Args:
        target_date: Local calendar date in ``Europe/Berlin``.
        bidding_zone: Bidding zone code (defaults to ``"DE-LU"``).

    Returns:
        Validated hourly price DataFrame ready for V2G optimization.

    Raises:
        ValidationError: If ``target_date`` is outside the valid range.
        DataNotAvailableError: If data for ``target_date`` is not yet published.
        EnergyChartsAPIError: If the API call fails or returns malformed data.
    """
    validate_selected_date(target_date)
    payload = fetch_raw_price_payload(target_date=target_date, bidding_zone=bidding_zone)
    return parse_energy_charts_payload(payload=payload, target_date=target_date)


def generate_sample_german_prices(target_date: date) -> pd.DataFrame:
    """Generate a realistic deterministic German EPEX SPOT duck-curve price profile.

    Provided explicitly as an offline fallback/demo dataset when network access to
    ``api.energy-charts.info`` is unavailable, reproducing typical German day-ahead
    dynamics: overnight wind trough, morning commuter ramp, midday solar PV dip, and
    evening residual load peak.

    Args:
        target_date: Calendar date used to anchor timestamps and deterministic variation.

    Returns:
        24-hour price DataFrame matching the exact schema of ``load_german_electricity_prices``.
    """
    start_dt = datetime.combine(target_date, time(0, 0), tzinfo=GERMANY_TZ)
    end_dt = datetime.combine(
        target_date + timedelta(days=1), time(0, 0), tzinfo=GERMANY_TZ
    )
    timestamps = pd.date_range(start=start_dt, end=end_dt, freq="1h", inclusive="left")
    n_hours = len(timestamps)

    # Base German EPEX SPOT profile in EUR/MWh (overnight trough, morning peak,
    # solar PV midday trough, evening residual peak).
    canonical_24h = np.array(
        [
            62.4, 54.8, 48.2, 45.9, 51.3, 68.7,
            96.5, 124.2, 118.6, 88.4, 58.1, 31.5,
            14.2, 8.6, 19.4, 49.8, 86.3, 132.7,
            158.4, 164.9, 139.2, 108.5, 86.1, 71.0,
        ],
        dtype=float,
    )

    # Adapt cleanly to 23h/24h/25h DST days and add gentle date-seeded variation.
    rng = np.random.default_rng(seed=int(target_date.strftime("%Y%m%d")))
    hours_norm = np.linspace(0, 23, num=n_hours)
    base_profile = np.interp(hours_norm, np.arange(24), canonical_24h)

    is_weekend = target_date.weekday() >= 5
    weekend_shift = -18.0 if is_weekend else 0.0
    seasonal_phase = np.cos(2.0 * np.pi * (target_date.timetuple().tm_yday - 15) / 365.25)
    seasonal_solar_boost = -16.0 * max(0.0, -seasonal_phase) * np.exp(
        -0.5 * ((hours_norm - 13.0) / 2.2) ** 2
    )
    noise = rng.normal(loc=0.0, scale=4.5, size=n_hours)

    prices_eur_mwh = np.round(base_profile + weekend_shift + seasonal_solar_boost + noise, 2)
    ts_series = pd.Series(timestamps)

    df = pd.DataFrame(
        {
            "timestamp": ts_series,
            "price_eur_mwh": prices_eur_mwh,
            "price_eur_kwh": prices_eur_mwh / 1000.0,
            "price_ct_kwh": prices_eur_mwh / 10.0,
            "hour_label": _format_hour_labels(ts_series),
            "data_source": "Synthetic German Day-Ahead Profile (Demo Mode)",
        }
    )
    return df
