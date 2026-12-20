"""Unit tests for the Fraunhofer ISE Energy-Charts data loader module."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
from unittest.mock import MagicMock

import numpy as np
import pytest
import requests

from data_loader import (
    fetch_raw_price_payload,
    generate_sample_german_prices,
    parse_energy_charts_payload,
)
from utils import (
    DataNotAvailableError,
    EnergyChartsAPIError,
    GERMANY_TZ,
    ValidationError,
    validate_selected_date,
)


def _build_hourly_unix_seconds(target_date: date, step_minutes: int = 60) -> list[int]:
    """Generate UNIX timestamps covering one local day in Europe/Berlin."""
    start_local = datetime.combine(target_date, time(0, 0), tzinfo=GERMANY_TZ)
    end_local = datetime.combine(
        target_date + timedelta(days=1), time(0, 0), tzinfo=GERMANY_TZ
    )
    timestamps: list[int] = []
    cur = start_local
    while cur < end_local:
        timestamps.append(int(cur.timestamp()))
        cur += timedelta(minutes=step_minutes)
    return timestamps


def test_parse_hourly_payload_success() -> None:
    """Verify 24 hourly EUR/MWh records parse cleanly with exact unit conversions."""
    target_date = date(2026, 6, 10)
    unix_secs = _build_hourly_unix_seconds(target_date, step_minutes=60)
    prices_mwh = [float(10 * i) for i in range(24)]

    payload = {
        "unix_seconds": unix_secs,
        "price": prices_mwh,
        "unit": "EUR / MWh",
    }

    df = parse_energy_charts_payload(payload, target_date)

    assert len(df) == 24
    assert list(df["price_eur_mwh"]) == pytest.approx(prices_mwh)
    assert list(df["price_eur_kwh"]) == pytest.approx([p / 1000.0 for p in prices_mwh])
    assert list(df["price_ct_kwh"]) == pytest.approx([p / 10.0 for p in prices_mwh])
    assert df["timestamp"].iloc[0].strftime("%H:%M") == "00:00"
    assert str(df["timestamp"].dt.tz) == "Europe/Berlin"


def test_parse_15min_mtu_payload_resamples_to_hourly_mean() -> None:
    """Verify 96 quarter-hourly SDAC intervals aggregate accurately to 24 hourly means."""
    target_date = date(2026, 6, 11)
    unix_secs = _build_hourly_unix_seconds(target_date, step_minutes=15)
    assert len(unix_secs) == 96

    # Hour h has four 15-min prices: [10*h + 0, 10*h + 2, 10*h + 4, 10*h + 6] -> mean = 10*h + 3
    prices_15m: list[float] = []
    expected_hourly: list[float] = []
    for h in range(24):
        quarters = [10.0 * h + 0.0, 10.0 * h + 2.0, 10.0 * h + 4.0, 10.0 * h + 6.0]
        prices_15m.extend(quarters)
        expected_hourly.append(float(np.mean(quarters)))

    payload = {"unix_seconds": unix_secs, "price": prices_15m, "unit": "EUR / MWh"}
    df = parse_energy_charts_payload(payload, target_date)

    assert len(df) == 24
    assert df["price_eur_mwh"].tolist() == pytest.approx(expected_hourly)


def test_parse_payload_interpolates_up_to_two_missing_hours() -> None:
    """Small transient gaps (<= 2 hours) should be linearly interpolated."""
    target_date = date(2026, 4, 20)
    unix_secs = _build_hourly_unix_seconds(target_date, step_minutes=60)
    prices: list[float | None] = [float(50 + i) for i in range(24)]
    prices[10] = None  # Expected linear midpoint between 59 and 61 -> 60.0

    df = parse_energy_charts_payload(
        {"unix_seconds": unix_secs, "price": prices}, target_date
    )
    assert len(df) == 24
    assert df["price_eur_mwh"].iloc[10] == pytest.approx(60.0)


def test_parse_payload_rejects_excessive_missing_hours() -> None:
    """More than 2 missing hours must raise DataNotAvailableError rather than guessing."""
    target_date = date(2026, 4, 20)
    unix_secs = _build_hourly_unix_seconds(target_date, step_minutes=60)
    prices: list[float | None] = [50.0] * 24
    for idx in (5, 6, 7, 8):
        prices[idx] = None

    with pytest.raises(DataNotAvailableError, match="missing hours"):
        parse_energy_charts_payload(
            {"unix_seconds": unix_secs, "price": prices}, target_date
        )


def test_parse_payload_empty_or_mismatched_arrays() -> None:
    """Empty arrays raise DataNotAvailableError; mismatched lengths raise EnergyChartsAPIError."""
    target_date = date(2026, 4, 20)

    with pytest.raises(DataNotAvailableError):
        parse_energy_charts_payload({"unix_seconds": [], "price": []}, target_date)

    with pytest.raises(EnergyChartsAPIError, match="Mismatched"):
        parse_energy_charts_payload(
            {"unix_seconds": [1700000000, 1700003600], "price": [45.0]},
            target_date,
        )


def test_fetch_raw_price_payload_http_and_network_errors() -> None:
    """Verify HTTP status errors, timeouts, and bad JSON map to user-friendly errors."""
    target_date = date(2026, 5, 1)

    # 1. Timeout
    timeout_session = MagicMock()
    timeout_session.get.side_effect = requests.exceptions.Timeout("Read timed out")
    with pytest.raises(EnergyChartsAPIError, match="timed out"):
        fetch_raw_price_payload(target_date, session=timeout_session)

    # 2. ConnectionError
    conn_session = MagicMock()
    conn_session.get.side_effect = requests.exceptions.ConnectionError("DNS failure")
    with pytest.raises(EnergyChartsAPIError, match="Unable to connect"):
        fetch_raw_price_payload(target_date, session=conn_session)

    # 3. HTTP 404 -> DataNotAvailableError
    not_found_resp = MagicMock(status_code=404)
    nf_session = MagicMock()
    nf_session.get.return_value = not_found_resp
    with pytest.raises(DataNotAvailableError, match="No day-ahead"):
        fetch_raw_price_payload(target_date, session=nf_session)

    # 4. HTTP 429 -> Rate limit message
    rate_resp = MagicMock(status_code=429)
    rl_session = MagicMock()
    rl_session.get.return_value = rate_resp
    with pytest.raises(EnergyChartsAPIError, match="rate limit"):
        fetch_raw_price_payload(target_date, session=rl_session)

    # 5. Invalid JSON
    bad_json_resp = MagicMock(status_code=200)
    bad_json_resp.json.side_effect = ValueError("No JSON")
    bj_session = MagicMock()
    bj_session.get.return_value = bad_json_resp
    with pytest.raises(EnergyChartsAPIError, match="invalid JSON"):
        fetch_raw_price_payload(target_date, session=bj_session)


def test_validate_selected_date_bounds() -> None:
    """Dates prior to DE-LU launch or >1 day ahead of reference_today are rejected."""
    ref_today = date(2026, 11, 27)
    validate_selected_date(date(2018, 10, 1), reference_today=ref_today)
    validate_selected_date(date(2026, 11, 28), reference_today=ref_today)

    with pytest.raises(ValidationError, match="precedes the DE-LU"):
        validate_selected_date(date(2018, 9, 30), reference_today=ref_today)

    with pytest.raises(ValidationError, match="too far in the future"):
        validate_selected_date(date(2026, 11, 29), reference_today=ref_today)


def test_generate_sample_german_prices_handles_dst_transitions() -> None:
    """Sample profile generator works across normal (24h), spring (23h), and autumn (25h) days."""
    normal_df = generate_sample_german_prices(date(2026, 6, 15))
    spring_dst_df = generate_sample_german_prices(date(2026, 3, 29))  # 23 hours in Berlin
    autumn_dst_df = generate_sample_german_prices(date(2026, 10, 25))  # 25 hours in Berlin

    assert len(normal_df) == 24
    assert len(spring_dst_df) == 23
    assert len(autumn_dst_df) == 25
    assert not autumn_dst_df["hour_label"].duplicated().any()
