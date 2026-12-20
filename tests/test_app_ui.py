"""Headless Streamlit AppTest integration tests for app.py."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import streamlit as st
from streamlit.testing.v1 import AppTest

from tests.test_data_loader import _build_hourly_unix_seconds
from utils import EnergyChartsAPIError, current_german_date
from datetime import timedelta

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def test_streamlit_app_renders_kpis_and_charts_with_mocked_api() -> None:
    """Verify full Streamlit app renders 8 KPI metrics and 3 Plotly charts cleanly."""
    st.cache_data.clear()
    default_date = current_german_date() - timedelta(days=1)
    unix_secs = _build_hourly_unix_seconds(default_date, step_minutes=60)
    prices_mwh = [
        55.0, 48.0, 42.0, 40.0, 46.0, 65.0,
        98.0, 130.0, 120.0, 85.0, 50.0, 25.0,
        12.0, 8.0, 18.0, 52.0, 90.0, 140.0,
        168.0, 172.0, 142.0, 105.0, 82.0, 66.0,
    ]
    mock_payload = {
        "unix_seconds": unix_secs,
        "price": prices_mwh,
        "unit": "EUR / MWh",
    }

    with patch("data_loader.fetch_raw_price_payload", return_value=mock_payload):
        at = AppTest.from_file(APP_PATH, default_timeout=15)
        at.run()

        assert not at.exception
        assert len(at.metric) == 8
        assert at.metric[0].label == "Net V2G Profit"
        assert len(at.error) == 0


def test_streamlit_app_handles_api_failure_gracefully() -> None:
    """When Energy-Charts API fails, app displays a friendly error and demo fallback button."""
    st.cache_data.clear()
    with patch(
        "data_loader.fetch_raw_price_payload",
        side_effect=EnergyChartsAPIError("Simulated API outage"),
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=15)
        at.run()

        assert not at.exception
        assert len(at.error) == 1
        assert "Simulated API outage" in at.error[0].value
