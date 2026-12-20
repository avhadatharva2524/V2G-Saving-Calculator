"""Streamlit entrypoint for the V2G Savings Calculator Germany web application.

Connects live German day-ahead spot electricity prices from the Fraunhofer ISE
Energy-Charts API (bidding zone DE-LU) with a Mixed-Integer Linear Programming
(MILP) V2G battery optimizer, interactive Plotly visualizations, KPI cards, and
CSV report export.
"""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import streamlit as st

from calculator import calculate_simulation_results
from charts import (
    create_dispatch_and_profit_chart,
    create_hourly_price_chart,
    create_soc_trajectory_chart,
)
from data_loader import (
    generate_sample_german_prices,
    load_german_electricity_prices,
)
from optimizer import optimize_v2g_schedule
from utils import (
    BIDDING_ZONE,
    BatteryConfig,
    DataNotAvailableError,
    EnergyChartsAPIError,
    KPIMetrics,
    MIN_SUPPORTED_DATE,
    ValidationError,
    build_export_dataframe,
    configure_logging,
    current_german_date,
    dataframe_to_csv_bytes,
    format_eur,
    format_kwh,
    format_price_ct,
    get_logger,
    validate_battery_config,
)

configure_logging()
logger = get_logger("app")

EV_PRESETS: dict[str, dict[str, float]] = {
    "Custom Configuration": {
        "capacity_kwh": 60.0,
        "charger_power_kw": 11.0,
        "charge_eff_pct": 92.0,
        "discharge_eff_pct": 92.0,
    },
    "Renault 5 E-Tech V2G (52 kWh / 11 kW AC)": {
        "capacity_kwh": 52.0,
        "charger_power_kw": 11.0,
        "charge_eff_pct": 92.0,
        "discharge_eff_pct": 91.0,
    },
    "VW ID.4 Pro Bidirectional (77 kWh / 11 kW DC)": {
        "capacity_kwh": 77.0,
        "charger_power_kw": 11.0,
        "charge_eff_pct": 94.0,
        "discharge_eff_pct": 93.0,
    },
    "Hyundai IONIQ 5 (77.4 kWh / 11 kW)": {
        "capacity_kwh": 77.4,
        "charger_power_kw": 11.0,
        "charge_eff_pct": 93.0,
        "discharge_eff_pct": 92.0,
    },
    "BMW Neue Klasse iX3 V2G (80 kWh / 22 kW)": {
        "capacity_kwh": 80.0,
        "charger_power_kw": 22.0,
        "charge_eff_pct": 94.0,
        "discharge_eff_pct": 94.0,
    },
}


def inject_custom_styles() -> None:
    """Apply subtle, responsive styling for KPI cards and status badges."""
    st.markdown(
        """
        <style>
        div[data-testid="stMetric"] {
            background-color: rgba(248, 250, 252, 0.85);
            border: 1px solid rgba(148, 163, 184, 0.28);
            border-radius: 12px;
            padding: 14px 16px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }
        .status-strip {
            display: flex;
            flex-wrap: wrap;
            gap: 10px;
            margin-bottom: 1rem;
            align-items: center;
        }
        .badge {
            display: inline-block;
            padding: 4px 10px;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 600;
        }
        .badge-live {
            background-color: rgba(16, 185, 129, 0.14);
            color: #065F46;
            border: 1px solid rgba(16, 185, 129, 0.35);
        }
        .badge-demo {
            background-color: rgba(245, 158, 11, 0.14);
            color: #92400E;
            border: 1px solid rgba(245, 158, 11, 0.35);
        }
        .badge-neutral {
            background-color: rgba(59, 130, 246, 0.10);
            color: #1E40AF;
            border: 1px solid rgba(59, 130, 246, 0.25);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar() -> tuple[date, str, BatteryConfig | None, str | None]:
    """Render sidebar inputs and return validated parameters.

    Returns:
        Tuple of ``(selected_date, data_mode, battery_config, validation_error_msg)``.
    """
    today_de = current_german_date()
    default_date = today_de - timedelta(days=1)
    max_date = today_de + timedelta(days=1)

    with st.sidebar:
        st.header("⚙️ Simulation Controls")

        st.subheader("1. Market Date & Source")
        selected_date = st.date_input(
            "German Spot Market Date",
            value=default_date,
            min_value=MIN_SUPPORTED_DATE,
            max_value=max_date,
            help=(
                "Select any date since 2018-10-01 for the Germany-Luxembourg (DE-LU) "
                "day-ahead bidding zone. Tomorrow's prices are published around 13:00 CET."
            ),
        )

        if "force_demo_mode" not in st.session_state:
            st.session_state["force_demo_mode"] = False

        default_mode_idx = 1 if st.session_state["force_demo_mode"] else 0
        data_mode = st.radio(
            "Price Data Source",
            options=[
                "Live Fraunhofer ISE API (DE-LU)",
                "Offline Synthetic Demo Profile",
            ],
            index=default_mode_idx,
            help=(
                "Fetches official EPEX SPOT / SMARD day-ahead prices from "
                "api.energy-charts.info, or uses a deterministic German duck-curve profile."
            ),
        )
        if data_mode.startswith("Live"):
            st.session_state["force_demo_mode"] = False

        st.divider()
        st.subheader("2. Vehicle & Charger Specs")
        preset_name = st.selectbox(
            "Vehicle Preset",
            options=list(EV_PRESETS.keys()),
            index=0,
            help="Choose a reference bidirectional EV or customize every parameter below.",
        )
        preset = EV_PRESETS[preset_name]

        capacity_kwh = st.number_input(
            "Battery Capacity (kWh)",
            min_value=5.0,
            max_value=250.0,
            value=float(preset["capacity_kwh"]),
            step=1.0,
            help="Total usable nominal capacity of the EV traction battery.",
        )
        charger_power_kw = st.number_input(
            "Bidirectional Charger Power (kW)",
            min_value=1.0,
            max_value=150.0,
            value=float(preset["charger_power_kw"]),
            step=0.5,
            help="Maximum charging and V2G discharging power of the wallbox.",
        )

        col_eff1, col_eff2 = st.columns(2)
        with col_eff1:
            charge_eff_pct = st.slider(
                "Charge Eff. (%)",
                min_value=50,
                max_value=100,
                value=int(preset["charge_eff_pct"]),
                step=1,
                help="AC-to-battery charging conversion efficiency.",
            )
        with col_eff2:
            discharge_eff_pct = st.slider(
                "Discharge Eff. (%)",
                min_value=50,
                max_value=100,
                value=int(preset["discharge_eff_pct"]),
                step=1,
                help="Battery-to-AC grid discharging conversion efficiency.",
            )

        st.divider()
        st.subheader("3. State of Charge Limits")
        min_soc_pct = float(
            st.slider(
                "Minimum SoC Reserve (%)",
                min_value=0,
                max_value=90,
                value=20,
                step=5,
                help="Safety battery floor preserved at all times for unplanned trips.",
            )
        )
        initial_soc_pct = float(
            st.slider(
                "Initial SoC at 00:00 (%)",
                min_value=0,
                max_value=100,
                value=max(50, int(min_soc_pct)),
                step=5,
                help="Starting battery State of Charge at midnight.",
            )
        )

        with st.expander("Advanced Arbitrage Settings"):
            enforce_final_soc = st.checkbox(
                "Energy-neutral cycle (End SoC ≥ Initial SoC)",
                value=True,
                help=(
                    "When enabled, the optimizer restores the battery to at least its "
                    "initial SoC by 24:00 so pre-existing stored energy is not counted "
                    "as free revenue."
                ),
            )
            degradation_cost = st.number_input(
                "Battery Wear Hurdle (€/kWh throughput)",
                min_value=0.00,
                max_value=0.25,
                value=0.00,
                step=0.01,
                format="%.2f",
                help=(
                    "Optional minimum marginal spread per kWh of cell throughput "
                    "required before cycling the battery."
                ),
            )

    if not isinstance(selected_date, date):
        return default_date, data_mode, None, "Please select a valid single calendar date."

    candidate_config = BatteryConfig(
        capacity_kwh=float(capacity_kwh),
        charger_power_kw=float(charger_power_kw),
        charge_efficiency=charge_eff_pct / 100.0,
        discharge_efficiency=discharge_eff_pct / 100.0,
        initial_soc_pct=initial_soc_pct,
        min_soc_pct=min_soc_pct,
        enforce_final_soc=enforce_final_soc,
        degradation_cost_eur_kwh=float(degradation_cost),
    )

    try:
        validate_battery_config(candidate_config)
    except ValidationError as exc:
        return selected_date, data_mode, None, str(exc)

    return selected_date, data_mode, candidate_config, None


def render_kpi_cards(kpis: KPIMetrics, config: BatteryConfig) -> None:
    """Display the 8 portfolio KPI cards across two responsive 4-column rows."""
    row1 = st.columns(4)
    profit_delta = (
        f"{kpis.charging_hours}h buy / {kpis.discharging_hours}h sell"
        if (kpis.charging_hours + kpis.discharging_hours) > 0
        else "No profitable spread"
    )
    row1[0].metric(
        label="Net V2G Profit",
        value=format_eur(kpis.net_profit_eur, signed=True),
        delta=profit_delta,
        delta_color="normal" if kpis.net_profit_eur >= 0 else "inverse",
        help="Total V2G electricity sales revenue minus grid charging cost (and optional wear hurdle).",
    )
    row1[1].metric(
        label="Selling Revenue",
        value=format_eur(kpis.selling_revenue_eur),
        help="Gross revenue earned by exporting energy back to the grid during peak hours.",
    )
    row1[2].metric(
        label="Charging Cost",
        value=format_eur(kpis.charging_cost_eur),
        help="Total wholesale electricity cost paid when charging from the grid.",
    )
    row1[3].metric(
        label="Estimated Battery Cycles",
        value=f"{kpis.estimated_battery_cycles:.2f} EFC",
        help=(
            f"Equivalent Full Cycles relative to the {config.capacity_kwh:.1f} kWh pack "
            f"(Round-trip efficiency: {kpis.round_trip_efficiency_pct:.1f}%)."
        ),
    )

    row2 = st.columns(4)
    row2[0].metric(
        label="Energy Charged",
        value=format_kwh(kpis.energy_charged_kwh),
        help="Total AC electricity drawn from the grid during green charging hours.",
    )
    row2[1].metric(
        label="Energy Discharged",
        value=format_kwh(kpis.energy_discharged_kwh),
        help="Total AC electricity injected into the grid during red discharging hours.",
    )
    row2[2].metric(
        label="Average Buy Price",
        value=(
            format_price_ct(kpis.avg_buy_price_eur_kwh)
            if kpis.energy_charged_kwh > 0
            else "—"
        ),
        help="Volume-weighted mean wholesale spot price paid during charging hours.",
    )
    row2[3].metric(
        label="Average Sell Price",
        value=(
            format_price_ct(kpis.avg_sell_price_eur_kwh)
            if kpis.energy_discharged_kwh > 0
            else "—"
        ),
        help="Volume-weighted mean wholesale spot price captured during discharging hours.",
    )


def main() -> None:
    """Run the Streamlit V2G Savings Calculator Germany application."""
    st.set_page_config(
        page_title="V2G Savings Calculator Germany",
        page_icon="⚡",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_styles()

    st.title("⚡ V2G Savings Calculator Germany")
    st.caption(
        "Day-Ahead Bidirectional EV Arbitrage Simulator • Fraunhofer ISE Energy-Charts "
        f"(`{BIDDING_ZONE}` Spot Market) • MILP Optimal Dispatch"
    )

    selected_date, data_mode, config, config_error = render_sidebar()

    if config_error or config is None:
        st.error(f"**Invalid Battery Configuration:** {config_error}")
        st.info(
            "Adjust the State of Charge or battery parameters in the sidebar so that "
            "**Initial SoC ≥ Minimum SoC** and all values are within valid bounds."
        )
        return

    # Load electricity price series with graceful error recovery.
    use_live_api = data_mode.startswith("Live")
    is_demo_data = not use_live_api

    if use_live_api:
        try:
            with st.spinner(
                f"Fetching German day-ahead spot prices for {selected_date.isoformat()}…"
            ):
                price_df = load_german_electricity_prices(target_date=selected_date)
        except DataNotAvailableError as exc:
            st.warning(f"**Market Data Not Yet Published:** {exc}")
            col_btn, _ = st.columns([1, 3])
            if col_btn.button("Preview with Synthetic German Profile", type="primary"):
                st.session_state["force_demo_mode"] = True
                st.rerun()
            return
        except (EnergyChartsAPIError, ValidationError) as exc:
            st.error(f"**Unable to Load Live Energy-Charts Data:** {exc}")
            col_btn, _ = st.columns([1, 3])
            if col_btn.button("Switch to Offline Demo Profile", type="primary"):
                st.session_state["force_demo_mode"] = True
                st.rerun()
            return
    else:
        price_df = generate_sample_german_prices(target_date=selected_date)

    # Optimize V2G schedule and calculate KPIs.
    try:
        opt_result = optimize_v2g_schedule(price_df=price_df, config=config)
        simulation_df, kpis = calculate_simulation_results(
            schedule_df=opt_result.schedule_df,
            config=config,
        )
    except (ValidationError, RuntimeError) as exc:
        logger.exception("Simulation failed for date=%s", selected_date.isoformat())
        st.error(f"**Optimization Error:** {exc}")
        return

    # Render status badge strip and market overview bar.
    min_ct = float(simulation_df["price_ct_kwh"].min())
    max_ct = float(simulation_df["price_ct_kwh"].max())
    mean_ct = float(simulation_df["price_ct_kwh"].mean())
    spread_ct = max_ct - min_ct
    badge_class = "badge-demo" if is_demo_data else "badge-live"
    source_label = str(simulation_df["data_source"].iloc[0])

    st.markdown(
        f"""
        <div class="status-strip">
            <span class="badge {badge_class}">{source_label}</span>
            <span class="badge badge-neutral">Date: {selected_date.isoformat()} ({len(simulation_df)}h)</span>
            <span class="badge badge-neutral">Round-Trip Eff.: {kpis.round_trip_efficiency_pct:.1f}%</span>
            <span class="badge badge-neutral">Spot Range: {min_ct:.2f} – {max_ct:.2f} ct/kWh (Mean {mean_ct:.2f} ct/kWh, Spread {spread_ct:.2f} ct/kWh)</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Top header row with KPI section title and prominent CSV download button.
    header_col, download_col = st.columns([3.4, 1.0])
    with header_col:
        st.subheader("Key Performance Indicators")
    with download_col:
        csv_bytes = dataframe_to_csv_bytes(simulation_df)
        csv_filename = f"v2g_simulation_DE_LU_{selected_date.isoformat()}.csv"
        st.download_button(
            label="📥 Download CSV Report",
            data=csv_bytes,
            file_name=csv_filename,
            mime="text/csv",
            use_container_width=True,
            help="Download the full hourly V2G dispatch, SoC, and cashflow report as CSV.",
        )

    render_kpi_cards(kpis=kpis, config=config)

    if kpis.charging_hours == 0 and kpis.discharging_hours == 0:
        st.info(
            "ℹ️ **Battery Kept Idle Today:** After accounting for the "
            f"**{kpis.round_trip_efficiency_pct:.1f}%** round-trip conversion efficiency "
            "(and any configured wear hurdle), today's intraday spot price spread is too "
            "narrow to generate positive net profit. Staying idle avoids unnecessary losses."
        )

    st.divider()

    # Interactive visual analytics.
    price_fig = create_hourly_price_chart(simulation_df=simulation_df, kpis=kpis)
    st.plotly_chart(price_fig, use_container_width=True)

    soc_fig = create_soc_trajectory_chart(simulation_df=simulation_df, config=config)
    st.plotly_chart(soc_fig, use_container_width=True)

    tab_dispatch, tab_table = st.tabs(
        ["🔋 Power Dispatch & Cumulative Cashflow", "📋 Hourly Simulation Schedule"]
    )
    with tab_dispatch:
        dispatch_fig = create_dispatch_and_profit_chart(simulation_df=simulation_df)
        st.plotly_chart(dispatch_fig, use_container_width=True)

    with tab_table:
        display_df = build_export_dataframe(simulation_df)
        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "timestamp_local": st.column_config.TextColumn("Timestamp (Local)"),
                "hour": st.column_config.TextColumn("Hour"),
                "action": st.column_config.TextColumn("Action"),
                "spot_price_eur_mwh": st.column_config.NumberColumn(
                    "Price (€/MWh)", format="%.2f"
                ),
                "spot_price_ct_kwh": st.column_config.NumberColumn(
                    "Price (ct/kWh)", format="%.2f"
                ),
                "charge_power_kw": st.column_config.NumberColumn(
                    "Charge (kW)", format="%.2f"
                ),
                "discharge_power_kw": st.column_config.NumberColumn(
                    "Discharge (kW)", format="%.2f"
                ),
                "soc_end_pct": st.column_config.ProgressColumn(
                    "End SoC (%)", min_value=0, max_value=100, format="%.1f%%"
                ),
                "charging_cost_eur": st.column_config.NumberColumn(
                    "Cost (€)", format="€%.2f"
                ),
                "selling_revenue_eur": st.column_config.NumberColumn(
                    "Revenue (€)", format="€%.2f"
                ),
                "net_hourly_profit_eur": st.column_config.NumberColumn(
                    "Net Hourly (€)", format="€%+.2f"
                ),
                "cumulative_profit_eur": st.column_config.NumberColumn(
                    "Cumulative (€)", format="€%+.2f"
                ),
            },
        )

    st.caption(
        "Data attribution: Public day-ahead wholesale spot prices (`DE-LU`) provided by "
        "[Fraunhofer ISE Energy-Charts](https://api.energy-charts.info) / Bundesnetzagentur "
        "SMARD.de under CC BY 4.0. Wholesale simulation excludes household grid fees, "
        "taxes, and aggregator margins."
    )


if __name__ == "__main__":
    main()
