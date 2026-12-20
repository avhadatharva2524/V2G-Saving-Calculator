"""Interactive Plotly visualizations for the V2G Savings Calculator Germany app.

Provides publication-grade interactive charts for:
1. Hourly day-ahead electricity prices with green charging and red discharging highlights,
2. Continuous battery State of Charge (SoC) trajectory with action-shaded intervals, and
3. Bidirectional power dispatch paired with cumulative net profit.
"""

from __future__ import annotations

from datetime import timedelta

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from utils import BatteryConfig, KPIMetrics

COLOR_CHARGE = "#10B981"  # Emerald 500
COLOR_CHARGE_BAND = "rgba(16, 185, 129, 0.14)"
COLOR_DISCHARGE = "#EF4444"  # Red 500
COLOR_DISCHARGE_BAND = "rgba(239, 68, 68, 0.14)"
COLOR_IDLE = "#CBD5E1"  # Slate 300
COLOR_PRICE_LINE = "#334155"  # Slate 700
COLOR_SOC_LINE = "#2563EB"  # Blue 600
COLOR_PROFIT_LINE = "#0F766E"  # Teal 700
COLOR_LIMIT_LINE = "#F59E0B"  # Amber 500


def create_hourly_price_chart(
    simulation_df: pd.DataFrame,
    kpis: KPIMetrics,
) -> go.Figure:
    """Build an interactive hourly electricity price chart highlighting V2G actions.

    Charging hours are highlighted in green, discharging hours in red, and idle
    hours in muted slate, overlaid with a continuous price profile curve and
    volume-weighted buy/sell reference lines.

    Args:
        simulation_df: Enriched hourly simulation DataFrame from ``calculator.py``.
        kpis: Calculated summary ``KPIMetrics``.

    Returns:
        Configured ``plotly.graph_objects.Figure``.
    """
    fig = go.Figure()

    action_styles = [
        ("Charge", "Charging Hour", COLOR_CHARGE),
        ("Discharge", "Discharging Hour", COLOR_DISCHARGE),
        ("Idle", "Idle Hour", COLOR_IDLE),
    ]

    for action_key, display_name, color in action_styles:
        subset = simulation_df.loc[simulation_df["action"] == action_key]
        if subset.empty:
            continue

        customdata = subset[
            [
                "hour_label",
                "price_eur_mwh",
                "charge_power_kw",
                "discharge_power_kw",
                "hourly_profit_eur",
            ]
        ].to_numpy()

        fig.add_trace(
            go.Bar(
                x=subset["timestamp"],
                y=subset["price_ct_kwh"],
                name=display_name,
                marker_color=color,
                marker_line_width=0.8,
                marker_line_color="rgba(15, 23, 42, 0.18)",
                opacity=0.92 if action_key != "Idle" else 0.55,
                customdata=customdata,
                hovertemplate=(
                    "<b>%{customdata[0]}</b> — "
                    f"<b>{display_name}</b><br>"
                    "Spot Price: <b>%{y:.2f} ct/kWh</b> (%{customdata[1]:.2f} €/MWh)<br>"
                    "Charge Power: %{customdata[2]:.2f} kW<br>"
                    "Discharge Power: %{customdata[3]:.2f} kW<br>"
                    "Hourly Net Cashflow: €%{customdata[4]:+.2f}"
                    "<extra></extra>"
                ),
            )
        )

    # Overlay subtle price trend line for visual continuity across all hours.
    fig.add_trace(
        go.Scatter(
            x=simulation_df["timestamp"],
            y=simulation_df["price_ct_kwh"],
            mode="lines",
            name="Spot Curve",
            line={"color": COLOR_PRICE_LINE, "width": 1.8, "shape": "spline", "smoothing": 0.4},
            hoverinfo="skip",
            showlegend=False,
        )
    )

    if kpis.energy_charged_kwh > 0:
        avg_buy_ct = kpis.avg_buy_price_eur_kwh * 100.0
        fig.add_hline(
            y=avg_buy_ct,
            line_dash="dot",
            line_color=COLOR_CHARGE,
            line_width=1.6,
            annotation_text=f"Avg Buy: {avg_buy_ct:.2f} ct/kWh",
            annotation_position="bottom right",
            annotation_font_color="#047857",
        )

    if kpis.energy_discharged_kwh > 0:
        avg_sell_ct = kpis.avg_sell_price_eur_kwh * 100.0
        fig.add_hline(
            y=avg_sell_ct,
            line_dash="dot",
            line_color=COLOR_DISCHARGE,
            line_width=1.6,
            annotation_text=f"Avg Sell: {avg_sell_ct:.2f} ct/kWh",
            annotation_position="top right",
            annotation_font_color="#B91C1C",
        )

    if (simulation_df["price_ct_kwh"] < 0).any():
        fig.add_hline(y=0.0, line_color="#475569", line_width=1.2)

    fig.update_layout(
        title={
            "text": "Hourly Day-Ahead Electricity Prices & Optimal V2G Windows (DE-LU)",
            "x": 0.0,
            "xanchor": "left",
            "font": {"size": 17},
        },
        barmode="overlay",
        bargap=0.18,
        xaxis_title="Local Time (Europe/Berlin)",
        yaxis_title="Spot Price (ct/kWh)",
        xaxis={"tickformat": "%H:%M", "showgrid": False},
        yaxis={"zeroline": True, "zerolinecolor": "rgba(100,116,139,0.3)"},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1.0,
        },
        margin={"l": 50, "r": 25, "t": 68, "b": 45},
        height=420,
        template="plotly_white",
        hovermode="closest",
    )
    return fig


def create_soc_trajectory_chart(
    simulation_df: pd.DataFrame,
    config: BatteryConfig,
) -> go.Figure:
    """Build an interactive battery State of Charge (SoC) trajectory chart.

    Plots the continuous N+1 boundary state trajectory (00:00 through 24:00)
    with green background bands during charging hours, red background bands
    during discharging hours, and safety reserve reference lines.

    Args:
        simulation_df: Enriched hourly simulation DataFrame from ``calculator.py``.
        config: ``BatteryConfig`` used for capacity and minimum SoC bounds.

    Returns:
        Configured ``plotly.graph_objects.Figure``.
    """
    fig = go.Figure()

    # Add shaded vertical time bands for active charging (green) and discharging (red).
    for row in simulation_df.itertuples(index=False):
        t_start = row.timestamp
        t_end = t_start + timedelta(hours=1)
        if row.action == "Charge":
            fig.add_vrect(
                x0=t_start,
                x1=t_end,
                fillcolor=COLOR_CHARGE_BAND,
                layer="below",
                line_width=0,
            )
        elif row.action == "Discharge":
            fig.add_vrect(
                x0=t_start,
                x1=t_end,
                fillcolor=COLOR_DISCHARGE_BAND,
                layer="below",
                line_width=0,
            )

    # Construct continuous N+1 boundary points from start of hour 0 to end of last hour.
    first_ts = simulation_df["timestamp"].iloc[0]
    last_end_ts = simulation_df["timestamp"].iloc[-1] + timedelta(hours=1)
    boundary_timestamps = [first_ts, *(simulation_df["timestamp"] + timedelta(hours=1)).tolist()]
    boundary_soc_pct = [
        float(simulation_df["soc_start_pct"].iloc[0]),
        *simulation_df["soc_end_pct"].astype(float).tolist(),
    ]
    boundary_soc_kwh = [
        float(simulation_df["soc_start_kwh"].iloc[0]),
        *simulation_df["soc_end_kwh"].astype(float).tolist(),
    ]

    fig.add_trace(
        go.Scatter(
            x=boundary_timestamps,
            y=boundary_soc_pct,
            mode="lines",
            name="Battery SoC (%)",
            line={"color": COLOR_SOC_LINE, "width": 3.0},
            fill="tozeroy",
            fillcolor="rgba(37, 99, 235, 0.07)",
            customdata=boundary_soc_kwh,
            hovertemplate=(
                "<b>%{x|%H:%M}</b><br>"
                "State of Charge: <b>%{y:.1f}%</b> (%{customdata:.2f} kWh)"
                "<extra></extra>"
            ),
        )
    )

    # Add end-of-hour action markers in green (Charge) and red (Discharge).
    end_timestamps = simulation_df["timestamp"] + timedelta(hours=1)
    charge_mask = simulation_df["action"] == "Charge"
    discharge_mask = simulation_df["action"] == "Discharge"

    if charge_mask.any():
        c_rows = simulation_df.loc[charge_mask]
        fig.add_trace(
            go.Scatter(
                x=end_timestamps.loc[charge_mask],
                y=c_rows["soc_end_pct"],
                mode="markers",
                name="Charging Interval",
                marker={
                    "color": COLOR_CHARGE,
                    "size": 10,
                    "symbol": "triangle-up",
                    "line": {"width": 1, "color": "#065F46"},
                },
                customdata=c_rows[["soc_end_kwh", "energy_charged_kwh"]].to_numpy(),
                hovertemplate=(
                    "<b>End of Charging Hour (%{x|%H:%M})</b><br>"
                    "SoC: <b>%{y:.1f}%</b> (%{customdata[0]:.2f} kWh)<br>"
                    "Grid Energy Charged: +%{customdata[1]:.2f} kWh"
                    "<extra></extra>"
                ),
            )
        )

    if discharge_mask.any():
        d_rows = simulation_df.loc[discharge_mask]
        fig.add_trace(
            go.Scatter(
                x=end_timestamps.loc[discharge_mask],
                y=d_rows["soc_end_pct"],
                mode="markers",
                name="Discharging Interval",
                marker={
                    "color": COLOR_DISCHARGE,
                    "size": 10,
                    "symbol": "triangle-down",
                    "line": {"width": 1, "color": "#991B1B"},
                },
                customdata=d_rows[["soc_end_kwh", "energy_discharged_kwh"]].to_numpy(),
                hovertemplate=(
                    "<b>End of Discharging Hour (%{x|%H:%M})</b><br>"
                    "SoC: <b>%{y:.1f}%</b> (%{customdata[0]:.2f} kWh)<br>"
                    "Grid Energy Discharged: -%{customdata[1]:.2f} kWh"
                    "<extra></extra>"
                ),
            )
        )

    # Safety floor and capacity ceiling lines.
    fig.add_hline(
        y=config.min_soc_pct,
        line_dash="dash",
        line_color=COLOR_LIMIT_LINE,
        line_width=1.8,
        annotation_text=f"Min SoC Reserve ({config.min_soc_pct:.0f}% / {config.min_soc_kwh:.1f} kWh)",
        annotation_position="bottom left",
        annotation_font_color="#B45309",
    )
    fig.add_hline(
        y=100.0,
        line_dash="dot",
        line_color="#94A3B8",
        line_width=1.2,
        annotation_text=f"Max Capacity (100% / {config.capacity_kwh:.1f} kWh)",
        annotation_position="top left",
        annotation_font_color="#64748B",
    )

    fig.update_layout(
        title={
            "text": "Battery State of Charge (SoC) Trajectory & Operating Envelope",
            "x": 0.0,
            "xanchor": "left",
            "font": {"size": 17},
        },
        xaxis_title="Local Time (Europe/Berlin)",
        yaxis_title="State of Charge (%)",
        xaxis={"range": [first_ts, last_end_ts], "tickformat": "%H:%M", "showgrid": False},
        yaxis={"range": [0, 108]},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1.0,
        },
        margin={"l": 50, "r": 25, "t": 68, "b": 45},
        height=400,
        template="plotly_white",
        hovermode="x unified",
    )
    return fig


def create_dispatch_and_profit_chart(simulation_df: pd.DataFrame) -> go.Figure:
    """Create a dual-axis chart of bidirectional power flow and cumulative profit.

    Args:
        simulation_df: Enriched hourly simulation DataFrame from ``calculator.py``.

    Returns:
        Configured dual-axis ``plotly.graph_objects.Figure``.
    """
    fig = make_subplots(specs=[[{"secondary_y": True}]])

    fig.add_trace(
        go.Bar(
            x=simulation_df["timestamp"],
            y=-simulation_df["charge_power_kw"],
            name="Charging Power (Grid Import)",
            marker_color=COLOR_CHARGE,
            opacity=0.88,
            hovertemplate="<b>%{x|%H:%M}</b><br>Grid Import: %{y:.2f} kW<extra></extra>",
        ),
        secondary_y=False,
    )

    fig.add_trace(
        go.Bar(
            x=simulation_df["timestamp"],
            y=simulation_df["discharge_power_kw"],
            name="Discharging Power (V2G Export)",
            marker_color=COLOR_DISCHARGE,
            opacity=0.88,
            hovertemplate="<b>%{x|%H:%M}</b><br>V2G Export: +%{y:.2f} kW<extra></extra>",
        ),
        secondary_y=False,
    )

    fig.add_trace(
        go.Scatter(
            x=simulation_df["timestamp"],
            y=simulation_df["cumulative_profit_eur"],
            mode="lines+markers",
            name="Cumulative Profit (€)",
            line={"color": COLOR_PROFIT_LINE, "width": 2.6},
            marker={"size": 6, "color": COLOR_PROFIT_LINE},
            hovertemplate=(
                "<b>%{x|%H:%M}</b><br>Cumulative Profit: <b>€%{y:+.2f}</b><extra></extra>"
            ),
        ),
        secondary_y=True,
    )

    fig.update_layout(
        title={
            "text": "Bidirectional Power Dispatch (kW) & Cumulative Arbitrage Cashflow (€)",
            "x": 0.0,
            "xanchor": "left",
            "font": {"size": 17},
        },
        barmode="relative",
        bargap=0.22,
        xaxis={"title": "Local Time (Europe/Berlin)", "tickformat": "%H:%M", "showgrid": False},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1.0,
        },
        margin={"l": 50, "r": 50, "t": 68, "b": 45},
        height=390,
        template="plotly_white",
        hovermode="x unified",
    )
    fig.update_yaxes(title_text="Grid Power Flow (kW)", secondary_y=False)
    fig.update_yaxes(
        title_text="Cumulative Net Profit (€)",
        tickprefix="€",
        showgrid=False,
        secondary_y=True,
    )
    return fig
