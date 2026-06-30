"""Reusable Plotly figures for the Streamlit dashboard."""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from .algorithms import AlgorithmResult
from .channel import Network
from .config import SimulationConfig


COLORS = {
    "Proposed Pricing Game": "#059669",
    "No Pricing Selfish Game": "#d97706",
    "Fixed Power Baseline": "#4f46e5",
    "Centralized Optimum": "#db2777",
}


def topology_figure(network: Network) -> go.Figure:
    t = network.topology
    fig = go.Figure()
    for i, (tx, rx) in enumerate(zip(t.d2d_tx, t.d2d_rx)):
        fig.add_trace(
            go.Scatter(
                x=[tx[0], rx[0]], y=[tx[1], rx[1]], mode="lines",
                line={"color": "rgba(5,150,105,.4)", "width": 1},
                showlegend=False, hoverinfo="skip",
            )
        )
    fig.add_scatter(x=[t.bs[0]], y=[t.bs[1]], mode="markers", name="Base station",
                    marker={"size": 20, "symbol": "diamond", "color": "#db2777"})
    fig.add_scatter(x=[t.cellular_tx[0]], y=[t.cellular_tx[1]], mode="markers",
                    name="Cellular user", marker={"size": 13, "color": "#d97706"})
    fig.add_scatter(x=t.d2d_tx[:, 0], y=t.d2d_tx[:, 1], mode="markers",
                    name="D2D transmitter", marker={"size": 11, "color": "#059669"})
    fig.add_scatter(x=t.d2d_rx[:, 0], y=t.d2d_rx[:, 1], mode="markers",
                    name="D2D receiver", marker={"size": 10, "symbol": "x", "color": "#4f46e5"})
    fig.update_layout(template="plotly_white", title="D2D Network Topology", title_x=0.5,
                      height=520, margin=dict(l=20, r=20, t=65, b=20),
                      xaxis_title="x (m)", yaxis_title="y (m)", legend_orientation="h")
    return fig


def power_utility_figure(result: AlgorithmResult) -> go.Figure:
    users = np.arange(1, len(result.powers) + 1)
    fig = go.Figure()
    fig.add_bar(x=users, y=result.powers, name="Power (W)", marker_color="#059669")
    fig.add_scatter(x=users, y=result.summary["utilities"], name="Utility",
                    mode="lines+markers", yaxis="y2", line={"color": "#d97706"})
    fig.update_layout(template="plotly_white", title="D2D User Transmit Power and Utility", title_x=0.5,
                      height=455, xaxis_title="D2D pair",
                      yaxis_title="Power (W)", yaxis2=dict(title="Utility", overlaying="y", side="right"),
                      legend=dict(orientation="h", x=0.5, xanchor="center",
                                  y=-0.32, yanchor="top"),
                      margin=dict(l=20, r=20, t=65, b=100))
    return fig


def convergence_figures(
    result: AlgorithmResult, config: SimulationConfig
) -> dict[str, go.Figure]:
    h = result.history

    def line(y, y_label: str, chart_title: str, color: str) -> go.Figure:
        return px.line(
            x=h["iteration"], y=y,
            labels={"x": "Iteration", "y": y_label},
            template="plotly_white", title=chart_title,
        ).update_traces(line_color=color).update_layout(title_x=0.5)

    interference = line(
        h["total_interference"], "Aggregate Interference (W)", "Convergence of Aggregate Interference at the Base Station", "#db2777"
    )
    interference.add_hline(y=config.I_th, line_dash="dash", line_color="#d97706",
                           annotation_text="Interference Threshold I_th")
    return {
        "price": line(h["lambda_price"], "Normalized Price λ", "Convergence of Normalized Interference Price", "#059669"),
        "interference": interference,
        "sum_rate": line(h["sum_rate"], "Sum Rate (Mbit/s)", "Convergence of System Sum Rate", "#4f46e5"),
        "welfare": line(h["social_welfare"], "Social Welfare", "Convergence of Social Welfare", "#d97706"),
    }

def power_history_figure(result: AlgorithmResult) -> go.Figure:
    """Plot each D2D user's transmit power over pricing-game Iterations."""
    h = result.history
    powers_history = h.get("powers_history", h.get("powers", []))
    fig = go.Figure()
    if len(powers_history) == 0:
        fig.update_layout(
            template="plotly_white",
            title="Transmit Power of Each D2D User over Iterations",
            title_x=0.5,
            height=430,
            xaxis_title="Iteration",
            yaxis_title="Transmit Power p_i (W)",
        )
        return fig

    power_matrix = np.asarray(powers_history, dtype=float)
    iterations = h.get("iteration", list(range(1, power_matrix.shape[0] + 1)))
    for user_index in range(power_matrix.shape[1]):
        fig.add_trace(
            go.Scatter(
                x=iterations,
                y=power_matrix[:, user_index],
                mode="lines",
                name=f"User {user_index + 1}",
            )
        )
    fig.update_layout(
        template="plotly_white",
        title="Transmit Power of Each D2D User over Iterations",
        title_x=0.5,
        height=460,
        xaxis_title="Iteration",
        yaxis_title="Transmit Power p_i (W)",
        legend_title="",
        margin=dict(l=20, r=20, t=65, b=45),
    )
    return fig

def comparison_figure(data: pd.DataFrame, metric: str, title: str) -> go.Figure:
    fig = px.bar(data, x="method", y=metric, color="method", color_discrete_map=COLORS,
                 template="plotly_white", title=title, text_auto=".3g")
    fig.update_layout(showlegend=False, xaxis_title="", title_x=0.5, height=420)
    return fig


def sweep_figure(
    data: pd.DataFrame, x: str, y: str, title: str, log_x: bool = False
) -> go.Figure:
    fig = px.line(data, x=x, y=y, color="method", markers=True,
                  color_discrete_map=COLORS, template="plotly_white", title=title,
                  log_x=log_x)
    fig.update_layout(height=400, title_x=0.5, legend_title="")
    return fig



