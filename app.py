"""Streamlit dashboard for the D2D interference-pricing game."""

import json
from dataclasses import asdict

import numpy as np
import pandas as pd
import streamlit as st

from src.config import SimulationConfig
from src.experiments import (
    compare_methods,
    comparison_dataframe,
    config_dataframe,
    sweep_interference_threshold,
    sweep_num_users,
)
from src.plotting import (
    comparison_figure,
    convergence_figures,
    power_history_figure,
    power_utility_figure,
    sweep_figure,
    topology_figure,
)


st.set_page_config(
    page_title="D2D Spectrum Sharing Game Simulator",
    page_icon="📡",
    layout="wide",
)

st.markdown(
    """
    <style>
      .stApp,
      [data-testid="stAppViewContainer"] {
        background: #ffffff;
        color: #111827;
      }
      [data-testid="stHeader"] {
        background: rgba(255, 255, 255, .95);
      }
      [data-testid="stSidebar"] {
        background: #f8fafc;
        border-right: 1px solid #e2e8f0;
      }
      .stApp p,
      .stApp label,
      .stApp h1,
      .stApp h2,
      .stApp h3,
      [data-testid="stMetricLabel"],
      [data-testid="stMetricValue"] {
        color: #111827;
      }
      [data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #dbe3ec;
        box-shadow: 0 2px 8px rgba(15, 23, 42, .06);
        padding: 15px;
        border-radius: 14px;
      }
      .hero {padding: 1.0rem 0 1.4rem 0}
      .hero h1 {font-size: 2.35rem; margin-bottom: .2rem}
      .muted {color: #475569}
    </style>
    <div class="hero">
      <h1>📡 D2D Spectrum Sharing Game Simulator</h1>
      <div class="muted">Distributed Power Control Game for D2D Spectrum Sharing Based on Interference Pricing</div>
    </div>
    """,
    unsafe_allow_html=True,
)


def sidebar_config() -> SimulationConfig:
    with st.sidebar:
        st.header("Simulation Parameters")
        n = st.slider("Number of D2D Pairs N", 2, 20, 8)
        p_max = st.slider("Maximum Power P_max (W)", 0.02, 1.0, 0.2, 0.01)
        p_c = st.slider("Cellular User Power P_c (W)", 0.01, 1.0, 0.2, 0.01)
        bandwidth = st.slider("Bandwidth B (MHz)", 0.1, 10.0, 1.0, 0.1)
        noise_exp = st.slider("Noise Power log10(sigma^2)", -14.0, -7.0, -10.0, 0.25)
        cost = st.slider("Power Cost c_p", 0.0, 10.0, 2.0, 0.1)
        threshold_exp = st.slider("Interference Threshold log10(I_th)", -13.0, -7.0, -9.7, 0.1)
        eta_exp = st.slider("Normalized Price Step Size log10(eta)", -4.0, 0.0, -1.5, 0.1)
        beta = st.slider("Response Damping beta", 0.05, 1.0, 0.25, 0.05)
        max_iter = st.slider("Maximum Iterations", 100, 5000, 3000, 100)
        st.caption("The price is updated according to relative interference I/I_th; eta is usually set between 0.01 and 0.1.")
        alpha = st.slider("Path-Loss Exponent alpha", 2.0, 5.0, 3.5, 0.1)
        seed = st.number_input("Random Seed", 0, 100000, 42)
        st.caption("After parameters are changed, all main-page results are automatically recomputed using the same channel realization.")
    return SimulationConfig(
        N=n,
        P_max=p_max,
        P_c=p_c,
        B=bandwidth,
        sigma2=10.0**noise_exp,
        c_p=cost,
        I_th=10.0**threshold_exp,
        eta=10.0**eta_exp,
        beta=beta,
        max_iter=max_iter,
        alpha=alpha,
        seed=int(seed),
    ).validated()


@st.cache_data(show_spinner=False)
def cached_comparison(config_values: tuple):
    config = SimulationConfig(**dict(config_values))
    return compare_methods(config)


config = sidebar_config()

with st.sidebar:
    st.divider()
    st.subheader("Export Simulation Parameters")
    st.caption("Export the complete parameter set from the sidebar for saving and reproducibility.")
    config_export = config_dataframe(config)
    st.download_button(
        "Download Parameters CSV",
        config_export.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"simulation_config_seed_{config.seed}.csv",
        mime="text/csv",
        key="export_config_csv",
        use_container_width=True,
    )
    st.download_button(
        "Download Parameters JSON",
        json.dumps(asdict(config), ensure_ascii=False, indent=2).encode("utf-8"),
        file_name=f"simulation_config_seed_{config.seed}.json",
        mime="application/json",
        key="export_config_json",
        use_container_width=True,
    )

network, results = cached_comparison(tuple(asdict(config).items()))
pricing = results["Proposed Pricing Game"]
comparison = comparison_dataframe(results)

overview_tab, convergence_tab, comparison_tab, sensitivity_tab, notes_tab = st.tabs(
    ["System Overview", "Convergence Process", "Method Comparison", "Sensitivity Analysis", "Report Notes"]
)

with overview_tab:
    st.subheader("Network and Equilibrium Results")
    left, right = st.columns([1.15, 1])
    with left:
        st.plotly_chart(topology_figure(network), use_container_width=True)
    with right:
        cards = st.columns(3)
        cards[0].metric("Sum Rate", f"{pricing.summary['sum_rate']:.3f} Mbit/s")
        cards[1].metric("Social Welfare", f"{pricing.summary['social_welfare']:.3f}")
        cards[2].metric("Normalized Price λ", f"{pricing.lambda_price:.3f}")
        cards = st.columns(3)
        cards[0].metric("Aggregate Interference", f"{pricing.summary['total_interference']:.3e} W")
        cards[1].metric("Interference Threshold", f"{config.I_th:.3e} W")
        cards[2].metric(
            "Constraint Status", "Satisfied" if pricing.summary["constraint_satisfied"] else "Exceeded"
        )
        st.plotly_chart(power_utility_figure(pricing), use_container_width=True)

with convergence_tab:
    st.subheader("Convergence Trajectories of the Distributed Pricing Game")
    status = "Converged" if pricing.converged else "Reached the Iteration Limit"
    st.info(f"{status}; executed {pricing.iterations} iterations.")
    figures = convergence_figures(pricing, config)
    c1, c2 = st.columns(2)
    c1.plotly_chart(figures["price"], use_container_width=True)
    c2.plotly_chart(figures["interference"], use_container_width=True)
    c1, c2 = st.columns(2)
    c1.plotly_chart(figures["sum_rate"], use_container_width=True)
    c2.plotly_chart(figures["welfare"], use_container_width=True)
    st.plotly_chart(power_history_figure(pricing), use_container_width=True)

with comparison_tab:
    st.subheader("Four Power-Control Methods")
    display = comparison.copy()
    display["total_interference"] = display["total_interference"].map(lambda x: f"{x:.3e}")
    display["average_power"] = display["average_power"].map(lambda x: f"{x:.4f}")
    st.dataframe(display, use_container_width=True, hide_index=True)
    c1, c2 = st.columns(2)
    c1.plotly_chart(
        comparison_figure(comparison, "sum_rate", "Sum Rate Comparison"),
        use_container_width=True,
    )
    c2.plotly_chart(
        comparison_figure(comparison, "social_welfare", "Social Welfare Comparison"),
        use_container_width=True,
    )
    c1, c2 = st.columns(2)
    c1.plotly_chart(
        comparison_figure(comparison, "total_interference", "Aggregate Interference at the Base Station"),
        use_container_width=True,
    )
    c2.plotly_chart(
        comparison_figure(comparison, "average_power", "Average D2D Power"),
        use_container_width=True,
    )
    st.download_button(
        "Download Method Comparison CSV",
        comparison.to_csv(index=False).encode("utf-8-sig"),
        "method_comparison.csv",
        "text/csv",
    )

with sensitivity_tab:
    st.subheader("Parameter Sensitivity Analysis")
    st.caption("The interference threshold is scanned from 1e-12 to 5e-11 W, covering both active and inactive constraint regions.")
    if st.button("Run Sensitivity Sweep", type="primary"):
        with st.spinner("Computing user-scale and interference-threshold sweeps..."):
            user_data = sweep_num_users(config, range(2, 21, 2))
            thresholds = np.array(
                [1e-12, 2e-12, 5e-12, 8e-12, 1e-11, 1.2e-11, 1.5e-11, 2e-11, 5e-11],
                dtype=float,
            )
            threshold_data = sweep_interference_threshold(config, thresholds)
            st.session_state["user_sweep"] = user_data
            st.session_state["threshold_sweep"] = threshold_data
    if (
        "threshold_sweep" in st.session_state
        and "final_lambda" not in st.session_state["threshold_sweep"].columns
    ):
        st.session_state.pop("user_sweep", None)
        st.session_state.pop("threshold_sweep", None)
        st.info("The sensitivity-analysis configuration has been updated. Please rerun the sweep.")
    if "user_sweep" in st.session_state:
        user_data = st.session_state["user_sweep"]
        threshold_data = st.session_state["threshold_sweep"]
        c1, c2 = st.columns(2)
        c1.plotly_chart(
            sweep_figure(user_data, "N", "sum_rate", "Number of Users vs. Sum Rate"),
            use_container_width=True,
        )
        c2.plotly_chart(
            sweep_figure(user_data, "N", "total_interference", "Number of Users vs. Aggregate Interference"),
            use_container_width=True,
        )
        c1, c2 = st.columns(2)
        c1.plotly_chart(
            sweep_figure(
                threshold_data, "I_th", "sum_rate", "Figure 3(a). Interference Threshold vs. Sum Rate", True
            ),
            use_container_width=True,
        )
        c2.plotly_chart(
            sweep_figure(
                threshold_data,
                "I_th",
                "social_welfare",
                "Interference Threshold vs. Social Welfare",
                True,
            ),
            use_container_width=True,
        )
        c1, c2 = st.columns(2)
        threshold_interference_figure = sweep_figure(
            threshold_data,
            "I_th",
            "total_interference",
            "Interference Threshold vs. Actual Aggregate Interference",
            True,
        )
        threshold_interference_figure.update_yaxes(type="log")
        scanned_thresholds = np.sort(threshold_data["I_th"].unique())
        threshold_interference_figure.add_scatter(
            x=scanned_thresholds,
            y=scanned_thresholds,
            mode="lines",
            name="I_th Constraint Line",
            line=dict(color="#64748b", dash="dash"),
        )
        c1.plotly_chart(threshold_interference_figure, use_container_width=True)

        proposed_threshold_data = threshold_data[
            threshold_data["method"] == "Proposed Pricing Game"
        ]
        c2.plotly_chart(
            sweep_figure(
                proposed_threshold_data,
                "I_th",
                "final_lambda",
                "Interference Threshold vs. Final Normalized Price of the Proposed Method",
                True,
            ),
            use_container_width=True,
        )

        csv_data = pd.concat(
            [
                user_data.assign(sweep="number_of_users"),
                threshold_data.assign(sweep="interference_threshold"),
            ],
            ignore_index=True,
        )
        st.download_button(
            "Download Sensitivity Analysis CSV",
            csv_data.to_csv(index=False).encode("utf-8-sig"),
            "sensitivity_analysis.csv",
            "text/csv",
        )

with notes_tab:
    st.subheader("Report-Ready Notes")
    st.markdown(
        r"""
        **Research question.** When cellular uplink transmission and multiple D2D links reuse the same spectrum,
        each D2D user independently chooses its transmit power. If users only pursue their own rates, they may
        create excessive interference at the base station.

        **Utility function.**
        \[
        U_i=B\log_2(1+\mathrm{SINR}_i)-c_p p_i-\lambda\frac{g_{iB}p_i}{I_{\mathrm{th}}}
        \]
        The base station uses the normalized price \(\lambda\) to internalize interference externalities. Each user
        performs a best response based on the current interference and price, and the price is updated by
        \(\lambda^{t+1}=[\lambda^t+\eta(I^t/I_{\mathrm{th}}-1)]_+\).

        **Algorithm relationship.** The no-pricing game sets \(\lambda=0\); the fixed-power baseline sets
        \(p_i=P_{\max}/2\); the centralized method uses SLSQP to directly maximize social welfare under the
        interference constraint and serves as a performance upper-bound reference.

        **Writing guidance.** Compare sum rate, social welfare, average power, and whether the interference
        constraint is satisfied. Then combine the number-of-users and interference-threshold sweeps to discuss
        the tradeoff among system load, regulatory strictness, and performance. A fixed random seed keeps the
        figures and experiments reproducible.
        """
    )
    st.dataframe(config_dataframe(config), use_container_width=True, hide_index=True)
    st.download_button(
        "Download Current Configuration CSV",
        config_dataframe(config).to_csv(index=False).encode("utf-8-sig"),
        "simulation_config.csv",
        "text/csv",
    )




