"""Experiment orchestration, parameter sweeps, and exports."""

from dataclasses import asdict
from pathlib import Path
from typing import Iterable

import pandas as pd

from .algorithms import (
    AlgorithmResult,
    run_centralized_optimization,
    run_fixed_power_baseline,
    run_no_pricing_game,
    run_pricing_game,
)
from .channel import Network, generate_network
from .config import SimulationConfig


def run_single_experiment(
    config: SimulationConfig,
) -> tuple[Network, AlgorithmResult]:
    network = generate_network(config)
    return network, run_pricing_game(config, network)


def compare_methods(
    config: SimulationConfig, network: Network | None = None
) -> tuple[Network, dict[str, AlgorithmResult]]:
    network = network or generate_network(config)
    algorithms = (
        run_pricing_game,
        run_no_pricing_game,
        run_fixed_power_baseline,
        run_centralized_optimization,
    )
    results = {result.name: result for result in (a(config, network) for a in algorithms)}
    return network, results


def _summary_row(
    parameter: str, value: float, result: AlgorithmResult
) -> dict[str, object]:
    return {
        parameter: value,
        "method": result.name,
        "sum_rate": result.summary["sum_rate"],
        "social_welfare": result.summary["social_welfare"],
        "total_interference": result.summary["total_interference"],
        "average_power": result.summary["average_power"],
        "final_lambda": result.lambda_price,
        "converged": result.converged,
        "iterations": result.iterations,
        "constraint_satisfied": result.summary["constraint_satisfied"],
    }


def sweep_num_users(
    config: SimulationConfig, user_list: Iterable[int]
) -> pd.DataFrame:
    rows = []
    for users in user_list:
        _, results = compare_methods(config.updated(N=int(users)))
        rows.extend(_summary_row("N", users, r) for r in results.values())
    return pd.DataFrame(rows)


def sweep_interference_threshold(
    config: SimulationConfig, threshold_list: Iterable[float]
) -> pd.DataFrame:
    rows = []
    # Reuse one channel realization so the threshold is the only changed factor.
    network = generate_network(config)
    for threshold in threshold_list:
        current = config.updated(I_th=float(threshold))
        _, results = compare_methods(current, network)
        rows.extend(_summary_row("I_th", threshold, r) for r in results.values())
    return pd.DataFrame(rows)


def comparison_dataframe(results: dict[str, AlgorithmResult]) -> pd.DataFrame:
    rows = []
    for result in results.values():
        summary = result.summary
        rows.append(
            {
                "method": result.name,
                "sum_rate": summary["sum_rate"],
                "social_welfare": summary["social_welfare"],
                "total_interference": summary["total_interference"],
                "average_power": summary["average_power"],
                "lambda_price": summary["lambda_price"],
                "converged": result.converged,
                "iterations": result.iterations,
                "constraint_satisfied": summary["constraint_satisfied"],
            }
        )
    return pd.DataFrame(rows)


def save_results_to_csv(
    dataframe: pd.DataFrame, filename: str, output_dir: str | Path = "results/csv"
) -> Path:
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / filename
    dataframe.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def config_dataframe(config: SimulationConfig) -> pd.DataFrame:
    return pd.DataFrame([asdict(config)])


def save_figures(figures: dict[str, object], output_dir: str | Path = "results/figures") -> list[Path]:
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, figure in figures.items():
        path = directory / f"{name}.html"
        figure.write_html(path)
        paths.append(path)
    return paths
