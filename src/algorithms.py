"""Distributed games, baselines, and centralized optimization."""

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .channel import Network
from .config import SimulationConfig
from .model import (
    compute_rates,
    compute_social_welfare,
    compute_total_interference_to_bs,
    summarize_solution,
)


@dataclass
class AlgorithmResult:
    name: str
    powers: np.ndarray
    lambda_price: float
    converged: bool
    iterations: int
    summary: dict[str, Any]
    history: dict[str, list[Any]] = field(default_factory=dict)
    message: str = ""


def _best_response(
    index: int,
    powers: np.ndarray,
    lambda_price: float,
    config: SimulationConfig,
    network: Network,
) -> float:
    """Closed-form response with interference normalized by I_th."""
    gains = network.gains
    other_interference = float(np.dot(powers, gains.cross[:, index]))
    denominator = (
        config.sigma2
        + other_interference
        + config.P_c * gains.cellular_to_d2d[index]
    )
    a_i = gains.direct[index] / max(denominator, np.finfo(float).tiny)
    q_i = config.c_p + lambda_price * gains.d2d_to_bs[index] / config.I_th
    if q_i <= 0:
        return config.P_max
    optimum = config.B / (np.log(2.0) * q_i) - 1.0 / max(a_i, 1e-300)
    return float(np.clip(optimum, 0.0, config.P_max))


def _run_distributed(
    config: SimulationConfig, network: Network, use_pricing: bool
) -> AlgorithmResult:
    powers = np.full(config.N, 0.5 * config.P_max)
    price = 0.0
    history: dict[str, list[Any]] = {
        "iteration": [],
        "lambda_price": [],
        "powers": [],
        "powers_history": [],
        "sum_rate": [],
        "social_welfare": [],
        "total_interference": [],
    }
    converged = False

    for iteration in range(1, config.max_iter + 1):
        old_powers = powers.copy()
        old_price = price
        # Gauss-Seidel updates are fully distributed given measured interference.
        for i in range(config.N):
            response = _best_response(i, powers, price, config, network)
            powers[i] = (1 - config.beta) * powers[i] + config.beta * response

        total_interference = compute_total_interference_to_bs(
            powers, network.gains
        )
        normalized_violation = total_interference / config.I_th - 1.0
        if use_pricing:
            price = max(
                0.0, price + config.eta * normalized_violation
            )

        history["iteration"].append(iteration)
        history["lambda_price"].append(price)
        history["powers"].append(powers.copy())
        history["powers_history"].append(powers.copy())
        history["sum_rate"].append(
            float(np.sum(compute_rates(powers, network.gains, config)))
        )
        history["social_welfare"].append(
            compute_social_welfare(powers, network.gains, config)
        )
        history["total_interference"].append(total_interference)

        power_error = float(np.max(np.abs(powers - old_powers)))
        price_change = abs(price - old_price)
        price_scale = max(abs(old_price), abs(price), 1e-12)
        price_relative_error = price_change / price_scale
        threshold_error = max(0.0, normalized_violation)
        if (
            power_error <= config.tol
            and (not use_pricing or price_relative_error <= config.tol)
            and (not use_pricing or threshold_error <= max(config.tol, 1e-6))
        ):
            converged = True
            break

    name = "Proposed Pricing Game" if use_pricing else "No Pricing Selfish Game"
    summary = summarize_solution(powers, price, network.gains, config)
    return AlgorithmResult(
        name, powers, price, converged, iteration, summary, history
    )


def run_pricing_game(
    config: SimulationConfig, network: Network
) -> AlgorithmResult:
    return _run_distributed(config.validated(), network, True)


def run_no_pricing_game(
    config: SimulationConfig, network: Network
) -> AlgorithmResult:
    return _run_distributed(config.validated(), network, False)


def run_fixed_power_baseline(
    config: SimulationConfig, network: Network
) -> AlgorithmResult:
    powers = np.full(config.N, 0.5 * config.P_max)
    return AlgorithmResult(
        "Fixed Power Baseline",
        powers,
        0.0,
        True,
        1,
        summarize_solution(powers, 0.0, network.gains, config),
        {"iteration": [1], "powers": [powers.copy()], "powers_history": [powers.copy()]},
    )


def _feasible_scale(
    powers: np.ndarray, config: SimulationConfig, network: Network
) -> np.ndarray:
    powers = np.clip(np.asarray(powers, dtype=float), 0, config.P_max)
    interference = compute_total_interference_to_bs(powers, network.gains)
    if interference > config.I_th and interference > 0:
        powers = powers * config.I_th / interference
    return powers


def run_centralized_optimization(
    config: SimulationConfig, network: Network
) -> AlgorithmResult:
    """Maximize social welfare subject to box and BS-interference constraints."""
    initial = _feasible_scale(
        np.full(config.N, 0.5 * config.P_max), config, network
    )
    try:
        from scipy.optimize import minimize

        constraints = {
            "type": "ineq",
            "fun": lambda p: config.I_th
            - compute_total_interference_to_bs(p, network.gains),
        }
        optimization = minimize(
            lambda p: -compute_social_welfare(p, network.gains, config),
            initial,
            method="SLSQP",
            bounds=[(0.0, config.P_max)] * config.N,
            constraints=constraints,
            options={"maxiter": 1000, "ftol": 1e-10},
        )
        powers = _feasible_scale(optimization.x, config, network)
        success = bool(optimization.success)
        message = str(optimization.message)
        iterations = int(getattr(optimization, "nit", 0))
    except ImportError:
        # Coordinate ascent keeps the project usable in a minimal NumPy install.
        powers = initial.copy()
        grid = np.linspace(0, config.P_max, 81)
        for iteration in range(100):
            previous = powers.copy()
            for i in range(config.N):
                candidates = []
                for value in grid:
                    trial = powers.copy()
                    trial[i] = value
                    if compute_total_interference_to_bs(trial, network.gains) <= config.I_th:
                        candidates.append((compute_social_welfare(trial, network.gains, config), value))
                if candidates:
                    powers[i] = max(candidates)[1]
            if np.max(np.abs(powers - previous)) <= config.tol:
                break
        success = True
        message = "SciPy unavailable; used feasible coordinate-search fallback."
        iterations = iteration + 1

    return AlgorithmResult(
        "Centralized Optimum",
        powers,
        0.0,
        success,
        iterations,
        summarize_solution(powers, 0.0, network.gains, config),
        {"iteration": [iterations], "powers": [powers.copy()], "powers_history": [powers.copy()]},
        message,
    )
