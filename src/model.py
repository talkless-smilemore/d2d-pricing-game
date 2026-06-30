"""Mathematical model and performance metrics."""

from typing import Any

import numpy as np

from .channel import ChannelGains
from .config import SimulationConfig


def compute_sinr(
    p: np.ndarray, gains: ChannelGains, config: SimulationConfig
) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    interference = p @ gains.cross
    denominator = (
        config.sigma2 + interference + config.P_c * gains.cellular_to_d2d
    )
    return p * gains.direct / np.maximum(denominator, np.finfo(float).tiny)


def compute_rates(
    p: np.ndarray, gains: ChannelGains, config: SimulationConfig
) -> np.ndarray:
    return config.B * np.log2(1.0 + compute_sinr(p, gains, config))


def compute_utilities(
    p: np.ndarray,
    lambda_price: float,
    gains: ChannelGains,
    config: SimulationConfig,
) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    return (
        compute_rates(p, gains, config)
        - config.c_p * p
        - lambda_price * gains.d2d_to_bs * p / config.I_th
    )


def compute_total_interference_to_bs(
    p: np.ndarray, gains: ChannelGains
) -> float:
    return float(np.dot(np.asarray(p, dtype=float), gains.d2d_to_bs))


def compute_social_welfare(
    p: np.ndarray, gains: ChannelGains, config: SimulationConfig
) -> float:
    return float(np.sum(compute_rates(p, gains, config)) - config.c_p * np.sum(p))


def summarize_solution(
    p: np.ndarray,
    lambda_price: float,
    gains: ChannelGains,
    config: SimulationConfig,
) -> dict[str, Any]:
    rates = compute_rates(p, gains, config)
    interference = compute_total_interference_to_bs(p, gains)
    return {
        "powers": np.asarray(p, dtype=float).copy(),
        "rates": rates,
        "utilities": compute_utilities(p, lambda_price, gains, config),
        "lambda_price": float(lambda_price),
        "sum_rate": float(np.sum(rates)),
        "social_welfare": compute_social_welfare(p, gains, config),
        "total_interference": interference,
        "average_power": float(np.mean(p)),
        "constraint_satisfied": bool(interference <= config.I_th * (1 + 1e-6)),
    }
