"""Network topology and wireless channel generation."""

from dataclasses import dataclass

import numpy as np

from .config import SimulationConfig


@dataclass(frozen=True)
class Topology:
    bs: np.ndarray
    cellular_tx: np.ndarray
    d2d_tx: np.ndarray
    d2d_rx: np.ndarray


@dataclass(frozen=True)
class ChannelGains:
    direct: np.ndarray
    cross: np.ndarray
    cellular_to_d2d: np.ndarray
    d2d_to_bs: np.ndarray


@dataclass(frozen=True)
class Network:
    topology: Topology
    gains: ChannelGains


def _clamp(points: np.ndarray, size: float) -> np.ndarray:
    return np.clip(points, 0.0, size)


def generate_topology(config: SimulationConfig) -> Topology:
    """Generate one cellular user and N D2D pairs in a square cell."""
    config.validated()
    rng = np.random.default_rng(config.seed)
    bs = np.array([config.area_size / 2, config.area_size / 2], dtype=float)
    cellular_tx = rng.uniform(0, config.area_size, size=2)
    d2d_tx = rng.uniform(0, config.area_size, size=(config.N, 2))
    distance = rng.uniform(
        config.d2d_min_distance, config.d2d_max_distance, size=config.N
    )
    angle = rng.uniform(0, 2 * np.pi, size=config.N)
    offset = np.column_stack((np.cos(angle), np.sin(angle))) * distance[:, None]
    d2d_rx = _clamp(d2d_tx + offset, config.area_size)
    return Topology(bs, cellular_tx, d2d_tx, d2d_rx)


def _power_gain(
    sender: np.ndarray,
    receiver: np.ndarray,
    config: SimulationConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    distance = np.linalg.norm(sender - receiver, axis=-1)
    distance = np.maximum(distance, 1.0)
    rayleigh_power = rng.exponential(scale=1.0, size=np.shape(distance))
    return config.pathloss_constant * distance ** (-config.alpha) * rayleigh_power


def compute_channel_gains(
    topology: Topology, config: SimulationConfig
) -> ChannelGains:
    """Compute independent Rayleigh-faded path gains for all relevant links."""
    rng = np.random.default_rng(config.seed + 1)
    direct = _power_gain(topology.d2d_tx, topology.d2d_rx, config, rng)

    cross = np.empty((config.N, config.N), dtype=float)
    for receiver_index in range(config.N):
        receivers = np.repeat(
            topology.d2d_rx[receiver_index][None, :], config.N, axis=0
        )
        cross[:, receiver_index] = _power_gain(
            topology.d2d_tx, receivers, config, rng
        )
    np.fill_diagonal(cross, 0.0)

    cellular_senders = np.repeat(topology.cellular_tx[None, :], config.N, axis=0)
    cellular_to_d2d = _power_gain(
        cellular_senders, topology.d2d_rx, config, rng
    )
    bs_receivers = np.repeat(topology.bs[None, :], config.N, axis=0)
    d2d_to_bs = _power_gain(topology.d2d_tx, bs_receivers, config, rng)
    return ChannelGains(direct, cross, cellular_to_d2d, d2d_to_bs)


def generate_network(config: SimulationConfig) -> Network:
    """Generate a reproducible topology and its channel realization."""
    topology = generate_topology(config)
    return Network(topology, compute_channel_gains(topology, config))
