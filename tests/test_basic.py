import numpy as np

from src.algorithms import (
    run_centralized_optimization,
    run_fixed_power_baseline,
    run_no_pricing_game,
    run_pricing_game,
)
from src.channel import generate_network
from src.config import SimulationConfig
from src.model import compute_rates, compute_sinr, compute_utilities


def test_network_is_reproducible():
    config = SimulationConfig(N=4, seed=7)
    first = generate_network(config)
    second = generate_network(config)
    assert np.allclose(first.topology.d2d_tx, second.topology.d2d_tx)
    assert np.allclose(first.gains.direct, second.gains.direct)


def test_model_outputs_are_finite_and_nonnegative():
    config = SimulationConfig(N=4)
    network = generate_network(config)
    powers = np.full(config.N, 0.1)
    assert np.all(np.isfinite(compute_sinr(powers, network.gains, config)))
    assert np.all(compute_rates(powers, network.gains, config) >= 0)


def test_fixed_power_is_exact():
    config = SimulationConfig(N=5)
    result = run_fixed_power_baseline(config, generate_network(config))
    assert np.allclose(result.powers, 0.5 * config.P_max)


def test_pricing_power_bounds():
    config = SimulationConfig(N=4, max_iter=80)
    result = run_pricing_game(config, generate_network(config))
    assert np.all(result.powers >= 0)
    assert np.all(result.powers <= config.P_max)
    assert len(result.history["iteration"]) == result.iterations
    assert len(result.history["powers_history"]) == result.iterations
    assert np.asarray(result.history["powers_history"]).shape == (result.iterations, config.N)


def test_normalized_price_charge_matches_formula():
    config = SimulationConfig(N=4, I_th=3e-13)
    network = generate_network(config)
    powers = np.full(config.N, 0.1)
    price = 1.5
    expected = (
        compute_rates(powers, network.gains, config)
        - config.c_p * powers
        - price * network.gains.d2d_to_bs * powers / config.I_th
    )
    assert np.allclose(
        compute_utilities(powers, price, network.gains, config), expected
    )


def test_normalized_pricing_converges_for_strict_threshold():
    config = SimulationConfig(
        N=8,
        I_th=3.162277660168379e-13,
        eta=0.03,
        beta=0.25,
        max_iter=3000,
        seed=42,
    )
    result = run_pricing_game(config, generate_network(config))
    assert result.converged
    assert result.lambda_price < 10.0
    assert result.summary["constraint_satisfied"]


def test_pricing_responds_to_active_interference_threshold():
    base = SimulationConfig(N=8, eta=0.03, beta=0.25, max_iter=3000, seed=42)
    network = generate_network(base)
    no_pricing = run_no_pricing_game(base, network)
    tight = run_pricing_game(base.updated(I_th=1e-12), network)
    loose = run_pricing_game(base.updated(I_th=2e-11), network)

    assert tight.converged and loose.converged
    assert tight.summary["total_interference"] < 0.2 * no_pricing.summary["total_interference"]
    assert tight.lambda_price > 0
    assert np.allclose(loose.powers, no_pricing.powers)
    assert loose.lambda_price == 0


def test_centralized_solution_is_feasible():
    config = SimulationConfig(N=4)
    result = run_centralized_optimization(config, generate_network(config))
    assert result.summary["total_interference"] <= config.I_th * (1 + 1e-6)
