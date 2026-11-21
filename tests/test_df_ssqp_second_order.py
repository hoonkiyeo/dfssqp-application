"""Independent checks of the Hessian, SQP and online inference equations."""

from copy import deepcopy
from itertools import product

import numpy as np
import pytest

import config
from algorithms import df_ssqp as first_order
from algorithms import df_ssqp_second_order as second_order


def assert_same_state(a, b):
    assert a.keys() == b.keys()
    for key in a:
        np.testing.assert_array_equal(a[key], b[key])


@pytest.mark.parametrize("mode", ["AI", "ZI"])
def test_quadratic_oracle_and_covariance(monkeypatch, mode):
    monkeypatch.setattr(config, "dimension", 3)
    state = second_order.initialize()
    state["w"] = np.array([1., 0., 0.])
    state["lam"] = np.array([0.3])
    original = deepcopy(state)
    A = np.array([[2., .4, -.2], [.4, 3., .5], [-.2, .5, 1.]])
    q = np.array([.2, -.5, .7])
    calls = []

    def loss(x, seed):
        calls.append((x.copy(), seed))
        # A constant seed-dependent offset cancels in all same-seed differences.
        return .5 * x @ A @ x + q @ x + (seed % 97) / 1000

    nxt, t = second_order.step(state, config.outer_seeds[0], mode, loss)
    w, delta, e, b = state["w"], t["delta"], t["delta_tilde"], t["b"]
    expected_points = [w + b*delta, w - b*delta, w + b*delta+b*e, w - b*delta+b*e]
    assert len(calls) == 4 and {seed for _, seed in calls} == {t["seed"]}
    for (point, _), expected in zip(calls, expected_points):
        np.testing.assert_array_equal(point, expected)
    assert t["b_tilde"] == b
    streams = np.random.SeedSequence([config.outer_seeds[0], 0, 20260910]).spawn(2)
    np.testing.assert_array_equal(delta, 2.*np.random.default_rng(streams[0]).integers(0, 2, size=3, dtype=np.int8)-1.)
    assert t["seed"] == int(np.random.default_rng(streams[1]).integers(2**32, np.iinfo(np.int64).max))
    sym = (np.outer(e, delta) + np.outer(delta, e)) / 2
    expected_g = (delta @ (A @ w + q)) * delta
    expected_H = (delta @ A @ e) * sym
    expected_G = 2*w[None, :] if mode == "AI" else 2*(w @ delta)*delta[None, :]
    expected_Hc = 2*np.eye(3) if mode == "AI" else 2*(delta @ e)*sym
    np.testing.assert_allclose(t["g_hat"], expected_g, atol=1e-12)
    np.testing.assert_allclose(t["H_f"], expected_H, atol=1e-12)
    np.testing.assert_allclose(t["G_hat"], expected_G, atol=1e-12)
    np.testing.assert_allclose(t["H_c"], expected_Hc, atol=1e-12)
    np.testing.assert_allclose(t["B_bar"], expected_H + .3*expected_Hc, atol=1e-12)
    np.testing.assert_array_equal(nxt["B_bar"], t["B_bar"])
    np.testing.assert_allclose(t["K"] @ np.r_[t["d"], t["eta"]], t["rhs"], atol=1e-10)
    a = expected_g + expected_G.T @ original["lam"]
    expected_Q = np.outer(a, a)
    np.testing.assert_allclose(t["Q"], expected_Q, atol=1e-11)
    D = np.zeros((4, 4))
    D[:3, :3] = t["Q"]
    inverse = np.linalg.inv(t["K"])
    expected_cov = inverse @ D @ inverse.T
    np.testing.assert_allclose(t["Sigma"], expected_cov, rtol=2e-12, atol=2e-8)
    radius = 1.96*np.sqrt(t["s"]*.5*np.maximum(np.diag(expected_cov)[:3], 0))
    np.testing.assert_allclose(t["ci_lower"], w-radius, atol=1e-7)
    np.testing.assert_allclose(t["ci_upper"], w+radius, atol=1e-7)
    np.testing.assert_array_equal(t["w"], w)
    np.testing.assert_array_equal(nxt["w"], w+t["s"]*t["d"])
    np.testing.assert_array_equal(nxt["lam"], original["lam"]+t["s"]*t["eta"])
    assert_same_state(state, original)


def test_expectation_over_all_rademacher_pairs(monkeypatch):
    monkeypatch.setattr(config, "dimension", 2)
    state = second_order.initialize()
    state["w"] = np.array([1., 0.])
    A = np.array([[3., -1.], [-1., 2.]])
    estimates = {}
    pairs = set(product([-1., 1.], repeat=4))
    # Enumerate each distinct pair of two-dimensional Rademacher directions once.
    for seed in range(250):
        _, t = second_order.step(state, seed, "AI", lambda x, s: .5*x@A@x)
        key = tuple(np.r_[t["delta"], t["delta_tilde"]])
        estimates[key] = t["H_f"]
        if estimates.keys() == pairs:
            break
    assert estimates.keys() == pairs
    np.testing.assert_allclose(np.mean(list(estimates.values()), axis=0), A, atol=1e-12)


def test_hessian_safeguard_preserves_normal_and_cross_curvature():
    B = np.array([[0., .2, -.3], [.2, -1., 0.], [-.3, 0., 2.]])
    safe, info = second_order._safeguard_hessian(B, np.eye(3))
    expected = B.copy()
    expected[1, 1] = second_order.HESSIAN_LOWER
    np.testing.assert_array_equal(safe, expected)
    assert info["floored_count"] == 1 and info["active"] and not info["norm_capped"]
    repeated, info = second_order._safeguard_hessian(safe, np.eye(3))
    np.testing.assert_array_equal(repeated, safe)
    assert not info["active"] and info["correction_norm"] == 0


def test_large_normal_cross_curvature_and_rotated_null_space():
    basis, _ = np.linalg.qr(np.random.default_rng(17).normal(size=(5, 5)))
    C = np.array([[20000., 5000., 0., 0., 0.], [5000., -300., 0., 0., 0.],
                  [0., 0., 2000., 1., 0.], [0., 0., 1., .2, 0.], [0., 0., 0., 0., -.5]])
    B = basis @ C @ basis.T
    safe, info = second_order._safeguard_hessian(B, basis)
    assert info["norm_capped"] and info["floored_count"] >= 2
    Z = basis[:, 1:]
    assert np.linalg.eigvalsh(Z.T @ safe @ Z)[0] >= second_order.HESSIAN_LOWER - 1e-10
    assert np.linalg.norm(safe, 2) <= second_order.HESSIAN_UPPER + 1e-10
    np.testing.assert_array_equal(safe, safe.T)


@pytest.mark.parametrize("seed", [1, 10, 16100901])
def test_zi_initial_zero_still_updates_all_averages(monkeypatch, seed):
    monkeypatch.setattr(config, "initialization_seed", seed)
    monkeypatch.setattr(config, "iota3", .1/np.sqrt(config.dimension))
    state = second_order.initialize()
    loss = lambda w, r: float(np.sum((w-np.linspace(-.4, .8, len(w)))**2))
    nxt, t = second_order.step(state, config.outer_seeds[0], "ZI", loss)
    assert t["roundoff"]["zero_step"] and np.linalg.norm(t["d"]) < 1e-8
    assert t["hessian_checks"]["active"] and np.isinf(t["nu_trial"])
    assert nxt["k"] == 1 and nxt["tau"] == nxt["nu"] == 1.
    for key in ("g_bar", "G_bar", "B_bar", "Q"):
        np.testing.assert_array_equal(nxt[key], t[key])
    assert np.any(nxt["lam"] != state["lam"])
    after, t2 = second_order.step(nxt, config.outer_seeds[0], "ZI", loss)
    assert after["k"] == 2 and not t2["roundoff"]["zero_step"]
    np.testing.assert_allclose(t2["Q"], (nxt["Q"]+np.outer(t2["a"], t2["a"]))/2)


def test_indefinite_normal_curvature_and_merit_max(monkeypatch):
    monkeypatch.setattr(config, "dimension", 2)
    state = second_order.initialize()
    beta = config.iota2 / 2**config.p2
    # With a constant oracle, the prior averages set the next g and B exactly.
    state.update(k=1, w=np.array([2., 0.]), g_bar=np.array([-20., .7])/(1-beta),
                 B_bar=np.diag([-2., 1.])/(1-beta))
    _, t = second_order.step(state, config.outer_seeds[0], "AI", lambda w, seed: 0.)
    np.testing.assert_allclose(t["d"], [-.75, -.7])
    assert t["signed_curvature"] == pytest.approx(-.635)
    assert t["curvature"] == 0
    assert t["tau_trial"] == pytest.approx(.9*3/14.51)
    assert t["tau"] == pytest.approx(.9*.9*3/14.51)
    assert t["reduction"] == pytest.approx(.57)
    assert t["nu_trial"] == pytest.approx(.57/(.75**2+.7**2))


@pytest.mark.parametrize("mode", ["AI", "ZI"])
def test_inference_only_and_deterministic_replay(mode):
    state = second_order.initialize()
    old = first_order.initialize()
    assert_same_state({key: state[key] for key in old}, old)
    loss = lambda x, s: .5*float(x @ x) + .2*float(x[0])
    for _ in range(3):
        state, _ = second_order.step(state, config.outer_seeds[2], mode, loss)
    checkpoint = deepcopy(state)
    calls = []

    def tracked(w, seed):
        calls.append(seed)
        return loss(w, seed)

    unchanged, t = second_order.step(state, config.outer_seeds[2], mode, tracked, inference_only=True)
    assert len(calls) == 4 and len(set(calls)) == 1
    assert t["k"] == checkpoint["k"] and t["inference_only"]
    assert_same_state(unchanged, checkpoint)
    assert_same_state(state, checkpoint)
    assert np.all(t["ci_lower"] <= state["w"]) and np.all(state["w"] <= t["ci_upper"])
    nxt, ordinary = second_order.step(checkpoint, config.outer_seeds[2], mode, loss)
    for key in ("seed", "delta", "delta_tilde", "B", "Q", "Sigma", "ci_lower", "ci_upper", "s"):
        np.testing.assert_array_equal(t[key], ordinary[key])
    assert_same_state(nxt, second_order.step(state, config.outer_seeds[2], mode, loss)[0])


def test_constant_loss_exact_zero_and_reject_nonfinite_or_bad_solve(monkeypatch):
    state = second_order.initialize()
    state["w"] = np.eye(1, config.dimension).ravel()
    nxt, t = second_order.step(state, config.outer_seeds[0], "ZI", lambda w, seed: 0.)
    assert t["roundoff"]["zero_step"] and t["reduction"] == 0
    assert nxt["k"] == 1 and t["tau"] == t["nu"] == 1.
    np.testing.assert_array_equal(t["ci_lower"], state["w"])
    np.testing.assert_array_equal(t["ci_upper"], state["w"])
    with pytest.raises(FloatingPointError, match="losses"):
        second_order.step(state, config.outer_seeds[0], "AI", lambda w, seed: np.nan)
    monkeypatch.setattr(np.linalg, "solve", lambda K, rhs: np.zeros_like(rhs))
    with pytest.raises(FloatingPointError, match="SQP solve"):
        second_order.step(state, config.outer_seeds[0], "AI", lambda w, seed: float(w[0]))
    assert state["k"] == 0
