"""Second-order DF-SSQP with online inference.

Na (2025), Algorithm 1, Eqs. (8)-(21), Theorem 4.8, Proposition 4.10.
https://arxiv.org/html/2510.22458v1
AI uses exact constraint derivatives; ZI estimates them as in the paper.
The first-order implementation is unchanged.
"""

import numpy as np

import config


HESSIAN_LOWER = 1e-3  # Positive curvature on the null space of the Jacobian.
HESSIAN_UPPER = 1e3   # Upper bound on the full Hessian operator norm.


def initialize():
    """Same starting state as first-order DF-SSQP, plus two matrix averages."""
    n = config.dimension
    v = np.random.default_rng(config.initialization_seed).normal(size=n)
    return {
        "k": 0, "w": v / np.linalg.norm(v), "lam": np.array([config.lambda_initial]),
        "g_bar": np.full(n, config.gradient_average_initial),
        "G_bar": np.full((1, n), config.jacobian_average_initial),
        "B_bar": np.eye(n), "Q": np.zeros((n, n)),
        "tau": config.tau_initial, "nu": config.nu_initial,
    }


@np.errstate(over="raise", invalid="raise", divide="raise", under="ignore")
def step(state, outer_seed, mode, loss, *, inference_only=False,
         hessian_lower=HESSIAN_LOWER, hessian_upper=HESSIAN_UPPER):
    """One iteration, using four fresh fits. Return (next_state, trace).

    inference_only=True evaluates the final w with no further state update.
    Confidence intervals in trace always correspond to the input iterate k.
    """
    k, w, lam = state["k"], state["w"], state["lam"]
    n = len(w)
    if not (0 < hessian_lower <= hessian_upper < np.inf):
        raise ValueError("Require finite positive ordered Hessian bounds.")
    if mode not in ("AI", "ZI") or config.psi != 0 or not 0 < config.p1 < 1:
        raise ValueError("Use AI or ZI with the agreed psi=0 and p1<1 inference rule.")
    if not isinstance(k, (int, np.integer)) or k < 0:
        raise ValueError("k must be a nonnegative integer.")
    shapes = {"w": (n,), "lam": (1,), "g_bar": (n,), "G_bar": (1, n),
              "B_bar": (n, n), "Q": (n, n)}
    if n < 2 or any(state[key].shape != shape for key, shape in shapes.items()):
        raise ValueError("Invalid second-order state dimensions.")
    if not all(np.isfinite(state[key]).all() for key in (*shapes, "tau", "nu")):
        raise ValueError("State must be finite.")
    if (min(state["tau"], state["nu"], config.L_f, config.L_c) <= 0
            or not (0 < config.sigma < 1 and 0 < config.epsilon < 1)
            or not 0 < config.jacobian_lower <= config.jacobian_upper < np.inf):
        raise ValueError("Invalid merit, Lipschitz or Jacobian settings.")

    # 1. Use the existing schedules. The second probe has the same scale b.
    alpha = config.iota1 / (k + 1)**config.p1
    beta = config.iota2 / (k + 1)**config.p2
    b = config.iota3 / (k + 1)**config.p3
    b_tilde = b
    if not np.isfinite([alpha, beta, b]).all() or min(alpha, beta, b) <= 0 or beta > 1:
        raise ValueError("Use positive finite schedules and beta <= 1.")

    # 2. Keep the original direction and training streams; add an independent direction.
    streams = np.random.SeedSequence([outer_seed, k, 20260910]).spawn(3)
    delta = 2.0 * np.random.default_rng(streams[0]).integers(0, 2, size=n, dtype=np.int8) - 1.0
    seed = int(np.random.default_rng(streams[1]).integers(2**32, np.iinfo(np.int64).max))
    delta_tilde = 2.0 * np.random.default_rng(streams[2]).integers(0, 2, size=n, dtype=np.int8) - 1.0

    # 3. Evaluate the four unprojected points with the same inner-training seed.
    w_plus, w_minus = w + b * delta, w - b * delta
    w_plus_tilde = w_plus + b_tilde * delta_tilde
    w_minus_tilde = w_minus + b_tilde * delta_tilde
    points = (w_plus, w_minus, w_plus_tilde, w_minus_tilde)
    L_plus, L_minus, L_plus_tilde, L_minus_tilde = (float(loss(x, seed)) for x in points)
    if not np.isfinite([L_plus, L_minus, L_plus_tilde, L_minus_tilde]).all():
        raise FloatingPointError("All four probe losses must be finite.")

    # 4. Estimate the objective gradient and average it, exactly as in first order.
    # For Rademacher directions, each entry is its own reciprocal.
    g_hat = (L_plus - L_minus) / (2 * b) * delta
    g_bar = (1 - beta) * state["g_bar"] + beta * g_hat

    # 5. Evaluate the constraint and obtain its Jacobian and Hessian.
    c = np.array([float(w @ w) - 1])
    if mode == "AI":
        G_hat = 2 * w[None, :]
        G_bar = G_hat
        H_c = 2 * np.eye(n)
    else:
        c_plus, c_minus, c_plus_tilde, c_minus_tilde = (float(x @ x) - 1 for x in points)
        G_hat = ((c_plus - c_minus) / (2 * b)) * delta[None, :]
        G_bar = (1 - beta) * state["G_bar"] + beta * G_hat
        # Hessian: change of the one-sided gradient between the two base points.
        h_c = ((c_plus_tilde - c_plus) - (c_minus_tilde - c_minus)) / (2 * b * b_tilde)
        H_c = h_c / 2 * (np.outer(delta_tilde, delta) + np.outer(delta, delta_tilde))

    # 6. Estimate the objective Hessian and average the Lagrangian Hessian.
    h_f = ((L_plus_tilde - L_plus) - (L_minus_tilde - L_minus)) / (2 * b * b_tilde)
    H_f = h_f / 2 * (np.outer(delta_tilde, delta) + np.outer(delta, delta_tilde))
    B_hat = H_f + lam[0] * H_c
    B_bar = (1 - beta) * state["B_bar"] + beta * B_hat

    # 7. Jacobian safeguard. Full SVD also supplies the null-space basis.
    U, singular, Vt = np.linalg.svd(G_bar, full_matrices=True)
    bounded = np.clip(singular, config.jacobian_lower, config.jacobian_upper)
    clipped = not np.array_equal(singular, bounded)
    if singular[0] == 0:
        G = np.zeros_like(G_bar)
        G[0, 0] = config.jacobian_lower
        basis = np.eye(n)
    else:
        G = (U * bounded) @ Vt[:1] if clipped else G_bar.copy()
        basis = Vt.T  # First column: normal; remaining columns: null space of G.

    # Hessian safeguard: positive curvature in that null space, with bounded norm.
    B, hessian_checks = _safeguard_hessian(B_bar, basis, hessian_lower, hessian_upper)

    # 8. Solve the 49 x 49 SQP system using the safeguarded Hessian.
    K = np.block([[B, G.T], [G, np.zeros((1, 1))]])
    rhs = -np.concatenate((g_bar + G.T @ lam, c))
    solution = np.linalg.solve(K, rhs)
    d, eta = solution[:n], solution[n:]
    checks = _roundoff_checks(w, lam, g_bar, G, c, B, d, eta, K, rhs)
    zero = checks["zero_step"]

    # 9. Merit and ratio updates. The curvature is no longer d.T @ d.
    g_dot_d = float(g_bar @ d)
    d_squared = float(d @ d)
    signed_curvature = float(d @ (B @ d))
    curvature = max(signed_curvature, 0.0)
    denominator, c_norm = g_dot_d + curvature, abs(c[0])
    tau_trial = (np.inf if denominator <= 0 or checks["zero_denominator"]
                 else (1 - config.sigma) * c_norm / denominator)
    tau = state["tau"] if state["tau"] <= tau_trial else (1 - config.epsilon) * tau_trial
    reduction = -tau * (g_dot_d + 0.5 * curvature) + c_norm
    lower_reduction = 0.5 * tau * curvature + config.sigma * c_norm
    tolerance = 128 * np.finfo(float).eps * max(1.0, abs(reduction), abs(lower_reduction))
    if checks["zero_denominator"]:
        tolerance += tau * checks["denominator_error_bound"]
    if (not np.isfinite([tau, reduction, tolerance]).all() or tau <= 0
            or (reduction <= 0 and not zero) or reduction < lower_reduction - tolerance):
        raise FloatingPointError("Invalid merit parameter or predicted reduction.")

    # Keep nu at a certified zero primal step; still advance all other states.
    if not zero and d_squared == 0:
        raise FloatingPointError("Nonzero primal direction has zero squared norm.")
    nu_trial = np.inf if zero else reduction / d_squared
    nu = state["nu"] if state["nu"] <= nu_trial else (1 - config.epsilon) * nu_trial
    if not np.isfinite(nu) or nu <= 0 or (not zero and not np.isfinite(nu_trial)):
        raise FloatingPointError("Invalid ratio parameter.")
    s = nu * alpha / (tau * config.L_f + config.L_c)
    if not np.isfinite(s) or s <= 0:
        raise FloatingPointError("Invalid actual step size.")

    # 10. Online inference: accumulate the RAW Lagrangian gradient outer products.
    a = g_hat + G_hat.T @ lam
    Q = (k * state["Q"] + np.outer(a, a)) / (k + 1)

    # Proposition 4.10: sandwich Q between the primal columns of K^{-1}.
    J = np.linalg.solve(K, np.eye(n + 1))[:, :n]
    Sigma = J @ Q @ J.T
    Sigma = (Sigma + Sigma.T) / 2
    omega = 0.5  # Theorem 4.8 for p1 < 1 (our current schedule).

    # Roundoff may make a theoretically nonnegative variance slightly negative.
    variance = np.diag(Sigma)[:n]
    variance_scale = np.sum((np.abs(J[:n]) @ np.abs(Q)) * np.abs(J[:n]), axis=1)
    if np.any(variance < -_gamma(8 * (k + 1) + 2 * n + 4) * variance_scale):
        raise FloatingPointError("Negative covariance diagonal beyond roundoff.")
    standard_error = np.sqrt(s * omega * np.maximum(variance, 0))
    ci_lower, ci_upper = w - 1.96 * standard_error, w + 1.96 * standard_error
    if not all(np.isfinite(x).all() for x in (Q, Sigma, standard_error, ci_lower, ci_upper)):
        raise FloatingPointError("Nonfinite inference estimate.")

    # 11. Update w and lambda only after the inference snapshot at the current w.
    if inference_only:
        next_state = state.copy()  # Final inference costs four fits, but makes no update.
    else:
        w_next, lam_next = w + s * d, lam + s * eta
        if not np.isfinite(w_next).all() or not np.isfinite(lam_next).all():
            raise FloatingPointError("Nonfinite next iterate.")
        next_state = {"k": k + 1, "w": w_next, "lam": lam_next, "g_bar": g_bar,
                      "G_bar": G_bar, "B_bar": B_bar, "Q": Q, "tau": tau, "nu": nu}

    trace = {
        "k": k, "w": w.copy(), "lam": lam.copy(), "inference_only": inference_only,
        "alpha": alpha, "beta": beta, "b": b, "b_tilde": b_tilde,
        "delta": delta, "delta_tilde": delta_tilde, "seed": seed,
        "w_plus": w_plus, "w_minus": w_minus, "w_plus_tilde": w_plus_tilde,
        "w_minus_tilde": w_minus_tilde, "L_plus": L_plus, "L_minus": L_minus,
        "L_plus_tilde": L_plus_tilde, "L_minus_tilde": L_minus_tilde,
        "g_hat": g_hat, "g_bar": g_bar, "G_hat": G_hat, "G_bar": G_bar, "G": G,
        "singular_values": singular, "clipped": clipped, "c": c,
        "H_f": H_f, "H_c": H_c, "B_hat": B_hat, "B_bar": B_bar, "B": B,
        "hessian_checks": hessian_checks, "K": K, "rhs": rhs, "d": d, "eta": eta,
        "g_dot_d": g_dot_d, "d_squared": d_squared, "signed_curvature": signed_curvature,
        "curvature": curvature, "tau_denominator": denominator, "tau_trial": tau_trial,
        "tau": tau, "reduction": reduction, "nu_trial": nu_trial, "nu": nu, "s": s,
        "a": a, "Q": Q, "Sigma": Sigma, "omega": omega, "standard_error": standard_error,
        "ci_lower": ci_lower, "ci_upper": ci_upper, "roundoff": checks,
    }
    return next_state, trace


def _safeguard_hessian(B_bar, basis, lower=HESSIAN_LOWER, upper=HESSIAN_UPPER):
    """Floor the reduced Hessian's eigenvalues; retain normal/cross curvature."""
    # Express B in the orthonormal coordinates [normal, null space].
    C = basis.T @ B_bar @ basis
    C = (C + C.T) / 2
    raw_norm = float(np.max(np.abs(np.linalg.eigvalsh(C))))
    eigenvalues, V = np.linalg.eigh(C[1:, 1:])
    floored = np.maximum(eigenvalues, lower)
    count = int(np.count_nonzero(eigenvalues < lower))
    if count:
        C[1:, 1:] = (V * floored) @ V.T

    # If necessary, shrink toward lower * P_null, keeping the curvature floor.
    norm = float(np.max(np.abs(np.linalg.eigvalsh(C)))) if count else raw_norm
    capped = norm > upper
    if capped:
        t = (upper - lower) / (norm - lower)
        C *= t
        C[1:, 1:] += (1 - t) * lower * np.eye(len(C) - 1)

    if count or capped:
        B = basis @ C @ basis.T
        B = (B + B.T) / 2
    else:
        B = B_bar.copy()  # An admissible Hessian is left exactly unchanged.
    Z = basis[:, 1:]
    safe_eigenvalues = np.linalg.eigvalsh(Z.T @ B @ Z)
    safe_norm = float(np.max(np.abs(np.linalg.eigvalsh(B))))
    tol = _gamma(8 * len(C)) * upper
    if safe_eigenvalues[0] < lower - tol or safe_norm > upper + tol:
        raise FloatingPointError("Hessian safeguard failed its bounds.")
    return B, {"lower_bound": lower, "upper_bound": upper,
               "raw_min": float(eigenvalues[0]), "raw_max": float(eigenvalues[-1]),
               "raw_norm": raw_norm, "floored_count": count, "norm_capped": capped,
               "active": bool(count or capped), "safe_min": float(safe_eigenvalues[0]),
               "safe_max": float(safe_eigenvalues[-1]), "safe_norm": safe_norm,
               "correction_norm": float(np.linalg.norm(B - B_bar, ord="fro"))}


def _gamma(n):
    """Floating-point rounding bound for a sequence of n operations."""
    u = np.finfo(float).eps / 2
    return n * u / (1 - n * u)


def _roundoff_checks(w, lam, g, G, c, B, d, eta, K, rhs):
    """Certify numerical zeros using the general KKT identities (B need not be I)."""
    n = len(w)
    c_error = _gamma(n + 2) * (abs(float(w @ w)) + 1)
    feasible = bool(abs(c[0]) <= c_error)
    solution = np.concatenate((d, eta))
    residual = float(np.linalg.norm(K @ solution - rhs, ord=np.inf))
    scale = float(np.linalg.norm(K, ord=np.inf) * np.linalg.norm(solution, ord=np.inf)
                  + np.linalg.norm(rhs, ord=np.inf))
    backward = residual / scale if scale else 0.0
    stable = backward <= _gamma(len(K) + 2)
    if not stable or not np.isfinite(solution).all():
        raise FloatingPointError("Unstable or nonfinite SQP solve.")

    # Check whether a zero primal direction solves the KKT equations to roundoff.
    # Use the actual nonzero blocks, so a large Hessian cannot hide a bad zero test.
    lag_gradient = g + G.T @ lam
    zero_eta = np.linalg.lstsq(G.T, -lag_gradient, rcond=None)[0]
    zero_residual = G.T @ zero_eta + lag_gradient
    zero_scale = np.abs(g) + np.abs(G).T @ (np.abs(lam) + np.abs(zero_eta))
    zero = feasible and np.linalg.norm(zero_residual, ord=np.inf) <= _gamma(n + 6) * np.linalg.norm(zero_scale, ord=np.inf)

    # For a feasible iterate the KKT identity makes g.T@d + d.T@B@d zero.
    # Bound its cancellation error, including the quadratic-form multiplication.
    r1 = B @ d + G.T @ eta + lag_gradient
    r2 = G @ d + c
    e1 = _gamma(n + 6) * (np.abs(B) @ np.abs(d) + np.abs(G).T @ (np.abs(eta) + np.abs(lam)) + np.abs(g))
    e2 = _gamma(n + 1) * (np.abs(G) @ np.abs(d) + np.abs(c))
    g_dot = float(g @ d)
    q = float(d @ (B @ d))
    q_error = _gamma(2 * n + 2) * float(np.abs(d) @ (np.abs(B) @ np.abs(d)))
    dot_error = _gamma(n) * float(np.abs(g) @ np.abs(d)) + q_error
    dot_error += _gamma(1) * (abs(g_dot) + abs(q))
    bound = (float(np.abs(d) @ (np.abs(r1) + e1))
             + float(np.abs(lam + eta) @ (np.abs(r2) + e2 + np.abs(c)))
             + dot_error + max(-q, 0.0))
    # At a certified zero step, tiny infeasibility can make q negative even
    # when the exact feasible direction is zero. The max(q, 0) error is in bound.
    zero_denominator = (feasible and (zero or q >= -q_error)
                        and abs(g_dot + max(q, 0.0)) <= bound)
    if not np.isfinite([residual, backward, bound]).all():
        raise FloatingPointError("Nonfinite roundoff certificate.")
    return {"zero_step": bool(zero), "zero_denominator": bool(zero_denominator),
            "solve_stable": bool(stable), "kkt_residual_inf": residual,
            "kkt_backward_error": backward, "denominator_error_bound": bound,
            "constraint_error_bound": c_error}
