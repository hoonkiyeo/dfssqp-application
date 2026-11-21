"""Application settings. Edit the values here before running an experiment.

Fixed main-comparison settings selected after the step-scale pilot.
This file only defines settings; importing it does not train or run anything.
"""

from math import sqrt


# Data: monthly observations built from daily industry returns.
dimension = 48
returns_file = "data/raw/48_Industry_Portfolios_daily_TXT.zip"
calendar_file = "data/raw/F-F_Research_Data_Factors_daily_TXT.zip"
returns_sha256 = "86e86a29e4365c13974631972d509f8ed6406e47bddf6eb90453fe19b95fb7e1"
calendar_sha256 = "2aea744a2d55a2d8fcccc8815aedef587fb16bdc13875c459f022963ca0a9992"
data_vintage = "2026-09-10"
portfolio_weighting = "value"
benchmark_ddof = 1  # Sample SD for the training-fitted inverse-volatility benchmark.
training_months = ("1969-07", "2003-09")
validation_months = ("2003-10", "2015-02")
test_months = ("2015-03", "2026-07")  # Reserved; not used for development.


# DF-SSQP schedules, for k = 0, 1, ...
# alpha_k = iota1 / (k + 1)**p1       step schedule
# beta_k  = iota2 / (k + 1)**p2       averaging schedule
# b_k     = iota3 / (k + 1)**p3       probe schedule
iota1 = 10.0
iota2 = 1.0
iota3 = 1.0 / sqrt(dimension)
p1 = 0.751
p2 = 0.501
p3 = 0.25


# DF-SSQP: first-order B = I; independent +/-1 perturbation coordinates.
sigma = 0.1
epsilon = 0.1
L_f = 1.0  # Baseline input to the step rule, not a measured Lipschitz bound.
L_c = 2.0  # Exact for c(w) = w.T @ w - 1.
jacobian_lower = 1e-3
jacobian_upper = 1e3
psi = 0.0  # Selects the lower endpoint of the actual-step interval.
p = 1.5    # Inactive when psi = 0.


# Initialization: one normalized Gaussian draw shared across all runs and modes.
# w0 = v / ||v||, v drawn using initialization_seed.
initialization_seed = 16_100_901
lambda_initial = 0.0
gradient_average_initial = 0.0  # Every coordinate of g_bar_{-1}.
jacobian_average_initial = 0.0  # Every entry of G_bar_{-1}.
tau_initial = 1.0
nu_initial = 1.0


# Inner model: beta*u + F_theta(w.T @ z), with a 1-8-1 neural link.
hidden_width = 8
activation = "softplus"
initialization_gain = 1.0  # Xavier-uniform weights; all neural biases start at zero.
neural_bias_initial = 0.0
linear_beta_initial = 0.0

# Inner training: fresh model at each loss evaluation, fixed w.
learning_rate = 0.01
training_steps = 1_000
batch_size = 64
adam_betas = (0.9, 0.999)
adam_epsilon = 1e-8
minibatch_policy = "reshuffle"
standardize = True  # Index, control and response; statistics from training only.
standardization_ddof = 0
dtype = "float64"
device = "cpu"
torch_threads = 1


# Experiment: ten stochastic runs, each with 5,000 SQP steps in AI and ZI.
# AI uses the exact constraint Jacobian; ZI estimates it.
modes = ("AI", "ZI")
sqp_steps = 5_000
outer_seeds = list(range(67_102_501, 67_102_511))
# Each outer seed determines that run's perturbations and training seeds.
# Both sides of a probe pair use the same training seed with fresh models.

# Independent evaluation panel: these seeds do not select or update w.
evaluation_seeds = list(range(48_102_501, 48_102_521))
evaluation_steps = [
    0, 1, 2, 5, 10, 20, 50, 100, 200, 500,
    1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000,
]
baselines = ("aggregate_only", "mean", "pca")
experiment_name = "main_comparison"
runs_directory = "runs"


# MiSTP: current/+/- selection, one shared training seed, then unit-sphere projection.
# Main settings; the pilot preparer below restores its separate frozen grid.
mistp_alphas = (0.01,)
mistp_steps = sqp_steps
mistp_run_seeds = list(outer_seeds)
mistp_evaluation_seeds = list(evaluation_seeds)
# 3,333 steps: primary equal-budget endpoint; 5,000: secondary equal-step endpoint.
mistp_evaluation_steps = sorted(set(evaluation_steps + [3_333]))
mistp_experiment_name = "mistp_main"


# ZO-RSGD: constant eta = coefficient/sqrt(N), one sample per iteration.
zo_rsgd_step_coefficient = 1.0
zo_rsgd_mu = 0.01
zo_rsgd_m = 1
zo_rsgd_steps = 5_000
zo_rsgd_run_seeds = list(outer_seeds)
zo_rsgd_evaluation_seeds = list(evaluation_seeds)
zo_rsgd_evaluation_steps = list(evaluation_steps)
zo_rsgd_experiment_name = "zo_rsgd_main"


# Step-scale pilot: preparation only via `python -m experiments.pilot`.
# All methods use 5,000 steps; MiSTP costs 3 fits/step, the others 2.
# Three fresh run streams, paired across methods/candidates at each run,k.
pilot_steps = 5_000
pilot_run_seeds = [66_102_401, 66_102_402, 66_102_403]
pilot_evaluation_seeds = list(range(47_102_401, 47_102_421))
pilot_evaluation_steps = [0, 100, 500, 1000, 2000, 3500, 5000]
pilot_df_iota1s = (1.0, 10.0, 100.0)
pilot_zo_coefficients = (0.01, 0.1, 1.0)  # eta = c / sqrt(pilot_steps); mu stays 0.01.
pilot_mistp_alphas = (1.0, 0.1, 0.01)
pilot_experiment_name = "step_scale_pilot"
# Pilot reporting selects coefficients after the pilot, never its iterates.
# This panel is separate from the existing main panel `evaluation_seeds`.

# Additional pilot: reuse completed candidates; prepare only the new step scales.
pilot_mistp_evaluation_steps = None  # Defaults to the shared pilot checkpoints.
additional_pilot_df_iota1s = (20.0,)
additional_pilot_zo_coefficients = (10.0,)
additional_pilot_mistp_alphas = (0.001,)
additional_pilot_mistp_evaluation_steps = [0, 100, 500, 1000, 2000, 3333, 3500, 5000]
additional_pilot_experiment_name = "step_scale_additional_pilot"


# DF-SSQP averaging pilot: all candidates start fresh, including iota2=1.
# Step coefficient, probe, exponents and inner training remain unchanged.
averaging_pilot_iota2s = (0.01, 0.1, 1.0, 10.0)
averaging_pilot_steps = 10_000
averaging_pilot_evaluation_steps = [
    0, 100, 500, 1000, 2000, 3500, 5000, 6500, 8000, 10000,
]


# DF-SSQP probe pilot: b_k = coefficient / (sqrt(dimension) * (k+1)**p3).
# Each candidate is fresh; keep iota1=10, iota2=1 and the +/-1 distribution.
probe_pilot_coefficients = (0.01, 0.1, 1.0, 10.0)
probe_pilot_steps = 10_000
probe_pilot_evaluation_steps = [
    0, 100, 500, 1000, 2000, 3500, 5000, 6500, 8000, 10000,
]


# Fixed-probe main: BOTH modes use b_k=0.1/(sqrt(48)*(k+1)**0.25).
# Fresh trajectories; original main seeds/panels and 29 reporting checkpoints.
probe_main_coefficient = 0.1
probe_main_steps = 10_000
probe_main_evaluation_steps = [0, 1, 2, 5, 10, 20, 50, 100, 200, 500, *range(1000, 10001, 500)]
probe_main_reference = "runs/main_comparison_10000_20261026"


# Second-order DF-SSQP: tune only the step coefficient, using the existing pilot
# run/evaluation seeds and selected common probe coefficient (0.1/sqrt(48)).
second_order_pilot_iota1s = (0.1, 1.0, 10.0)
second_order_pilot_steps = 5_000
second_order_pilot_evaluation_steps = [
    0, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 3500, 5000,
]

# Short, fresh Hessian safeguard diagnostic; vary only the reduced eigenvalue floor.
second_order_hessian_lowers = (0.001, 0.01, 0.1, 1.0)
second_order_hessian_steps = 200
second_order_hessian_evaluation_steps = [0, 1, 2, 5, 10, 20, 50, 100, 200]
