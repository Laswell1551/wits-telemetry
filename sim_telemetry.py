"""Reproduce the fixed-reset WITS experiments.

Every UAV runs a steady-state local Kalman filter. A report sends the local
estimate and resets the FC covariance to that filter's posterior covariance.
Consequently, the remote covariance and stage cost are exact functions of age.
"""

from itertools import combinations, product
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix


TS = 0.1
KAPPA = 1.0
AMAX = 120
T_SIM = 6000
WARMUP = 1000
N_DEPLOYMENTS = 100

I3 = np.eye(3)
I6 = np.eye(6)
Z3 = np.zeros((3, 3))
A = np.block([[I3, TS * I3], [Z3, I3]])
C = np.block([[I3, Z3]])
G = np.block([[0.5 * TS**2 * I3], [TS * I3]])
GGT = G @ G.T

SCHEMES = {
    "periodic": ("Periodic", "#4477AA", "v"),
    "maxaoi": ("Max-AoI", "#228833", "s"),
    "greedy": ("Greedy-VoI", "#AA3377", "D"),
    "whittle": ("WITS", "#CC3311", "*"),
}
ORDER = list(SCHEMES)

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.2,
    "axes.labelsize": 8.2,
    "axes.titlesize": 8.5,
    "legend.fontsize": 6.7,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "axes.grid": True,
    "grid.linestyle": ":",
    "grid.linewidth": 0.5,
    "grid.alpha": 0.55,
})


def local_steady_cov(sigw, gain, power=1.0, tol=1e-12, max_iter=20000):
    """Stabilizing posterior covariance of the local Kalman filter."""
    q = sigw**2 * GGT
    r = KAPPA / (power * gain)
    p = 5.0 * I6
    for _ in range(max_iter):
        pm = A @ p @ A.T + q
        s = C @ pm @ C.T + r * I3
        pn = pm - pm @ C.T @ np.linalg.solve(s, C @ pm)
        pn = 0.5 * (pn + pn.T)
        if np.linalg.norm(pn - p, ord="fro") <= tol * max(1.0, np.linalg.norm(p, ord="fro")):
            return pn
        p = pn
    raise RuntimeError("local Riccati iteration did not converge")


def arm_costs(sigw, gain, amax=AMAX):
    """Return c(a)=Tr(C F^a(Pbar) C^T), a=0,...,amax+1."""
    q = sigw**2 * GGT
    p = local_steady_cov(sigw, gain)
    costs = np.empty(amax + 2)
    for age in range(amax + 2):
        costs[age] = np.trace(C @ p @ C.T)
        p = A @ p @ A.T + q
    if np.any(np.diff(costs) < -1e-9):
        raise AssertionError("age cost is not monotone")
    return costs


def whittle_table(costs):
    """Zero-based fixed-reset index W(a), one row per arm."""
    prefix = np.cumsum(costs[:, :-1], axis=1)
    ages = np.arange(costs.shape[1] - 1)
    return (ages[None, :] + 1.0) * costs[:, 1:] - prefix


def policy_cost(costs, scheme, n_reports, horizon=T_SIM, warmup=WARMUP):
    """Exact renewal-cycle total position MSE for a deterministic policy."""
    k = costs.shape[0]
    ages = np.zeros(k, dtype=int)
    wtab = whittle_table(costs)
    total = 0.0
    rr = 0
    max_seen = 0
    seen = {}
    for step in range(100000):
        key = (tuple(ages), rr if scheme == "periodic" else 0)
        if key in seen:
            previous_step, previous_total = seen[key]
            return (total - previous_total) / (step - previous_step), max_seen
        seen[key] = (step, total)
        total += costs[np.arange(k), ages].sum()
        if scheme == "periodic":
            selected = np.array([(rr + j) % k for j in range(n_reports)])
            rr = (rr + n_reports) % k
        elif scheme == "maxaoi":
            selected = np.argsort(-ages, kind="stable")[:n_reports]
        elif scheme == "greedy":
            voi = costs[np.arange(k), ages + 1] - costs[:, 0]
            selected = np.argsort(-voi, kind="stable")[:n_reports]
        elif scheme == "whittle":
            index = wtab[np.arange(k), ages]
            selected = np.argsort(-index, kind="stable")[:n_reports]
        else:
            raise ValueError(f"unknown scheme: {scheme}")
        active = np.zeros(k, dtype=bool)
        active[selected] = True
        ages = np.where(active, 0, ages + 1)
        max_seen = max(max_seen, int(ages.max()))
        if max_seen >= costs.shape[1] - 1:
            raise RuntimeError("increase AMAX: an age reached the cost-table boundary")
    raise RuntimeError("policy cycle was not detected")


def packet_loss_policy_cost(costs, scheme, n_reports, success_prob,
                            uniforms, warmup=WARMUP):
    """Monte Carlo cost with acknowledged Bernoulli report delivery.

    The scheduler observes the remote ages through acknowledgments. A failed
    report leaves the corresponding age unchanged by reset and it therefore
    increments with every other stream. The fixed-reset Whittle table is used
    as a heuristic outside the reliable-delivery theorem.
    """
    k = costs.shape[0]
    ages = np.zeros(k, dtype=int)
    wtab = whittle_table(costs)
    total = 0.0
    rr = 0
    samples = 0
    for step in range(uniforms.shape[0]):
        if step >= warmup:
            total += costs[np.arange(k), ages].sum()
            samples += 1
        if scheme == "periodic":
            selected = np.array([(rr + j) % k for j in range(n_reports)])
            rr = (rr + n_reports) % k
        elif scheme == "maxaoi":
            selected = np.argsort(-ages, kind="stable")[:n_reports]
        elif scheme == "greedy":
            voi = costs[np.arange(k), ages + 1] - costs[:, 0]
            selected = np.argsort(-voi, kind="stable")[:n_reports]
        elif scheme == "whittle":
            index = wtab[np.arange(k), ages]
            selected = np.argsort(-index, kind="stable")[:n_reports]
        else:
            raise ValueError(f"unknown scheme: {scheme}")
        successful = selected[uniforms[step, selected] < success_prob]
        ages += 1
        ages[successful] = 0
        if int(ages.max()) >= costs.shape[1] - 1:
            raise RuntimeError("increase AMAX: packet-loss age reached table boundary")
    return total / samples


def rmab_lower_bound(costs, n_reports):
    """Exact Lagrangian-relaxation bound for the fixed-reset age arms."""
    base = costs[:, :-1]
    prefix = np.cumsum(base, axis=1)
    lengths = np.arange(1, base.shape[1] + 1)
    candidates = np.unique(np.concatenate(([0.0], whittle_table(costs).ravel())))
    candidates = candidates[candidates >= 0]
    best_value = -np.inf
    best_lambda = 0.0
    boundary_threshold = False
    for lam in candidates:
        cycle_means = (prefix + lam) / lengths[None, :]
        minimizers = np.argmin(cycle_means, axis=1)
        value = cycle_means[np.arange(costs.shape[0]), minimizers].sum() - lam * n_reports
        if value > best_value:
            best_value = float(value)
            best_lambda = float(lam)
            boundary_threshold = bool(np.any(minimizers == base.shape[1] - 1))
    if boundary_threshold:
        raise RuntimeError("increase AMAX: dual threshold reached the boundary")
    return best_value, best_lambda


def mean_ci(values):
    values = np.asarray(values, dtype=float)
    mean = float(values.mean())
    half = 1.984 * float(values.std(ddof=1)) / np.sqrt(values.size)
    return mean, half


def profile(k, n_agile):
    sigw = np.ones(k)
    sigw[:n_agile] = 20.0
    return sigw


def deployment_costs(sigw, gains, amax=AMAX):
    return np.stack([arm_costs(s, g, amax) for s, g in zip(sigw, gains)])


def capped_mdp_optimum(costs, n_reports=1, age_cap=12):
    """Solve the finite capped-age average-cost MDP by Bellman LP."""
    k = costs.shape[0]
    states = np.array(list(product(range(age_cap + 1), repeat=k)), dtype=int)
    actions = list(combinations(range(k), n_reports))
    n_states = len(states)
    n_actions = len(actions)
    powers = (age_cap + 1) ** np.arange(k - 1, -1, -1)
    stage = costs[np.arange(k)[None, :], states].sum(axis=1)
    next_idx = np.empty((n_states, n_actions), dtype=int)
    for ai, action in enumerate(actions):
        nxt = np.minimum(states + 1, age_cap)
        nxt[:, action] = 0
        next_idx[:, ai] = nxt @ powers

    rows = []
    cols = []
    data = []
    rhs = np.repeat(stage, n_actions)
    row = 0
    for si in range(n_states):
        for ai in range(n_actions):
            rows.extend((row, row, row))
            cols.extend((0, 1 + si, 1 + next_idx[si, ai]))
            data.extend((1.0, 1.0, -1.0))
            row += 1
    aub = coo_matrix((data, (rows, cols)), shape=(row, n_states + 1)).tocsr()
    objective = np.zeros(n_states + 1)
    objective[0] = -1.0
    bounds = [(None, None)] * (n_states + 1)
    bounds[1] = (0.0, 0.0)
    result = linprog(objective, A_ub=aub, b_ub=rhs, bounds=bounds, method="highs")
    if not result.success:
        raise RuntimeError(f"Bellman LP failed: {result.message}")

    # A nearly undiscounted (Blackwell) policy avoids arbitrary choices among
    # degenerate Bellman-LP bias solutions; the LP value remains the exact
    # finite-MDP optimum reported in the paper.
    beta = 0.9999
    value = np.zeros(n_states)
    for _ in range(200000):
        updated = np.min(stage[:, None] + beta * value[next_idx], axis=1)
        updated -= updated[0]
        if np.max(np.abs(updated - value)) < 1e-11:
            value = updated
            break
        value = updated
    optimal_action = np.argmin(stage[:, None] + beta * value[next_idx], axis=1)
    wtab = whittle_table(costs)

    def simulate_finite(which):
        ages = np.zeros(k, dtype=int)
        total = 0.0
        max_seen = 0
        seen = {}
        for step in range(100000):
            idx = int(ages @ powers)
            key = tuple(ages)
            if key in seen:
                previous_step, previous_total = seen[key]
                return (total - previous_total) / (step - previous_step), max_seen
            seen[key] = (step, total)
            total += stage[idx]
            if which == "optimal":
                action = actions[optimal_action[idx]]
            else:
                index = wtab[np.arange(k), ages]
                action = tuple(np.argsort(-index, kind="stable")[:n_reports])
            active = np.zeros(k, dtype=bool)
            active[list(action)] = True
            ages = np.where(active, 0, np.minimum(ages + 1, age_cap))
            max_seen = max(max_seen, int(ages.max()))
        raise RuntimeError("finite-policy cycle was not detected")

    opt_sim, opt_age = simulate_finite("optimal")
    wits, wits_age = simulate_finite("whittle")
    return {
        "lp_optimum": float(result.x[0]),
        "optimal_sim": float(opt_sim),
        "wits": float(wits),
        "optimal_max_age": opt_age,
        "wits_max_age": wits_age,
        "states": n_states,
    }


def benchmark_online_latency(k_values, seed=20260824, slots=2000, repeats=7):
    """Median Python latency per scheduling decision for scalable policies."""
    rng = np.random.default_rng(seed)
    slow = arm_costs(1.0, 1.0)
    agile = arm_costs(20.0, 1.0)
    latency = {"maxaoi": [], "greedy": [], "whittle": []}
    for k in k_values:
        costs = np.stack([agile if i % 5 == 0 else slow for i in range(k)])
        wtab = whittle_table(costs)
        arm_ids = np.arange(k)
        age_samples = rng.integers(0, 41, size=(slots, k), dtype=np.int16)
        n_reports = max(1, k // 6)

        def run(which):
            checksum = 0
            start = time.perf_counter_ns()
            for ages in age_samples:
                if which == "maxaoi":
                    scores = ages
                elif which == "greedy":
                    scores = costs[arm_ids, ages + 1] - costs[:, 0]
                else:
                    scores = wtab[arm_ids, ages]
                selected = np.argsort(-scores, kind="stable")[:n_reports]
                checksum += int(selected[0])
            elapsed = time.perf_counter_ns() - start
            return elapsed / (1000.0 * slots), checksum

        # Warm caches and retain a checksum so the selection work is observable.
        for scheme in latency:
            run(scheme)
            samples = [run(scheme)[0] for _ in range(repeats)]
            latency[scheme].append(float(np.median(samples)))
    return latency


def main():
    rng = np.random.default_rng(20260823)
    k = 6
    caps = np.arange(1, 7)
    deployments = rng.uniform(0.5, 1.5, size=(N_DEPLOYMENTS, k))
    sigw = profile(k, 1)

    results = {scheme: {int(n): [] for n in caps} for scheme in ORDER}
    bounds = {int(n): [] for n in caps}
    max_age = 0
    for dep, gains in enumerate(deployments):
        costs = deployment_costs(sigw, gains)
        for n in caps:
            lb, _ = rmab_lower_bound(costs, int(n))
            bounds[int(n)].append(lb)
            for scheme in ORDER:
                value, seen = policy_cost(costs, scheme, int(n))
                results[scheme][int(n)].append(value)
                max_age = max(max_age, seen)
        if (dep + 1) % 20 == 0:
            print(f"completed {dep + 1}/{N_DEPLOYMENTS} deployments", flush=True)

    means = {scheme: [] for scheme in ORDER}
    cis = {scheme: [] for scheme in ORDER}
    bound_mean = []
    for n in caps:
        for scheme in ORDER:
            rmse = np.sqrt(np.asarray(results[scheme][int(n)]) / k)
            mean, ci = mean_ci(rmse)
            means[scheme].append(mean)
            cis[scheme].append(ci)
        bound_mean.append(float(np.mean(bounds[int(n)])))
    bound_rmse = np.array([
        np.mean(np.sqrt(np.asarray(bounds[int(n)]) / k)) for n in caps
    ])
    wits_mse = np.array([np.mean(results["whittle"][int(n)]) for n in caps])
    gap = np.maximum(
        0.0,
        100.0 * (wits_mse - np.asarray(bound_mean)) / np.asarray(bound_mean),
    )
    gap_by_scheme = {}
    for scheme in ORDER:
        scheme_mse = np.array([
            np.mean(results[scheme][int(n)]) for n in caps
        ])
        gap_by_scheme[scheme] = np.maximum(
            0.0,
            100.0 * (scheme_mse - np.asarray(bound_mean))
            / np.asarray(bound_mean),
        )

    agile_counts = np.arange(0, 6)
    hetero = {scheme: [] for scheme in ORDER}
    hetero_samples = {scheme: [] for scheme in ORDER}
    for n_agile in agile_counts:
        per_scheme = {scheme: [] for scheme in ORDER}
        for gains in deployments:
            costs = deployment_costs(profile(k, int(n_agile)), gains)
            for scheme in ORDER:
                value, _ = policy_cost(costs, scheme, 2)
                per_scheme[scheme].append(np.sqrt(value / k))
        for scheme in ORDER:
            hetero[scheme].append(float(np.mean(per_scheme[scheme])))
            hetero_samples[scheme].append(np.asarray(per_scheme[scheme]))

    dp_specs = [
        ("0 agile", np.array([1.0, 1.0, 1.0]), np.array([1.0, 1.0, 1.0])),
        ("1 agile", np.array([20.0, 1.0, 1.0]), np.array([1.0, 1.0, 1.0])),
        ("2 agile", np.array([20.0, 20.0, 1.0]), np.array([1.0, 1.0, 1.0])),
        ("3 agile", np.array([20.0, 20.0, 20.0]), np.array([1.0, 1.0, 1.0])),
        ("mixed sensing", np.array([12.0, 4.0, 1.0]), np.array([0.55, 1.0, 1.45])),
        ("mixed dynamics", np.array([20.0, 8.0, 1.0]), np.array([0.55, 1.0, 1.45])),
    ]
    dp_results = []
    for label, dp_sigw, dp_gain in dp_specs:
        costs = deployment_costs(dp_sigw, dp_gain, amax=AMAX)
        out = capped_mdp_optimum(costs, n_reports=1, age_cap=12)
        out["label"] = label
        out["optimal_rmse"] = np.sqrt(out["lp_optimum"] / 3.0)
        out["wits_rmse"] = np.sqrt(out["wits"] / 3.0)
        raw_gap = 100.0 * (out["wits"] - out["lp_optimum"]) / out["lp_optimum"]
        out["gap_percent"] = 0.0 if abs(raw_gap) < 1e-10 else max(0.0, raw_gap)
        dp_results.append(out)
        print(label, out, flush=True)

    scale_k = np.array([6, 10, 20, 50, 100, 200, 500, 1000])
    latency_us = benchmark_online_latency(scale_k)

    # Out-of-model stress test: acknowledged i.i.d. delivery failures. The
    # reliable-delivery index is reused as a heuristic, not re-derived here.
    success_probabilities = np.array([1.0, 0.9, 0.7, 0.5])
    loss_rng = np.random.default_rng(20260825)
    packet_loss_rmse = {scheme: [] for scheme in ORDER}
    for success_prob in success_probabilities:
        per_scheme = {scheme: [] for scheme in ORDER}
        for gains in deployments:
            costs = deployment_costs(sigw, gains, amax=480)
            uniforms = loss_rng.random((T_SIM, k))
            for scheme in ORDER:
                value = packet_loss_policy_cost(
                    costs, scheme, 1, float(success_prob), uniforms
                )
                per_scheme[scheme].append(np.sqrt(value / k))
        for scheme in ORDER:
            packet_loss_rmse[scheme].append(float(np.mean(per_scheme[scheme])))

    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.05),
                             gridspec_kw={"wspace": 0.34})
    # Show deployment-level variation behind the means and confidence bands.
    scheme_offsets = np.linspace(-0.12, 0.12, len(ORDER))
    deployment_jitter = np.linspace(-0.045, 0.045, N_DEPLOYMENTS)
    for offset, scheme in zip(scheme_offsets, ORDER):
        color = SCHEMES[scheme][1]
        for j, n in enumerate(caps):
            sample = np.sqrt(np.asarray(results[scheme][int(n)]) / k)
            x_sample = n + offset + deployment_jitter
            axes[0].scatter(x_sample, sample, s=4.0, color=color,
                            alpha=0.16, linewidths=0, zorder=1)
    for scheme in ORDER:
        label, color, marker = SCHEMES[scheme]
        y = np.asarray(means[scheme])
        ci = np.asarray(cis[scheme])
        axes[0].plot(caps, y, color=color, marker=marker,
                     linewidth=1.8 if scheme == "whittle" else 1.1,
                     markersize=6.5 if scheme == "whittle" else 4, label=label)
        axes[0].fill_between(caps, y - ci, y + ci, color=color, alpha=0.12, linewidth=0)
    axes[0].plot(caps, bound_rmse, "k--", linewidth=1.0, label="RMAB bound")
    axes[0].set_xlabel("Report cap $N$")
    axes[0].set_ylabel("Position RMSE (m)")
    axes[0].set_xticks(caps)
    axes[0].set_title("(a) Accuracy under report scarcity", pad=3)

    for scheme in ORDER:
        label, color, marker = SCHEMES[scheme]
        axes[1].plot(caps, gap_by_scheme[scheme], color=color, marker=marker,
                     linewidth=1.8 if scheme == "whittle" else 1.1,
                     markersize=6.5 if scheme == "whittle" else 4,
                     label=label)
    axes[1].axhline(0, color="black", linewidth=0.7)
    axes[1].set_xlabel("Report cap $N$")
    axes[1].set_ylabel(r"MSE gap to bound (\%)")
    axes[1].set_xticks(caps)
    axes[1].set_yscale("symlog", linthresh=0.01, linscale=0.8)
    axes[1].set_yticks([0, 0.01, 0.1, 1, 10, 100])
    axes[1].set_title("(b) Policy gap to relaxation bound", pad=3)

    for scheme in ORDER:
        label, color, marker = SCHEMES[scheme]
        for j, n_agile in enumerate(agile_counts):
            axes[2].scatter(
                n_agile + scheme_offsets[ORDER.index(scheme)] + deployment_jitter,
                hetero_samples[scheme][j], s=4.0, color=color,
                alpha=0.16, linewidths=0, zorder=1,
            )
        axes[2].plot(agile_counts, hetero[scheme], color=color, marker=marker,
                     linewidth=1.8 if scheme == "whittle" else 1.1,
                     markersize=6.5 if scheme == "whittle" else 4, label=label)
    axes[2].set_xlabel("Number of agile targets")
    axes[2].set_ylabel("Position RMSE (m)")
    axes[2].set_xticks(agile_counts)
    axes[2].set_title("(c) Heterogeneous target dynamics", pad=3)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, 1.035), columnspacing=1.0, handletextpad=0.35)
    fig.tight_layout(rect=(0, 0, 1, 0.90), pad=0.45)
    fig.savefig("fig2.pdf", bbox_inches="tight")
    fig.savefig("fig2.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.05),
                             gridspec_kw={"width_ratios": [1.22, 1.10, 1.10],
                                          "wspace": 0.34})
    labels = [item["label"].replace(" ", "\n") for item in dp_results]
    x = np.arange(len(labels), dtype=float)
    # The two policies are exactly tied in five cases.  Small within-case
    # horizontal offsets make both series visible without changing values.
    x_exact = x - 0.10
    x_wits = x + 0.10
    for xi, item in zip(x, dp_results):
        axes[0].plot([xi - 0.10, xi + 0.10],
                     [item["optimal_rmse"], item["wits_rmse"]],
                     color="#aaaaaa", linewidth=0.7, zorder=1)
    axes[0].plot(x_exact, [item["optimal_rmse"] for item in dp_results],
                 color="#666666", marker="o", markersize=5.2,
                 markerfacecolor="white", markeredgewidth=1.0,
                 linestyle="--", linewidth=1.0, label="Exact MDP", zorder=3)
    axes[0].plot(x_wits, [item["wits_rmse"] for item in dp_results],
                 color=SCHEMES["whittle"][1], marker="s", markersize=4.2,
                 linewidth=1.4, label="WITS", zorder=4)
    for xi, item in zip(x, dp_results):
        ymax = max(item["optimal_rmse"], item["wits_rmse"])
        axes[0].annotate(
            rf"$\Delta$ {item['gap_percent']:.3f}\%",
            (xi, ymax), xytext=(0, 6), textcoords="offset points",
            ha="center", va="bottom", fontsize=4.8, color="#444444",
        )
    axes[0].set_xticks(x, labels)
    axes[0].tick_params(axis="x", labelsize=5.4, pad=2)
    axes[0].set_ylabel("Position RMSE (m)")
    yvals = np.array([item["optimal_rmse"] for item in dp_results] +
                     [item["wits_rmse"] for item in dp_results])
    axes[0].set_ylim(float(yvals.min() - 0.08), float(yvals.max() + 0.10))
    axes[0].set_title("(a) Exact MDP versus WITS", pad=3)
    axes[0].legend(frameon=False, loc="upper left", fontsize=6.1)
    ages = np.arange(0, 41)
    for sig, label, color, marker in [
        (1.0, "slow target", "#4477AA", "v"),
        (20.0, "agile target", "#CC3311", "s"),
    ]:
        costs = arm_costs(sig, 1.0)
        index = whittle_table(costs[None, :])[0]
        axes[1].plot(ages, index[ages], color=color, marker=marker, markevery=2,
                     markersize=2.7, linewidth=1.4, label=label)
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Report age $a$ (slots)")
    axes[1].set_ylabel("Whittle index $W_k(a)$")
    axes[1].set_title("(b) Age- and dynamics-aware urgency", pad=3)
    axes[1].legend(frameon=False, loc="upper left", fontsize=6.4)

    for scheme, marker in [("maxaoi", "s"), ("greedy", "D"), ("whittle", "*")]:
        label, color, _ = SCHEMES[scheme]
        axes[2].plot(scale_k, latency_us[scheme], color=color, marker=marker,
                     linewidth=1.5 if scheme == "whittle" else 1.0,
                     markersize=5.0 if scheme == "whittle" else 3.2,
                     label=label)
    axes[2].set_xscale("log")
    axes[2].set_yscale("log")
    axes[2].set_xlabel("Number of streams $K$")
    axes[2].set_ylabel(r"Decision latency ($\mu$s)")
    axes[2].set_title("(c) Online scalability", pad=3)
    axes[2].set_xticks([10, 100, 1000], ["10", "100", "1000"])
    axes[2].legend(frameon=False, loc="upper left", fontsize=6.1)
    fig.tight_layout(pad=0.45)
    fig.savefig("fig3.pdf", bbox_inches="tight")
    fig.savefig("fig3.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "caps": caps.tolist(),
        "rmse_mean": means,
        "rmse_ci95_halfwidth": cis,
        "bound_rmse": bound_rmse.tolist(),
        "wits_mse_gap_percent": gap.tolist(),
        "gap_to_bound_percent": {
            scheme: values.tolist() for scheme, values in gap_by_scheme.items()
        },
        "agile_counts": agile_counts.tolist(),
        "heterogeneity_rmse": hetero,
        "dp": dp_results,
        "scalability": {
            "K": scale_k.tolist(),
            "latency_us_per_decision": latency_us,
            "slots_per_repeat": 2000,
            "repeats": 7,
            "platform": "Python 3.12, AMD Ryzen 7 7700",
        },
        "packet_loss_stress_test": {
            "success_probability": success_probabilities.tolist(),
            "rmse_mean": packet_loss_rmse,
            "report_cap": 1,
            "horizon": T_SIM,
            "warmup": WARMUP,
            "deployments": N_DEPLOYMENTS,
            "seed": 20260825,
            "scope": "ACK-driven heuristic test outside reliable-delivery theorem",
        },
        "max_age_observed": max_age,
        "deployments": N_DEPLOYMENTS,
        "seed": 20260823,
    }
    with open("simulation_results.json", "w", encoding="ascii") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
