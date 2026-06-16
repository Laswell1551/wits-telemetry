# =====================================================================
#  sim_telemetry.py -- reference simulator for the IEEE WCL paper
#
#  "A Whittle-Index Approach to Value-of-Information Telemetry Scheduling
#   for ISAC-Enabled Low-Altitude UAV Swarms"
#
#  Telemetry scheduling over a shared uplink (at most N of K reports per slot)
#  is cast as a RESTLESS MULTI-ARMED BANDIT: each stream is an arm, the state
#  is the FC's predicted error covariance (age since last report), the action
#  is transmit / idle. We schedule by a closed-form WHITTLE INDEX that couples
#  the ISAC sensing power into the index, and jointly water-fill the power.
#
#  Running  python sim_telemetry.py  regenerates fig2/fig3 and prints every
#  reported number from fixed random seeds.
#    fig2 : (a) RMSE vs per-slot cap N + RMAB lower bound,
#           (b) optimality gap (% above bound) vs N,
#           (c) robustness vs target heterogeneity.
#    fig3 : (a) ISAC sensing-power: equal vs index-coupled water-filling,
#           (b) the closed-form Whittle index W(age) (slow vs agile, 2 powers).
#  License: MIT.
# =====================================================================
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def log(*a): print(*a); sys.stdout.flush()

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 9, "axes.labelsize": 8.5,
    "axes.titlesize": 9, "legend.fontsize": 6.6, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "lines.linewidth": 1.3, "lines.markersize": 4.5,
    "axes.grid": True, "grid.linestyle": ":", "grid.linewidth": 0.5, "grid.alpha": 0.6,
})
SCHEMES = {
    "periodic": ("Periodic",        "#1f77b4", "v"),
    "maxaoi":   ("Max-AoI",         "#2ca02c", "s"),
    "greedy":   ("Greedy-VoI",      "#8c564b", "D"),
    "lyap":     ("Lyapunov (dual)", "#ff7f0e", "o"),
    "whittle":  ("Whittle (prop.)", "#d62728", "*"),
}
ORDER = ["periodic", "maxaoi", "greedy", "lyap", "whittle"]

# ------------------------------ model --------------------------------
TS, KAPPA = 0.1, 1.0
I3, I6 = np.eye(3), np.eye(6)
Z3 = np.zeros((3, 3))
A = np.block([[I3, TS * I3], [Z3, I3]])
C = np.block([[I3, Z3]])
G = np.block([[0.5 * TS**2 * I3], [TS * I3]])
GGt = G @ G.T
HMAX = 80                                       # index / threshold horizon

Apow = [I6.copy()]
for j in range(1, HMAX + 1):
    Apow.append(A @ Apow[-1])
CAj = np.stack([C @ Ap for Ap in Apow])         # (HMAX+1, 3, 6)
qpos = np.zeros(HMAX + 1)
_Qacc = np.zeros((6, 6))
for j in range(1, HMAX + 1):
    _Qacc = _Qacc + Apow[j - 1] @ GGt @ Apow[j - 1].T
    qpos[j] = np.trace(C @ _Qacc @ C.T)

def kalman_update(Pm, r):
    S = C @ Pm @ C.T + r * I3
    Gain = Pm @ C.T @ np.linalg.inv(S)
    return (I6 - Gain @ C) @ Pm, Gain

def sigw_profile(K, n_agile):
    arr = np.full(K, 1.0); arr[:n_agile] = 20.0
    return arr

def whittle_all(Pp, sigw2, ages):
    """Vectorized closed-form renewal Whittle index for all K arms:
       W_k = a_k * h_k(a_k+1) - sum_{j=1}^{a_k} h_k(j),
       h_k(j) = predicted position-error trace at age j after the (power-coupled)
       reset Pp_k.  Increasing in age and in sensing power (sharper reset)."""
    # t1[k,j] = Tr(C A^j Pp_k A^jT C^T)
    t1 = np.einsum('him,kml,hil->kh', CAj, Pp, CAj)        # (K, HMAX+1)
    h = t1 + sigw2[:, None] * qpos[None, :]                # (K, HMAX+1)
    csum = np.cumsum(h, axis=1)                            # csum[k,a]=sum_{0..a}
    K = Pp.shape[0]; kk = np.arange(K)
    a = np.clip(ages.astype(int) + 1, 1, HMAX - 1)
    return a * h[kk, a + 1] - (csum[kk, a] - h[:, 0])

def alloc_power(mode, spos, g, P_max, K):
    """Sensing-power allocation, sum_k p_k = P_max.  'joint' = water-filling
    that equalizes the marginal VoI d(nu_k)/d(p_k) (couples into the index)."""
    if mode == "equal":
        return np.full(K, P_max / K)
    a = KAPPA / g
    tot = lambda mu: np.sum(np.maximum(0.0, np.sqrt(a / mu) - a / spos))
    lo, hi = 1e-9, 1e9
    for _ in range(60):
        mid = np.sqrt(lo * hi)
        if tot(mid) > P_max: lo = mid
        else: hi = mid
    p = np.maximum(np.sqrt(a / np.sqrt(lo * hi)) - a / spos, 1e-4 * P_max / K)
    return p

# --------------------------- RMAB lower bound ------------------------
def arm_cycle_cost(sigw2, r, taumax=60, iters=40):
    """Steady-state average position cost of serving an arm every tau slots,
    for tau=1..taumax (periodic covariance orbit; carries velocity memory)."""
    Q = sigw2 * GGt
    costs = np.zeros(taumax + 1)
    for tau in range(1, taumax + 1):
        P = 5.0 * I6
        for _ in range(iters):
            Ppost, _ = kalman_update(P, r)
            Pj = Ppost; acc = np.trace(C @ Pj @ C.T)
            for _j in range(1, tau):
                Pj = A @ Pj @ A.T + Q
                acc += np.trace(C @ Pj @ C.T)
            cyc = acc / tau
            P = A @ Pj @ A.T + Q
        costs[tau] = cyc
    return costs

def lower_bound(N, K, sigw, g, P_max, taumax=60):
    """RMAB Lagrangian-dual lower bound (valid by weak duality):
       bound = max_{lambda>=0}  sum_k min_tau [cost_k(tau) + lambda/tau] - lambda*N,
    where cost_k(tau) is the steady-state cost of serving arm k every tau slots.
    This lower-bounds the cost of the per-slot N-cap problem; allowing time-shared
    (fractional-rate) thresholds, it is always <= any achievable policy."""
    r = KAPPA / (np.full(K, P_max / K) * g)
    cost_tau = np.stack([arm_cycle_cost(sigw[k] ** 2, r[k], taumax)[1:] for k in range(K)])
    invtau = 1.0 / np.arange(1, taumax + 1)                 # activation rate per threshold
    def gdual(lam):
        return np.sum(np.min(cost_tau + lam * invtau[None, :], axis=1)) - lam * N
    lams = np.concatenate([[0.0], np.geomspace(1e-4, 1e7, 600)])
    bound = max(gdual(l) for l in lams)
    return np.sqrt(max(bound, 0.0) / K)

# ------------------------------- simulate ----------------------------
def simulate(scheme, N, K=6, T=2500, n_mc=10, n_agile=1, V=1.0,
             power_mode="equal", P_max=None, g_lo=0.5, g_hi=1.5,
             sigw_override=None, seed=0):
    rng = np.random.default_rng(seed)
    if P_max is None: P_max = float(K)
    sigw = (np.full(K, sigw_override) if sigw_override is not None
            else sigw_profile(K, n_agile))
    Qk = (sigw[:, None, None] ** 2) * GGt[None]
    rho = N / K
    se_tot = 0.0; cnt_tot = 0; tx = 0; per_run = []; warm = T // 5
    for mc in range(n_mc):
        g = rng.uniform(g_lo, g_hi, size=K)
        x = np.concatenate([rng.normal(0, 8, (K, 3)), rng.normal(0, 3, (K, 3))], 1)
        xhat = x.copy(); P = np.repeat((5.0 * I6)[None], K, 0)
        aoi = np.zeros(K); Z = np.zeros(K); rr = 0; se_run = 0.0; cnt_run = 0
        for t in range(T):
            x = x @ A.T + (sigw[:, None] * rng.normal(size=(K, 3))) @ G.T
            Pm = A @ P @ A.T + Qk
            trPm = np.trace(Pm, axis1=1, axis2=2)
            spos = np.trace(C @ Pm @ C.T, axis1=1, axis2=2) / 3.0
            p = alloc_power(power_mode, spos, g, P_max, K)
            r = KAPPA / (p * g)
            Rk = r[:, None, None] * I3[None]
            z = x @ C.T + np.sqrt(r)[:, None] * rng.normal(size=(K, 3))
            S = C @ Pm @ C.T + Rk
            Gain = Pm @ C.T @ np.linalg.inv(S)
            Pp = (I6[None] - Gain @ C) @ Pm
            nu = trPm - np.trace(Pp, axis1=1, axis2=2)
            if scheme == "periodic":
                Sset = [(rr + j) % K for j in range(N)]; rr = (rr + N) % K
            elif scheme == "maxaoi":
                Sset = list(np.argsort(-aoi)[:N])
            elif scheme == "greedy":
                Sset = list(np.argsort(-nu)[:N])
            elif scheme == "lyap":
                mar = V * nu - Z; c = np.where(mar > 0)[0]
                Sset = list(c[np.argsort(-mar[c])][:N])
            elif scheme == "whittle":
                W = whittle_all(Pp, sigw ** 2, aoi)
                Sset = list(np.argsort(-W)[:N])
            sel = np.zeros(K, bool); sel[Sset] = True
            xhat_m = xhat @ A.T
            innov = z - xhat_m @ C.T
            xhat = np.where(sel[:, None], xhat_m + np.einsum('kij,kj->ki', Gain, innov), xhat_m)
            P = np.where(sel[:, None, None], Pp, Pm)
            aoi = np.where(sel, 0.0, aoi + 1.0); tx += int(sel.sum())
            if scheme == "lyap":
                Z = np.maximum(Z + sel.astype(float) - rho, 0.0)
            if t >= warm:
                perr = (x - xhat) @ C.T
                se_run += float(np.sum(perr ** 2)); cnt_run += K
        se_tot += se_run; cnt_tot += cnt_run
        per_run.append(np.sqrt(se_run / max(1, cnt_run)))
    rmse = float(np.sqrt(se_tot / cnt_tot))
    sem = float(np.std(per_run) / np.sqrt(n_mc))
    return dict(rmse=rmse, sem=sem, rate=tx / (n_mc * T * K) / TS)

def index_curve(sigw2, r, amax=28):
    """W(age) for one arm (steady-state reset at noise r), for the index plot."""
    Ppost, _ = kalman_update(np.diag([50, 50, 50, 50, 50, 50.]), r)
    # iterate to a representative served-posterior
    for _ in range(40):
        Ppost, _ = kalman_update(A @ Ppost @ A.T + sigw2 * GGt, r)
    ages = np.arange(1, amax + 1)
    W = whittle_all(np.repeat(Ppost[None], amax, 0),
                    np.full(amax, sigw2), ages - 1)
    return ages, W

if __name__ == "__main__":
    K = 6
    Ns = np.array([1, 2, 3, 4, 5])
    log("=== RMSE vs per-slot cap N (K=6, 1 agile + 5 slow) ===")
    res = {s: {"rmse": [], "sem": []} for s in ORDER}; lb = []
    g_nom = np.full(K, 1.0)
    for N in Ns:
        for s in ORDER:
            o = simulate(s, int(N), seed=1)
            res[s]["rmse"].append(o["rmse"]); res[s]["sem"].append(o["sem"])
        lb.append(lower_bound(int(N), K, sigw_profile(K, 1), g_nom, float(K)))
    lb = np.array(lb)
    for s in ORDER:
        log(f"  {SCHEMES[s][0]:16s} {np.round(res[s]['rmse'], 3)}")
    log(f"  {'RMAB bound':16s} {np.round(lb, 3)}")
    gap = {s: 100 * (np.array(res[s]["rmse"]) - lb) / lb for s in ORDER}

    # robustness vs #agile at N=2
    nags = np.array([0, 1, 2, 3, 4])
    log("\n=== Robustness: RMSE vs #agile (N=2) ===")
    rob = {s: [] for s in ["periodic", "greedy", "lyap", "whittle"]}
    for s in rob:
        for na in nags:
            rob[s].append(simulate(s, 2, n_agile=int(na), seed=5)["rmse"])
        log(f"  {SCHEMES[s][0]:16s} {np.round(rob[s], 3)}")

    # ISAC sensing power, measurement-limited regime
    pratios = np.array([0.25, 0.5, 1.0, 2.0, 4.0])
    SPK = dict(sigw_override=3.0, g_lo=0.15, g_hi=1.0)
    log("\n=== ISAC power: equal vs water-filling (meas.-limited) ===")
    sp_eq = [simulate("whittle", 2, power_mode="equal", P_max=pr * K, seed=7, **SPK)["rmse"] for pr in pratios]
    sp_jt = [simulate("whittle", 2, power_mode="joint", P_max=pr * K, seed=7, **SPK)["rmse"] for pr in pratios]
    sp_gain = 100 * (np.array(sp_eq) - np.array(sp_jt)) / np.array(sp_eq)
    log(f"  equal {np.round(sp_eq,3)}\n  joint {np.round(sp_jt,3)}\n  gain  {np.round(sp_gain,1)} %")

    # index curves: slow vs agile, two power levels
    aS, WS = index_curve(1.0 ** 2, KAPPA / (1.0 * 1.0))     # slow stream
    aA, WA = index_curve(20.0 ** 2, KAPPA / (1.0 * 1.0))    # agile stream

    # =================== Fig. 2 ===================
    fig, ax = plt.subplots(1, 3, figsize=(7.16, 1.62))
    for s in ORDER:
        lb_, col, mk = SCHEMES[s]; lw = 1.9 if s == "whittle" else 1.1; ms = 8 if s == "whittle" else 4.5
        m = np.array(res[s]["rmse"]); e = 1.96 * np.array(res[s]["sem"])
        ax[0].plot(Ns, m, marker=mk, color=col, label=lb_, lw=lw, ms=ms)
        ax[0].fill_between(Ns, m - e, m + e, color=col, alpha=0.15, lw=0)
    ax[0].plot(Ns, lb, "k--", lw=1.0, label="RMAB bound")
    ax[0].set_xlabel("Per-slot cap $N$"); ax[0].set_ylabel("Average RMSE (m)"); ax[0].set_title("(a)")
    ax[0].set_xticks(Ns)
    for s in ["greedy", "lyap", "whittle"]:
        lb_, col, mk = SCHEMES[s]
        ax[1].plot(Ns, gap[s], marker=mk, color=col, lw=1.9 if s == "whittle" else 1.1,
                   ms=8 if s == "whittle" else 4.5, label=lb_)
    ax[1].set_xlabel("Per-slot cap $N$"); ax[1].set_ylabel("Gap to bound (\\%)"); ax[1].set_title("(b)")
    ax[1].set_xticks(Ns)
    for s in ["periodic", "greedy", "lyap", "whittle"]:
        lb_, col, mk = SCHEMES[s]
        ax[2].plot(nags, rob[s], marker=mk, color=col, lw=1.9 if s == "whittle" else 1.1,
                   ms=8 if s == "whittle" else 4.5, label=lb_)
    ax[2].set_xlabel("Number of agile targets"); ax[2].set_ylabel("Average RMSE (m)"); ax[2].set_title("(c)")
    ax[2].set_xticks(nags)
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.16),
               frameon=False, columnspacing=1.0, handlelength=1.5, handletextpad=0.4)
    fig.tight_layout(pad=0.4)
    fig.savefig("fig2.pdf", bbox_inches="tight"); fig.savefig("fig2.png", dpi=300, bbox_inches="tight")
    log("saved fig2")

    # =================== Fig. 3 ===================
    fig3, ax3 = plt.subplots(1, 2, figsize=(4.9, 1.66))
    ax3[0].plot(pratios, sp_eq, "-o", color="#7f7f7f", ms=4.5, label="Equal power")
    ax3[0].plot(pratios, sp_jt, "-*", color="#d62728", ms=8, lw=1.8, label="Water-filling")
    ax3[0].set_xlabel("Sensing-power budget $P_{\\max}/K$"); ax3[0].set_ylabel("Average RMSE (m)")
    ax3[0].set_xscale("log", base=2); ax3[0].set_title("(a)"); ax3[0].legend(handlelength=1.4)
    ax3[1].plot(aS, WS, "-v", color="#1f77b4", ms=4, label="slow target")
    ax3[1].plot(aA, WA, "-s", color="#d62728", ms=5, label="agile target")
    ax3[1].set_xlabel("Age $a$ (slots)"); ax3[1].set_ylabel("Whittle index $W(a)$")
    ax3[1].set_yscale("log"); ax3[1].set_title("(b)"); ax3[1].legend(handlelength=1.4)
    fig3.tight_layout(pad=0.4)
    fig3.savefig("fig3.pdf", bbox_inches="tight"); fig3.savefig("fig3.png", dpi=300, bbox_inches="tight")
    log("saved fig3")

    log("\n=== key numbers ===")
    i1 = list(Ns).index(1)
    log(f"  N=1: Whittle {res['whittle']['rmse'][i1]:.2f} (gap {gap['whittle'][i1]:.1f}%), "
        f"Greedy {res['greedy']['rmse'][i1]:.2f} (gap {gap['greedy'][i1]:.1f}%), bound {lb[i1]:.2f}")
    log(f"  water-filling gain (meas.-limited): {sp_gain.max():.1f}% .. {sp_gain.min():.1f}%")
