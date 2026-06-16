# WITS: Whittle-Index Telemetry Scheduling

Reference implementation for the IEEE *Wireless Communications Letters* paper

> **A Whittle-Index Approach to Value-of-Information Telemetry Scheduling for
> ISAC-Enabled UAV Swarms**
> Jiaqi Lin, Shi Yan, Shenhu Zhang, and Mugen Peng.

A swarm of `K` UAVs remotely estimates heterogeneous 3-D constant-velocity
targets at a fusion center (FC) over a **shared uplink that delivers at most `N`
of `K` reports per slot**. We cast scheduling as a **restless multi-armed bandit**
(RMAB): each stream is an arm whose state is the FC's predicted error covariance,
and the action is whether to report. We schedule by a **closed-form Whittle index**

```
W_k(a_k) = a_k * h_k(a_k + 1) - sum_{j=1..a_k} h_k(j)          (eq. (12))
```

where `a_k` is the age (slots since the last report) and `h_k(j)` is the predicted
position error `j` slots after a report. The index ranks streams by the **urgency**
of their growing uncertainty (age *and* maneuverability), and the ISAC sensing
power is **water-filled** across streams (`r_k = kappa/(p_k g_k)`, eq. (3)).

This single script is the **exact source of Figures 2 and 3** in the paper.

## Key findings reproduced

* In the **scarce regime** (`N=1`), WITS is **within ~8% of an RMAB lower bound**
  and dominates every baseline.
* The myopic **Greedy-VoI** index is **far from optimal** there (**~73% above the
  bound**): it fixates on the fastest target and **starves slowly-varying streams**.
* A **Lyapunov** (drift-plus-penalty) dual scheduler avoids starvation but is
  rigidly fair, hence suboptimal.
* **ISAC sensing-power water-filling** adds a further **~14%** in the
  measurement-limited regime.

## Requirements

```
python >= 3.8
numpy
matplotlib
```

Install with `pip install -r requirements.txt`.

## Reproduce the figures

```bash
python sim_telemetry.py
```

This writes `fig2.{pdf,png}` and `fig3.{pdf,png}` and prints every number quoted
in Section IV. All experiments use `numpy.random.default_rng` with **fixed seeds**,
so the figures and reported values are reproducible across runs and machines.

| Output | Paper element | Content |
| --- | --- | --- |
| `fig2.pdf` (a) | Fig. 2(a) | Tracking RMSE vs per-slot cap `N`, with the RMAB lower bound |
| `fig2.pdf` (b) | Fig. 2(b) | Optimality gap (% above the bound): WITS vs Greedy-VoI vs Lyapunov |
| `fig2.pdf` (c) | Fig. 2(c) | Robustness: RMSE vs number of agile targets |
| `fig3.pdf` (a) | Fig. 3(a) | ISAC sensing-power allocation: equal vs water-filling |
| `fig3.pdf` (b) | Fig. 3(b) | The closed-form Whittle index `W_k(a)` vs age (slow vs agile) |

The script also computes the **RMAB Lagrangian-dual lower bound** (a valid lower
bound on any feasible policy, by weak duality) used to certify near-optimality.

## Sample output

![Fig. 2: Whittle scheduling under a per-slot cap](fig2.png)

*Fig. 2 — (a) RMSE vs `N` with the RMAB bound; (b) optimality gap (WITS stays a few
percent above the bound while Greedy-VoI explodes under scarcity); (c) robustness vs
target heterogeneity.*

![Fig. 3: ISAC power and the Whittle index](fig3.png)

*Fig. 3 — (a) VoI water-filling beats equal sensing power; (b) the closed-form
Whittle index grows with age, far faster for an agile target.*

## Baselines

`Periodic` (round-robin), `Max-AoI` (oldest-first), `Greedy-VoI` (per-slot one-step
VoI), and a `Lyapunov` dual drift-plus-penalty scheduler, all compared against the
proposed `Whittle` index policy under the same per-slot cap `N`.

## Citation

```bibtex
@article{lin2026wits,
  author  = {Lin, Jiaqi and Yan, Shi and Zhang, Shenhu and Peng, Mugen},
  title   = {A {Whittle}-Index Approach to Value-of-Information Telemetry
             Scheduling for {ISAC}-Enabled {UAV} Swarms},
  journal = {IEEE Wireless Communications Letters},
  year    = {2026}
}
```

## License

Released under the MIT License (see [`LICENSE`](LICENSE)).
