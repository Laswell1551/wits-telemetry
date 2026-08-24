# WITS: Fixed-Reset Whittle-Index Telemetry Scheduling

Reference implementation for the manuscript

> **Whittle-Index Telemetry Scheduling for Remote Estimation in ISAC-Enabled
> UAV Swarms**
>
> Jiaqi Lin, Shi Yan, Shenhu Zhang, and Mugen Peng.

Each UAV continuously runs a steady-state local Kalman filter. When scheduled,
it reports its current local estimate, so the fusion-center covariance resets to
the stream-specific local posterior covariance. With the sensing configuration
fixed over a scheduling epoch, the remote covariance is therefore an exact
function of the zero-based report age `a`.

For the position-error sequence `c_k(a)`, the implemented Whittle index is

```text
W_k(a) = (a + 1) c_k(a + 1) - sum_{j=0}^a c_k(j).
```

The scheduler reports the `N` streams with the largest indices in each slot.
Sensing power and geometry determine each local steady-state covariance, but
they are not reallocated in response to the same-slot scheduling decision.

## Reproduce

```bash
pip install -r requirements.txt
python sim_telemetry.py
```

The script uses seed `20260823` and writes:

| Output | Content |
| --- | --- |
| `fig2.pdf`, `fig2.png` | RMSE versus report cap, the model-matched RMAB bound gap, and target heterogeneity |
| `fig3.pdf`, `fig3.png` | Exact capped-MDP comparison, Whittle-index growth with age, and online scalability |
| `simulation_results.json` | All plotted and manuscript-reported numerical values |

The default experiment averages 100 paired sensing deployments. It also solves
a `K=3`, `N=1`, `13^3=2197`-state average-cost MDP by a Bellman linear program
and cross-checks the resulting policy by deterministic cycle simulation. It
also benchmarks online decision latency for `K=6,10,20,50,100,200,500,1000`.
An acknowledged packet-loss stress test uses success probabilities
`1.0,0.9,0.7,0.5`; it reuses the reliable-delivery index as a heuristic and is
not an optimality test for random delivery.

## Main Checks

- At `K=6`, `N=1`, WITS obtains `1.0111 m` position RMSE and a `0.159%`
  MSE gap to the matching Lagrangian-relaxation lower bound.
- With two agile targets and `N=2`, WITS obtains `1.0111 m`, versus `1.0744 m`
  for Greedy-VoI and `1.1507 m` for Max-AoI.
- In six capped-MDP cases, WITS is optimal in five and has a `0.0434%` MSE gap
  in the mixed-sensing case.
- On Python 3.12 with an AMD Ryzen 7 7700, median WITS latency grows from about
  `5.5 us` at `K=6` to `57.1 us` at `K=1000`.
- At report-success probability `0.5` and `N=1`, the ACK-driven stress test
  gives WITS/Greedy-VoI/Max-AoI RMSEs of `1.624/1.680/2.997 m`.
- The largest observed age is `20`, below the precomputation horizon `120`.

## Requirements

- Python 3.9 or newer
- NumPy
- SciPy
- Matplotlib

## Citation

```bibtex
@article{lin2026wits,
  author  = {Lin, Jiaqi and Yan, Shi and Zhang, Shenhu and Peng, Mugen},
  title   = {{Whittle}-Index Telemetry Scheduling for Remote Estimation in
             {ISAC}-Enabled {UAV} Swarms},
  note    = {Manuscript},
  year    = {2026}
}
```

## License

Released under the MIT License.
