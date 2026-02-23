# ph-stochastic

**Progressive Hedging stochastic optimizer** — a clean, standalone implementation
of the Rockafellar & Wets (1991) algorithm for two-stage stochastic programs,
built from scratch without any proprietary or framework-specific dependencies.

> Rockafellar, R.T. & Wets, R. J.-B. (1991).
> *Scenarios and Policy Aggregation in Optimization Under Uncertainty.*
> Mathematics of Operations Research, **16**(1), 119–147.

---

## What is Progressive Hedging?

A **two-stage stochastic program** has the form:

$$\min_{x \in X} \; c^\top x + \mathbb{E}_\xi\bigl[Q(x, \xi)\bigr]$$

where $x$ is a *first-stage* decision taken before uncertainty $\xi$ is revealed, and $Q(x, \xi)$ is the optimal second-stage recourse cost for a given scenario $\xi$.

**Progressive Hedging (PH)** solves this by scenario decomposition.
Each scenario sub-problem is solved independently, then solutions are
nudged toward a shared *consensus* through an augmented Lagrangian penalty.
The algorithm converges to the true stochastic optimum under convexity.

### The four-step loop

| Step | Operation |
|------|-----------|
| **0 Cold start** | Solve each scenario $s$ without augmentation: $\min f_s(x_s, y_s)$ |
| **1 Consensus** | Compute $\bar{x} = \sum_s p_s x_s$ (probability-weighted average) |
| **2a Multiplier update** | $w_s \leftarrow w_s + \rho (x_s - \bar{x})$ |
| **2b Augmented solve** | $\min\; f_s(x_s,y_s) + w_s^\top x_s + \tfrac{\rho}{2}\|x_s - \bar{x}\|^2$ |
| **2c Recompute** | $\bar{x} \leftarrow \sum_s p_s x_s$ |
| **2d Convergence** | Stop if $\max_s \|x_s - \bar{x}\| < \varepsilon$ |

The penalty term $\tfrac{\rho}{2}\|x_s - \bar{x}\|^2$ is the *augmented
Lagrangian* that enforces *non-anticipativity* — the requirement that the
first-stage decision cannot depend on which scenario actually occurs.

### Why PH?

| Property | Value |
|----------|-------|
| **Scalability** | Scenarios solved in parallel (embarrassingly parallelisable) |
| **Generality** | Works for LPs, MIPs, and non-linear programs |
| **Framework-free** | No PySP, no runph — the solver is pure Python + Pyomo |
| **Interpretable** | The multipliers $w_s$ are dual prices on non-anticipativity |

---

## Repository structure

```
ph-stochastic/
├── ph/
│   ├── solver.py       ← PH algorithm (this repo's core contribution)
│   ├── saa.py          ← Sample Average Approximation driver
│   ├── scenarios.py    ← Scenario tree generation (percentile bucketing)
│   ├── calibration.py  ← Forward-curve PCA + mean-reversion calibration
│   └── utils.py        ← Business-day calendar and stage-timeline helpers
├── examples/
│   └── farmer/
│       ├── model.py    ← Pyomo model factory (build_scenario_model, extensive form)
│       └── run.py      ← PH vs SAA comparison demo
└── tests/
    ├── test_solver.py
    ├── test_scenarios.py
    └── test_calibration.py
```

---

## Installation

```bash
git clone https://github.com/your-handle/ph-stochastic.git
cd ph-stochastic
pip install -e .
```

### Solver dependencies

The PH augmented sub-problems contain a quadratic penalty term, so a QP-capable
solver is needed.  [IPOPT](https://coin-or.github.io/Ipopt/) is recommended:

```bash
# Conda (recommended — installs IPOPT + GLPK in one step)
conda install -c conda-forge ipopt glpk

# Or via IDAES extensions
pip install idaes-pse && idaes get-extensions
```

The SAA extensive form is a pure LP and works with GLPK alone.

---

## Quick start — farmer's problem

```python
from examples.farmer.model import build_scenario_model, SCENARIOS, PROBABILITIES
from ph.solver import ProgressiveHedging

scenario_ids = list(SCENARIOS.keys())          # ["bad", "average", "good"]
probabilities = [PROBABILITIES[s] for s in scenario_ids]

def make_fn(s_id):
    def fn(w, x_bar, rho):
        return build_scenario_model(s_id, w, x_bar, rho,
                                    solver="ipopt" if w is not None else "glpk")
    return fn

ph = ProgressiveHedging(
    scenarios=[make_fn(s) for s in scenario_ids],
    probabilities=probabilities,
    rho=1.0,
)
result = ph.solve()

print(result.consensus_x)    # [170.  80. 250.] acres
print(result.objective_value) # ≈ -108390  (net profit)
print(result.converged)       # True
```

Run the full demo:

```bash
python examples/farmer/run.py
```

---

## Using your own model

The only interface `ProgressiveHedging` requires is a list of **scenario
callables** with the signature:

```python
def my_scenario(w, x_bar, rho):
    """
    w    : np.ndarray | None  — Lagrange multipliers (None on cold start)
    x_bar: np.ndarray | None  — current consensus   (None on cold start)
    rho  : float              — penalty parameter

    Returns
    -------
    x   : np.ndarray  — first-stage variable values
    obj : float       — un-augmented objective value
    """
    ...
    return x, obj
```

Build any Pyomo (or non-Pyomo) model inside, add
`w @ x + (rho/2) * ||x - x_bar||²` to the objective when `w is not None`,
solve, and return the result.

---

## References

- Rockafellar, R.T. & Wets, R. J.-B. (1991). Scenarios and Policy Aggregation
  in Optimization Under Uncertainty. *Mathematics of Operations Research*, 16(1), 119–147.

- Birge, J.R. & Louveaux, F. (1997). *Introduction to Stochastic Programming*.
  Springer, New York. (Farmer's problem benchmark, Chapter 1.)

- Watson, J.-P. & Woodruff, D.L. (2011). Progressive Hedging Innovations for a
  Class of Stochastic Mixed-Integer Resource Allocation Problems.
  *Computational Management Science*, 8(4), 355–370.
