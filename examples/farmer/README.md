# Farmer's Problem

The farmer's problem is the classic two-stage stochastic programming benchmark
(Birge & Louveaux, 1997, Chapter 1).

## Problem

A farmer has **500 acres** and must decide in spring — before knowing the
summer yield — how many acres to plant in:

| Crop  | Planting cost | Mean yield | Min requirement |
|-------|--------------|-----------|-----------------|
| Wheat | $150/acre    | 2.5 t/acre | 200 t (feed)  |
| Corn  | $230/acre    | 3.0 t/acre | 240 t (feed)  |
| Beets | $260/acre    | 20 t/acre  | —             |

**Uncertainty**: summer yield can be 0.8× (bad), 1.0× (average), or 1.2×
(good) of the mean — each with probability 1/3.

**Second stage**: after the yield is revealed, the farmer can buy wheat/corn
at a premium ($238/$210 per tonne) if production falls short of requirements,
and sell surplus at $170/$150 per tonne.  Beets sell at $36/t (up to a 6,000 t
quota) or $10/t for excess.

## Files

| File | Description |
|------|-------------|
| `model.py` | Pyomo model factory — `build_scenario_model()` and `build_farmer_extensive_form()` |
| `run.py`   | Runs PH and SAA, prints comparison table |

## Running

```bash
cd ph-stochastic
pip install -e .

# Install solvers (if not already available)
conda install -c conda-forge ipopt glpk

python examples/farmer/run.py
```

## Expected output

```
PH consensus:  wheat=170.0  corn=80.0  beets=250.0
E[cost] (PH):  -$108,390

SAA optimal:   wheat=170.0  corn=80.0  beets=250.0
E[cost] (SAA): -$108,390
```

Both methods should recover the same optimal allocation and the same expected
cost (the extensive-form SAA is exact for this 3-scenario problem; PH
approximates it iteratively via scenario decomposition).

## Known optimal solution

| Variable | Value |
|----------|-------|
| Wheat acreage | 170 acres |
| Corn acreage  | 80 acres  |
| Beets acreage | 250 acres |
| **E[net profit]** | **$108,390** |

Source: Birge & Louveaux (1997), Table 1.1.

## References

Birge, J.R. & Louveaux, F. (1997).  *Introduction to Stochastic Programming*.
Springer, New York.
