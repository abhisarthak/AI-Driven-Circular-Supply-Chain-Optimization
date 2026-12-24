# Simulation Robustness Evaluation

## Experimental design

- Historical source population: 110,189 order items.
- Regression seed: 42.
- Robustness seeds: 0 through 29.
- Fixed return probability and recovery condition assumptions.
- Fixed processing capacities and 10% maximum disposal.
- Three decision strategies evaluated per scenario.

## Verified results

| Metric | Result |
|---|---:|
| Simulation scenarios | 30 |
| Strategy evaluations | 90 |
| Optimal scenarios | 30 |
| Infeasible scenarios | 0 |
| Mean simulated returns | 5,663.47 |
| Mean optimized recovery value | BRL 395,339.68 |
| Mean gain over rule-based | 1.807146% |
| Mean gain over economic greedy | 0.496612% |
| Minimum gain over greedy | 0.417031% |
| Maximum gain over greedy | 0.582241% |
| Mean absolute gain over greedy | BRL 1,950.79 |
| Mean non-disposal rate | 90.008471% |
| Mean solver runtime | 1.031507 seconds |
| Automated tests passed | 102 |

## Reproducibility

Run from the repository root:

    python scripts/verify_simulation_seed.py
    python scripts/verify_simulation_robustness.py
    python -m pytest tests/ -q

Detailed results are stored in:

    results/audit/simulation_robustness/

## Limitations

Return probabilities and recovery conditions are modeled,
not observed commercial return outcomes.

The experiment measures sensitivity to random return
selection under fixed assumptions. It does not establish
robustness to changes in economic parameters or demand.

Financial improvements are modeled, not realized savings.
Empirical percentiles are not commercial confidence intervals.

Runtime measurements are specific to the test environment.

The pinned PuLP version produces deprecation warnings.
Future PuLP compatibility requires separate validation.
