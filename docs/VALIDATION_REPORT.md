# Independent Project Validation Report

## 1. Project Overview

AI-Driven Circular Supply Chain Optimization is a
research prototype integrating historical e-commerce
analytics, machine learning evaluation, stochastic
inventory optimization, simulated reverse logistics,
mathematical optimization and capacity planning.

## 2. Data Engineering

- Source: Brazilian Olist e-commerce dataset.
- Raw relational datasets: 9.
- Total raw records: 1,550,922.
- Valid delivered orders: 96,470.
- Processed order-item records: 110,189.
- Late orders: 7,826.
- Historical late delivery rate: 8.11%.
- Recorded payment value: R$15,421,082.85.

Independent reconciliation verified order identifiers,
relational integrity, selected aggregated features
and delivery labels.

## 3. Stochastic Inventory Optimization

Demand is modeled using a normal distribution with
mean 10,000 and standard deviation 2,500.

### Grid-search results

| Model | Optimal quantity | Expected profit |
|---|---:|---:|
| Linear supply chain | 9250 | 1420160.27 |
| Closed-loop supply chain | 7750 | 1047255.61 |

### Continuous analytical results

| Model | Optimal quantity | Expected profit |
|---|---:|---:|
| Linear supply chain | 9277.0014 | 1420187.51 |
| Closed-loop supply chain | 7666.1942 | 1047601.98 |

Analytical first-order conditions and negative
second derivatives were independently verified.

These findings depend on the assumed demand
distribution and economic coefficients.

## 4. Machine Learning Evaluation

Three classifiers were independently evaluated:
Logistic Regression, Random Forest and XGBoost.

### Historical random-split results

| Model | ROC AUC | Average Precision |
|---|---:|---:|
| Logistic Regression | 0.649499 | 0.142789 |
| Random Forest | 0.728005 | 0.220320 |
| XGBoost | 0.733850 | 0.224365 |

The historical XGBoost threshold of 0.10 flagged
4,498 of 19,294 test orders and captured 847 of
1,565 actual late deliveries.

- Monitoring workload: 23.31%.
- Late delivery recall: 54.12%.
- Risk concentration lift: 2.32x.

These results are exploratory because the threshold
was examined using the historical test set.

### Chronological evaluation

A chronological evaluation was performed using
approval timestamps and label availability checks.

- Training orders: 64,403.
- Validation orders: 12,611.
- Test orders: 14,468.
- Selected model: Random Forest.
- Test ROC AUC: 0.516534.
- Test average precision: 0.065729.
- Test recall: 19.8953%.
- Test monitoring workload: 23.9425%.
- Test risk concentration lift: 0.830961.

The chronological evaluation does not establish
sufficient predictive usefulness for operational
deployment.

## 5. Return Simulation

Returns are simulated rather than observed.

- Source item population: 110,189.
- Random seed: 42.
- Expected simulated returns: 5,655.21.
- Realized simulated returns: 5,567.
- Simulated return rate: 5.0522%.
- Standard deviation: 70.368.

Return probabilities and recovery conditions are
constructed using explicit heuristic assumptions.

## 6. Recovery Optimization

The model allocates simulated returned items to
five recovery pathways:

- Reselling.
- Repair.
- Refurbishment.
- Recycling.
- Disposal.

Model dimensions:

- Binary decision variables: 27,835.
- Explicit constraints: 33,407.
- Optimization solver: CBC through PuLP.

Constraints enforce unique assignment, pathway
eligibility, processing capacity and disposal limits.

### Verified scenario results

| Disposal cap | Recovery value (BRL) | Non-disposal rate |
|---|---:|---:|
| 20% | 392359.4873 | 83.456080% |
| 10% | 391321.0471 | 90.012574% |
| 5% | 389319.4050 | 95.006287% |
| 2% | 387540.5665 | 98.006107% |
| 0% | 385064.1780 | 100.000000% |

All five historical objectives were independently
reproduced with optimal solver status.

## 7. Optimality Verification

The balanced scenario was independently solved
using a continuous LP relaxation.

- MILP objective: R$391,321.0471.
- LP upper bound: R$391,321.0471.
- Integrality gap: zero within numerical tolerance.
- Fractional LP variables: zero.

The formulation has a capacitated bipartite
assignment structure with integral extreme points.

## 8. Fair Benchmark Comparison

The historical heuristic was infeasible:

- Prohibited assignments: 1,117.
- Repair capacity excess: 741 items.

It was excluded from the corrected comparison.

| Method | Modeled recovery value (BRL) |
|---|---:|
| Feasible rule-based heuristic | 384990.6112 |
| Feasible economic greedy | 389449.3592 |
| MILP | 391321.0471 |

Compared with the strongest tested feasible
heuristic, MILP provides:

- Additional modeled value: R$1,871.6879.
- Relative improvement: 0.480599%.
- Identical non-disposal rate: 90.012574%.

The earlier 4.97% improvement is not a valid
feasible benchmark claim.

## 9. Circular Recovery Trade-offs

The zero-disposal scenario diverts an additional
921 items compared with the profit-focused
scenario.

The modeled economic sacrifice is R$7,295.31,
equivalent to 1.859343%.

Non-disposal rate is a circularity proxy, not
a measured environmental impact.

## 10. Capacity Sensitivity

Eight one-at-a-time capacity expansion experiments
were conducted under the 10% disposal cap.

| Pathway | Expansion | Economic gain (BRL) |
|---|---:|---:|
| Resell | 10% | 2086.8181 |
| Resell | 20% | 3814.9272 |
| Repair | 10% | 567.7471 |
| Repair | 20% | 1052.8853 |
| Refurbishment | 10% | 0 |
| Refurbishment | 20% | 0 |
| Recycling | 10% | 0 |
| Recycling | 20% | 0 |

Baseline shadow prices:

- Reselling: R$15.3927.
- Repair: R$2.9997.
- Refurbishment: zero.
- Recycling: zero.
- Disposal allowance: R$5.2600.

Reselling provides the highest modeled expansion
benefit among the tested alternatives.

Expansion costs are not included in these gains.

## 11. Dashboard

The Streamlit application provides six sections:

1. Executive Overview.
2. Delivery Analytics.
3. ML Evaluation.
4. Recovery Optimization.
5. Policy Trade-offs.
6. Capacity Planning.

The application uses precomputed verified results.
It does not perform live model inference or solve
new optimization problems interactively.

## 12. Software Testing

Local validation environment:

- macOS.
- Python 3.12.14.
- pytest 9.2.0.
- PuLP 3.3.2.

Regression testing:

- Tests collected: 14.
- Tests passed: 14.
- Dashboard pages passed: 6 of 6.
- Recorded execution time: 2.00 seconds.
- Broken Python requirements: none.

Tests validate saved analytical results and
dashboard execution. They do not constitute
complete end-to-end retraining or production testing.

## 13. Limitations

- Returns are simulated, not observed.
- Recovery conditions and economics are assumed.
- Processing capacities are scenario assumptions.
- Historical threshold evaluation is exploratory.
- Chronological ML generalization is weak.
- The analysis is restricted to delivered orders.
- Non-disposal rate is not an environmental LCA.
- Economic values are modeled, not realized savings.
- Capacity expansion costs are not observed.
- Cross-platform deployment has not been verified.
- Prediction and recovery optimization are separate
  analytical components rather than a fully coupled
  operational decision pipeline.

## 14. Conclusion

The independently reproduced results support the
project as an Operations Research and supply chain
decision-support research prototype.

The strongest contributions are reproducible
optimization, feasible benchmarking, economic
trade-off analysis, capacity sensitivity and
transparent evaluation of predictive limitations.
