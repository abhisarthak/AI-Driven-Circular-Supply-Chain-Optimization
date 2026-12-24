# Temporal Delivery Risk Intelligence

## Objective

Improve the generalization and operational usefulness
of the original delivery-risk classification system.

## Experimental design

- Three chronological development windows
- Five feature configurations
- Three machine learning algorithms
- 45 feature-engineering experiments
- 24 calibration and benchmark evaluations
- 700 independently verified historical feature calculations
- Prediction time: order approval
- Training outcomes restricted to available delivery history

## Selected ML configuration

- Algorithm: Logistic Regression
- Configuration: E3 Geographic
- Features: 29
- Numerical features: 25
- Categorical features: 4
- Class weighting: None
- Monitoring budget: 25%
- Probability calibration: Not established

## Development performance

- Mean ROC AUC: 0.660473
- Mean average precision: 0.216190
- Mean AP lift: 1.779507
- Mean recall: 44.31%
- Mean risk concentration: 1.772453
- Mean Brier score: 0.111326

## Final retrospective evaluation

- Training orders: 64403
- Validation orders: 12611
- Evaluation orders: 14468
- Actual late orders: 955

Previous audited Random Forest:
- ROC AUC: 0.516534
- Average precision: 0.065729
- Brier score: 0.123501
- Log loss: 0.423088

Improved Logistic Regression:
- ROC AUC: 0.683520
- Average precision: 0.113322
- Brier score: 0.062775
- Log loss: 0.240310

## Operational comparison

At an identical 25% monitoring budget:

- Orders monitored: 3617
- Random expected detections: 238.75
- Logistic Regression detections: 405
- Shortest remaining delivery time detections: 635

The business rule outperformed the selected ML model
on the final retrospective period, despite weaker
performance across earlier development windows.

No universally superior monitoring strategy
has been established.

## Fixed threshold behavior

- Validation-derived threshold: 0.09503495052419922
- Evaluation alerts: 6309
- Evaluation workload: 43.60658%
- Late orders identified: 709
- Recall: 74.24084%

The fixed threshold does not guarantee a fixed
operational monitoring budget.

## Rejected configurations

Historical seller and route features were independently
verified but did not improve the leading Logistic
Regression configuration.

Sigmoid calibration improved matched-training balanced
Logistic Regression probability metrics but did not
outperform the constant-prevalence benchmark.

Unweighted full-training Logistic Regression was
selected using mean development AP lift.

## Limitations

- Previously examined retrospective evaluation period.
- No independent prospective validation.
- Delivered-order population introduces selection bias.
- Probability calibration remains unestablished.
- Historical geography uses approximate distances.
- Payment and feature availability require operational verification.
- Serialized model requires engineered input features.
- Batch ranking requires a defined operational batch.
- Identified late orders are not equivalent to prevented delays.
- No realized financial savings have been established.

## Development status

Model configuration frozen for this development cycle.
Original audit artifacts remain preserved.
