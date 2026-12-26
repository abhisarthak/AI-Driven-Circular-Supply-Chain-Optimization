# Circular Supply Chain Intelligence

**Machine learning, stochastic inventory modeling and constrained recovery optimization for e-commerce supply chains**

Operations Research · Machine Learning · Reverse Logistics · Mathematical Optimization · Decision Intelligence

**Release:** v1.0.0 | Interactive business decision-support prototype

A circular supply chain must balance product recovery value, processing costs, resource capacity and disposal requirements. Identifying orders at risk of late delivery is a separate but complementary challenge.

This project develops an integrated analytical research framework and a manager-operated recovery application using historical Brazilian Olist e-commerce data, stochastic modeling, predictive analytics and Mixed-Integer Linear Programming (MILP).

The working application enables a user to upload a recovery batch, configure the economics and operational constraints, solve a feasible recovery allocation, compare alternative strategies and export item-level decisions without writing code.

[Launch Live Application](https://circular-supply-chain-intelligence.streamlit.app/) · [Portfolio Case Study](https://abhishek-portfolio-sepia.vercel.app/projects/circular-supply-chain) · [Release v1.0.0](https://github.com/abhisarthak/AI-Driven-Circular-Supply-Chain-Optimization/releases/tag/v1.0.0) · [Validation Report](docs/VALIDATION_REPORT.md)

![Circular Supply Chain Intelligence — application overview](docs/images/dashboard-overview.png)

## Results at a Glance

| Indicator | Verified result |
|---|---:|
| Historical delivered orders | 96,470 |
| Historical order-item records | 110,189 |
| Historical simulated recovery candidates | 5,567 |
| Recovery pathways | 5 |
| Modeled net recovery value, balanced scenario | R$391,321.05 |
| Non-disposal rate, balanced scenario | 90.01% |
| Incremental modeled value over feasible economic greedy | R$1,871.69 (0.4806%) |
| Additional items assigned to non-disposal under zero disposal | 921 versus profit-focused scenario |
| Stochastic return scenarios solved optimally | 30/30 |
| Automated tests passed in release verification | 118/118 |
| Stable public release | v1.0.0 |

> **Interpretation:** Historical orders, simulated returned items and user-uploaded recovery batches are distinct populations. Financial outcomes are modeled scenario values, not realized commercial savings. Non-disposal is an allocation-based circularity proxy, not measured environmental impact.

## Contents

- [Business Problem and Solution](#1-business-problem-and-solution)
- [End-to-End Workflow and System Architecture](#2-end-to-end-workflow-and-system-architecture)
- [Dataset and Data Engineering](#3-dataset-and-data-engineering)
- [Exploratory Data Analysis](#4-exploratory-data-analysis)
- [Feature Engineering and Evaluation Design](#5-feature-engineering-and-evaluation-design)
- [Machine Learning and Delivery-Risk Modeling](#6-machine-learning-and-delivery-risk-modeling)
- [Threshold-Based Intervention and Decision Intelligence](#7-threshold-based-intervention-and-decision-intelligence)
- [Stochastic Inventory Optimization](#8-stochastic-inventory-optimization)
- [Returns Simulation and Recovery Conditions](#9-returns-simulation-and-recovery-conditions)
- [Reverse Logistics and Recovery Economics](#10-reverse-logistics-and-recovery-economics)
- [MILP Mathematical Formulation](#11-milp-mathematical-formulation)
- [Recovery Strategy and Disposal Policy Benchmarking](#12-recovery-strategy-and-disposal-policy-benchmarking)
- [Capacity Sensitivity and Stochastic Robustness](#13-capacity-sensitivity-and-stochastic-robustness)
- [Interactive Business Decision-Support Application](#14-interactive-business-decision-support-application)
- [Scientific Verification and Engineering Quality](#15-scientific-verification-and-engineering-quality)
- [Repository Structure and Technology Stack](#16-repository-structure-and-technology-stack)
- [Installation and Reproduction](#17-installation-and-reproduction)
- [Limitations and Deployment Considerations](#18-limitations-and-deployment-considerations)
- [Documentation and Release Evidence](#19-documentation-and-release-evidence)

## 1. Business Problem and Solution

E-commerce supply chains face challenges in forward logistics, inventory planning and reverse logistics.

### Forward logistics

Late deliveries can undermine customer service and operational reliability. Monitoring every order with the same intensity is inefficient when intervention resources are limited. Predictive analytics can investigate whether available order information supports prioritization.

### Inventory planning

Demand is uncertain. Ordering too little may result in shortages and missed sales, while ordering too much can lead to surplus inventory and associated costs. Circular recovery changes the economic assumptions that influence inventory decisions.

### Reverse logistics

Returned products can have different recovery conditions and economics. A business must decide whether each item should be resold, repaired, refurbished, recycled or disposed of while respecting operational capacity.

The most profitable individual option need not produce the best feasible allocation for the entire batch.

### Decision-support framework

| Analytical component | Business question | Method |
|---|---|---|
| Data engineering | What trustworthy information is available? | Relational data integration and reconciliation |
| Predictive analytics | Which orders are associated with higher delay risk? | Classification and chronological evaluation |
| Inventory modeling | What order quantity maximizes modeled expected profit? | Stochastic inventory / newsvendor analysis |
| Returns simulation | How do recovery decisions behave across different modeled batches? | Reproducible random sampling |
| Prescriptive analytics | Which recovery pathway should each item follow? | Binary MILP optimization |
| Business analytics | How do policy, capacity and economics change the recommendation? | Feasible comparisons and scenario analysis |

The central contribution is a transparent transition from historical data and modeled assumptions to implementable recovery-allocation decisions.

## 2. End-to-End Workflow and System Architecture

The architecture has three complementary research branches and a working recovery decision engine.

```mermaid
flowchart TD
    A["Nine Olist relational datasets"] --> B["Data cleaning, joins and reconciliation"]
    B --> C["96,470 delivered orders"]
    B --> D["110,189 order-item records"]

    C --> E["Order-level EDA and feature engineering"]
    E --> F["Historical and chronological ML evaluation"]
    F --> G["Delivery-risk research and intervention analysis"]

    X["Assumed demand and inventory economics"] --> H["Stochastic inventory research"]
    H --> I["Linear and closed-loop inventory policies"]

    D --> J["Assumption-driven return simulation"]
    J --> K["5,567 simulated recovery candidates"]
    L["Uploaded recovery CSV or sample batch"] --> M["Input and condition validation"]
    K --> M
    M --> N["Eligibility and recovery economics"]
    O["Business inputs: capacities, costs, disposal policy"] --> N
    N --> P["MILP recovery allocation"]
    N --> Q["Feasible rule-based and economic greedy"]
    P --> R["Financial and circularity KPIs"]
    Q --> R
    P --> S["Scenario and capacity sensitivity"]
    R --> T["Streamlit business workspace"]
    S --> T
    G --> U["Research analytics views"]
    I --> U
    U --> T
    T --> V["Item-level plans and downloadable reports"]
```

The predictive and inventory modules are separate research components. They are not assumed to be direct inputs to the live recovery optimizer. The business recovery workflow can run independently on validated uploaded or simulated item batches.

| Stage | Main analytical output |
|---|---|
| Data integration | Reconciled order-level and order-item datasets |
| EDA and feature engineering | Delivery patterns, class distribution and numerical predictors |
| Model development | Classification benchmarks and risk scores |
| Temporal evaluation | Chronological generalization and business-rule comparison |
| Inventory analysis | Model-specific optimal inventory quantities |
| Returns simulation | Reproducible candidate batches with modeled conditions |
| Economic modeling | Eligible pathway-level net recovery coefficients |
| Optimization | Feasible discrete allocation |
| Verification | Independent objective, constraint and reproducibility checks |
| Business decision delivery | Scenario comparison, financial results and item-level exports |

## 3. Dataset and Data Engineering

The project uses the **Brazilian E-Commerce Public Dataset by Olist**, a relational dataset containing order, product, customer, seller, payment, review and delivery-related information.

[Dataset source — Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)

### Relational data preparation

Nine source datasets were consolidated into analytical datasets at two different levels of granularity.

| Data characteristic | Verified value |
|---|---:|
| Relational datasets | 9 |
| Total raw records | 1,550,922 |
| Valid delivered orders | 96,470 |
| Processed order-item records | 110,189 |
| Recorded historical payment value | R$15,421,082.85 |

Order-level observations are used for delivery modeling. Item-level observations are used as the population from which simulated returns are generated. This distinction prevents multiple order items from being incorrectly treated as independent delivery outcomes.

```mermaid
flowchart TD
    A["Orders and fulfillment timestamps"] --> E["Relational integration"]
    B["Customer and seller information"] --> E
    C["Products, order items and geographic information"] --> E
    D["Payments and reviews"] --> E
    E --> F["Identity and data-quality reconciliation"]
    F --> G["Order-level analytical dataset"]
    F --> H["Order-item analytical dataset"]
    G --> I["Delivery labels and prediction research"]
    H --> J["Simulated return selection and recovery analysis"]
```

### Data validation

Independent reconciliation verified order identifiers, relational integrity, selected aggregated variables and delivery-outcome labels. The data engineering workflow separates the analytical grains and checks that the resulting data corresponds to the intended populations.

A crucial additional consideration is **information availability**. Attributes that exist in the historical dataset after an order has been delivered are not automatically valid predictors of future delivery risk at order approval.

## 4. Exploratory Data Analysis

EDA establishes how the historical order population behaves before developing predictive models or constructing recovery assumptions.

### Delivery class distribution

The binary classification target is defined by whether the actual delivery date exceeds the estimated delivery date.

| Delivery outcome | Orders | Share |
|---|---:|---:|
| Not late | 88,644 | 91.89% |
| Late | 7,826 | 8.11% |
| **Total** | **96,470** | **100%** |

```mermaid
pie showData
    title Historical delivered orders
    "Not late" : 88644
    "Late" : 7826
```

The positive class is relatively infrequent. An always-not-late classifier would achieve approximately 91.89% accuracy on the overall historical population without identifying any late orders.

Accuracy therefore cannot be the principal criterion for judging the usefulness of a delivery-risk model.

### Exploratory questions

The historical analytical workflow examined order and delivery patterns, class representation, differences in feature scales and the relationship between order characteristics and delivery outcomes.

Relevant analytical dimensions include:

- Order and fulfillment timing.
- Shipping and freight characteristics.
- Seller, customer and geographic information.
- Product and transaction information.
- Variation in delivery-risk patterns.

These are data-analysis dimensions; not every historical attribute is necessarily an admissible prediction feature. Actual feature inclusion is governed by the prediction timestamp and the information-availability checks.

The resulting exploratory analysis provides context for both minority-class prediction and the later return/recovery modeling exercises.

## 5. Feature Engineering and Evaluation Design

### Target construction

For delivered order $i$ with actual delivery time $a_i$ and estimated delivery time $e_i$:

$$
y_i=\mathbb{1}(a_i>e_i).
$$

The positive class is late delivery (1); the negative class is not late (0).

The target is constructed from historical outcomes. Actual delivery time and the final late-delivery label must not be used as inputs to a model intended to predict the outcome beforehand.

### Leakage-aware modeling

The maintained delivery-risk research evaluates feature engineering with chronological splitting and label-availability controls.

Key design principles are:

- Respect the prediction timestamp.
- Separate outcome construction from predictor construction.
- Fit any learned preprocessing on training data only.
- Restrict historical aggregate features to information available at the relevant prediction time.
- Compare models on common evaluation populations.
- Keep validation-based development distinct from retrospective test analysis.

```mermaid
flowchart TD
    A["Historical delivered-order records"] --> B["Define prediction time and outcome"]
    B --> C["Feature availability and label-availability checks"]
    C --> D["Chronological development partitions"]
    D --> E["Training and feature/model development"]
    D --> F["Validation period"]
    E --> G["Candidate models and business-rule baseline"]
    F --> G
    G --> H["Retrospective chronological evaluation"]
    H --> I["Ranking, precision-recall and workload metrics"]
    I --> J["Assess readiness and limitations"]
```

The final reported logistic regression uses 29 engineered features. The model-development report documents the exact feature definitions and experiment populations.

Historical random-split experiments and later chronological evaluations represent different testing conditions. Their metrics must not be combined into a single claim of deployment performance.

## 6. Machine Learning and Delivery-Risk Modeling

### Problem formulation

Given admissible features $\mathbf{x}_i$, the research investigates a model score or probability estimate associated with late delivery:

$$
p_i=P(y_i=1\mid\mathbf{x}_i).
$$

A higher modeled score can support a ranking of orders for scrutiny, but does not establish that a delay is preventable.

### Model families evaluated

| Model | Motivation | Main trade-off |
|---|---|---|
| Logistic Regression | Transparent probability-based linear baseline | May miss nonlinear interactions |
| Random Forest | Captures nonlinear interactions through an ensemble of trees | Can overfit patterns that change across time |
| XGBoost | Sequential tree boosting for complex tabular relationships | Requires careful tuning and temporal validation |
| Business-rule baseline | Operationally transparent ranking by shortest remaining delivery time | May be sensitive to changing delivery commitments |

Logistic Regression models the positive-class probability through a sigmoid function:

$$
\hat p_i=\frac{1}{1+\exp[-(\beta_0+\mathbf{x}_i^\top\boldsymbol\beta)]}.
$$

The final reported delivery-risk model is an **unweighted logistic regression with 29 engineered features**, not the historical random-split XGBoost model.

### Historical random-split exploration

The original benchmark investigated three classifiers on a historical random split.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC (recorded) |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.6371 | 0.1239 | 0.5719 | 0.2036 | 0.6496 | 0.1428 |
| Random Forest | 0.7844 | 0.1913 | 0.5137 | 0.2788 | 0.7280 | 0.2203 |
| XGBoost | 0.9185 | 0.4429 | 0.0198 | 0.0379 | 0.7338 | 0.2244 |

XGBoost obtained the highest observed discrimination in that random-split experiment but its default threshold produced very low recall.

These are **historical exploratory results**, not the current operational benchmark. Random splitting can conceal temporal distribution changes.

### Chronological model improvement

The initial chronological Random Forest evaluation achieved a retrospective ROC-AUC of approximately 0.5165. Subsequent feature and model development improved the observed retrospective ROC-AUC to 0.6835 using the final logistic regression.

The published chronological evaluation records the following populations. Label-availability checks and development experiments may produce narrower intermediate samples.

| Chronological evaluation population | Orders |
|---|---:|
| Training | 64,403 |
| Validation | 12,611 |
| Retrospective test | 14,468 |

The maintained analysis compares the improved model with a simple operational rule under a matched monitoring workload.

| Retrospective metric | Final logistic regression | Shortest-remaining-delivery-time rule |
|---|---:|---:|
| ROC-AUC | 0.6835 | 0.7865 |
| Average precision | 0.1133 | 0.2970 |
| Monitoring workload | 25% | 25% |
| Actual late orders identified | 405 | 635 |
| Late-order recall | 42.41% | 66.49% |
| Risk concentration lift | 1.70× | 2.66× |

The rule performed better in this retrospective period. Its relative performance was weaker in earlier development windows. The result highlights why operational baselines and time-aware evaluation are indispensable.

The retrospective period had previously been examined during development. Neither approach has prospective operational validation. The current classifier is a research component; it is not presented as a production-ready delivery-risk engine.

### Model evaluation metrics

$$
\mathrm{Precision}=\frac{TP}{TP+FP},\qquad
\mathrm{Recall}=\frac{TP}{TP+FN}.
$$

$$
F_1=\frac{2\,\mathrm{Precision}\,\mathrm{Recall}}
{\mathrm{Precision}+\mathrm{Recall}}.
$$

ROC-AUC evaluates ranking discrimination across thresholds. Average precision summarizes precision-recall performance and is especially relevant for imbalanced problems. Monitoring workload and recall capture the practical trade-off between the number of orders reviewed and the number of late orders identified.

See [ML Development Report](docs/ML_DEVELOPMENT_REPORT.md) and [Independent Validation Report](docs/VALIDATION_REPORT.md).

## 7. Threshold-Based Intervention and Decision Intelligence

A probability score becomes a monitoring decision only after specifying an operating policy.

For threshold $\tau$:

$$
\hat y_i=\mathbb{1}(p_i\ge\tau).
$$

Lower thresholds may increase late-order recall but also increase alert volume and false positives. Higher thresholds can reduce the monitoring workload at the expense of missed late orders.

### Historical XGBoost threshold experiment

The original random-split experiment evaluated the impact of changing the probability threshold.

| Threshold | Precision | Recall | F1 | Flagged test orders |
|---|---:|---:|---:|---:|
| 0.05 | 12.43% | 79.49% | 21.50% | 10,005 |
| 0.10 | 18.83% | 54.12% | 27.94% | 4,498 |
| 0.15 | 24.00% | 40.38% | 30.11% | 2,633 |
| 0.20 | 28.49% | 30.16% | 29.30% | 1,657 |
| 0.25 | 31.27% | 21.92% | 25.77% | 1,097 |
| 0.30 | 35.30% | 15.65% | 21.69% | 694 |
| 0.35 | 37.99% | 11.12% | 17.20% | 458 |
| 0.40 | 40.60% | 6.90% | 11.80% | 266 |
| 0.45 | 42.75% | 3.77% | 6.93% | 138 |
| 0.50 | 44.29% | 1.98% | 3.79% | 70 |

At the examined threshold of 0.10, the model flagged 4,498 of 19,294 historical test orders and identified 847 of 1,565 observed late orders.

| Historical monitoring indicator | Result |
|---|---:|
| Share of historical test population flagged | 23.31% |
| Late-order recall | 54.12% |
| Precision among flagged orders | 18.83% |
| Relative capture compared with random targeting | Approximately 2.32× |

For a fixed monitoring share $m$ and observed recall $r$, the concentration lift against uniformly random targeting is

$$
\mathrm{Lift}=\frac{r}{m}.
$$

The threshold was explored on historical test data. It is not an independently validated production threshold or a guarantee that delays can be prevented.

### Historical risk segmentation

The original analysis grouped delivery scores into four risk segments.

| Risk category | Historical observed late rate | Historical mean predicted risk |
|---|---:|---:|
| Low | 4.85% | 4.44% |
| Medium | 13.20% | 13.93% |
| High | 26.17% | 27.60% |
| Critical | 40.60% | 47.50% |

These recording-period groups illustrate how risk rankings can be communicated, not the performance of the final chronological logistic regression.

For operational use, a threshold or top-ranked monitoring share should be chosen on a separate validation population using intervention capacity, costs and measured effectiveness. The final retrospective comparison in Section 6 is the more relevant test of the revised modeling approach.

## 8. Stochastic Inventory Optimization

The inventory research investigates how uncertain demand and alternative economic assumptions affect inventory decisions in linear and closed-loop supply chain models.

### Modeling motivation

A single-period inventory decision must balance the cost of excess inventory against unmet demand. A closed-loop system can change the economic trade-off through recovery-related costs and values.

The modeled demand distribution is

$$
D\sim\mathcal N(10000,2500^2).
$$

The decision variable is the inventory quantity $Q$.

### Mathematical interpretation

For a general single-period newsvendor problem, let $C_u$ be the effective underage cost and $C_o$ the effective overage cost. Minimizing expected mismatch cost can be written as

$$
\min_Q\ C_u\,\mathbb E[(D-Q)^+]
+C_o\,\mathbb E[(Q-D)^+],
$$

where $z^+=\max(z,0)$.

For positive effective costs and continuous demand, its critical-fractile condition is

$$
F_D(Q^*)=\frac{C_u}{C_u+C_o}.
$$

Under a normal distribution:

$$
Q^*=\mu+\sigma\Phi^{-1}\left(\frac{C_u}{C_u+C_o}\right).
$$

This illustrates the classical inventory decision principle. Model-specific profit functions and the precise recovery assumptions are documented in the analytical implementation; the displayed textbook form is an interpretation, not a substitute for the complete closed-loop model.

### Verified numerical optimization

The project compares grid search with continuous analytical optimization.

| Inventory model | Grid-search quantity | Analytical optimum quantity | Modeled analytical expected profit |
|---|---:|---:|---:|
| Linear supply chain | 9,250 | 9,277.0014 | 1,420,187.51 |
| Closed-loop supply chain | 7,750 | 7,666.1942 | 1,047,601.98 |

The analytical first-order condition was independently verified, together with negative second derivatives for the modeled expected-profit functions.

$$
\frac{d\mathbb E[\Pi(Q)]}{dQ}\bigg|_{Q=Q^*}\approx0,
\qquad
\frac{d^2\mathbb E[\Pi(Q)]}{dQ^2}\bigg|_{Q=Q^*}<0.
$$

The results depend on the assumed demand distribution and economic coefficients. Different model assumptions mean their absolute expected-profit values should not automatically be interpreted as a causal comparison of the commercial profitability of linear versus circular systems.

This is a separate stochastic inventory research module, not a coupled planning stage in the live recovery solver.

## 9. Returns Simulation and Recovery Conditions

Historical commercial returns and their observed recovery conditions are not available in the Olist data used here.

To investigate recovery allocation, the research generates a reproducible simulated return population from the historical order-item data.

```mermaid
flowchart TD
    A["110,189 historical order items"] --> B["Assumption-driven return selection"]
    R["Fixed random seed 42"] --> B
    B --> C["5,567 modeled returned items"]
    C --> D["Simulated recovery conditions"]
    D --> E["Pathway eligibility"]
    E --> F["Economic coefficient construction"]
    F --> G["MILP and heuristic evaluation"]
    S["Seeds 0–29 for robustness"] --> B
```

| Simulation characteristic | Historical benchmark |
|---|---:|
| Source population | 110,189 order-item records |
| Simulated return candidates | 5,567 |
| Reference simulation seed | 42 |
| Robustness seeds | 0–29 |

The modeled recovery condition controls which recovery pathways are eligible. Simulated return incidence and item condition are assumptions, not observed return outcomes or proof of an actual customer return rate.

Using a fixed seed enables reproduction. Changing the seed evaluates sensitivity to the sampled return population under the same modeling assumptions.

The public application also supports an eight-item example and validated external CSV batches; these are not the same as the historical 5,567-item simulation.

## 10. Reverse Logistics and Recovery Economics

### Recovery alternatives

| Pathway | Operational interpretation | Key modeling consideration |
|---|---|---|
| Resale | Return an eligible product to the sales channel | Condition eligibility, recovery value and capacity |
| Repair | Correct defects to regain usable value | Repair economics and processing capacity |
| Refurbishment | Restore a product to a marketable condition | Processing cost and refurbishment capacity |
| Recycling | Recover material value | Recycling economics and eligibility |
| Disposal | Remove the item from the recovery system | Disposal cost and maximum allowable disposal |

Not every item is eligible for every pathway. The recovery-condition inputs determine the eligible assignments used by the decision engine.

### Item-level net recovery coefficients

For candidate item $i$ and eligible pathway $j$, define:

- $r_{ij}$: modeled gross recovery revenue.
- $c_{ij}$: modeled processing or disposal cost.
- $f_{ij}$: modeled reverse freight cost.
- $v_{ij}$: modeled net recovery value.

$$
v_{ij}=r_{ij}-c_{ij}-f_{ij}.
$$

The maintained business interface supports configurable pathway economics. The historical research uses assumed product-price-based recovery values and freight-related costs.

Examples of historical assumptions include reverse freight modeled as 80% of freight value, resale recovery value of 70% of price for eligible products, and recycling recovery value of 15% of price. The full scenario configuration and maintained implementation govern the actual coefficients, including repair, refurbishment and disposal. These inputs are not observed commercial returns or cost records.

### Balanced scenario economic reconciliation

| Financial component | Modeled amount |
|---|---:|
| Gross recovery revenue | R$540,117.89 |
| Processing costs | R$60,854.23 |
| Reverse freight costs | R$87,942.61 |
| **Net recovery value** | **R$391,321.05** |

The aggregate net value reconciles the modeled recovery revenue against the modeled processing and reverse freight costs.

It is not an additional saving of R$391,321.05 versus an existing business process. Incremental value requires a separate, feasible comparator.

## 11. MILP Mathematical Formulation

The recovery allocation problem optimizes discrete decisions under eligibility, processing capacity and disposal restrictions.

### Sets and parameters

| Notation | Meaning |
|---|---|
| $I$ | Set of return/recovery candidates |
| $J$ | Five recovery pathways |
| $A_i\subseteq J$ | Pathways eligible for item $i$ |
| $C_j$ | Maximum capacity of pathway $j$ |
| $N$ | Number of items in the candidate set |
| $\alpha$ | Maximum allowed disposal fraction |
| $v_{ij}$ | Modeled net value of assigning item $i$ to pathway $j$ |

### Decision variables

$$
x_{ij}=\begin{cases}
1, & \text{if item }i\text{ is assigned to pathway }j,\\
0, & \text{otherwise}.
\end{cases}
$$

The maintained implementation constructs variables only for eligible item-pathway pairs.

### Objective function

$$
\max_{x}\ Z=\sum_{i\in I}\sum_{j\in A_i}v_{ij}x_{ij}.
$$

Using the economic components explicitly:

$$
\max_x\ \sum_{i\in I}\sum_{j\in A_i}
(r_{ij}-c_{ij}-f_{ij})x_{ij}.
$$

### Constraints

**Unique assignment:** every item must be assigned to exactly one eligible pathway.

$$
\sum_{j\in A_i}x_{ij}=1,\qquad \forall i\in I.
$$

**Eligibility:** ineligible pairs are excluded from the model (equivalently, fixed to zero in a dense formulation).

$$
x_{ij}=0,\qquad j\notin A_i.
$$

**Processing capacity:** pathway assignments cannot exceed the configured capacity.

$$
\sum_{i:\,j\in A_i}x_{ij}\le C_j,\qquad \forall j\in J
$$

for the applicable capacity-constrained pathways.

**Disposal policy:** limit the number of items assigned to disposal.

$$
\sum_{i:\,d\in A_i}x_{id}\le\lfloor\alpha N\rfloor,
$$

where $d$ denotes disposal.

**Variable domain:**

$$
x_{ij}\in\{0,1\},\qquad i\in I,\ j\in A_i.
$$

### Solver and formulation design

The maintained decision engine uses PuLP and the CBC solver.

| Formulation | Binary variables | Explicit constraints |
|---|---:|---:|
| Original dense historical formulation | 27,835 | 33,407 |
| Maintained eligible-variable historical formulation | 20,016 | 5,572 |

The original formulation used up to 5,567 × 5 item-pathway variables. The maintained formulation excludes ineligible assignments rather than creating variables for them and constraining those variables separately.

Removing variables fixed to zero preserves the intended set of eligible allocations while reducing the number of variables and explicit constraints.

The historical LP relaxation and integer optimum agreed within the audit's numerical tolerance. This is an observed result for the tested instance, not a claim that every future recovery model will have zero integrality gap.

### Optimization workflow

```mermaid
flowchart TD
    A["Validated recovery batch"] --> B["Construct eligible item-pathway pairs"]
    C["Economic parameters"] --> D["Calculate net value coefficients"]
    B --> D
    D --> E["Binary assignment variables"]
    F["Pathway capacities and disposal policy"] --> G["Linear constraints"]
    E --> H["PuLP / CBC optimization model"]
    G --> H
    H --> I{"Solver result"}
    I -->|"Optimal"| J["Check assignment, eligibility, capacity and objective"]
    I -->|"Not feasible or not optimal"| K["Report solver status and review assumptions"]
    J --> L["Recovery allocation and financial KPIs"]
    L --> M["Compare feasible alternatives and export"]
```

## 12. Recovery Strategy and Disposal Policy Benchmarking

### Default balanced allocation

The historical balanced model imposes a maximum disposal fraction of 10%.

With $N=5567$, its maximum disposal count is

$$
\lfloor0.10\times5567\rfloor=556.
$$

| Recovery pathway | Selected items |
|---|---:|
| Resale | 1,500 |
| Repair | 2,000 |
| Refurbishment | 1,378 |
| Recycling | 133 |
| Disposal | 556 |
| **Total** | **5,567** |

```mermaid
pie showData
    title Balanced historical recovery allocation
    "Resale" : 1500
    "Repair" : 2000
    "Refurbishment" : 1378
    "Recycling" : 133
    "Disposal" : 556
```

Non-disposal is calculated as

$$
\mathrm{NonDisposalRate}=1-\frac{N_{\mathrm{disposal}}}{N}.
$$

The balanced solution assigns 5,011 of 5,567 items to non-disposal pathways, equivalent to 90.01%.

### Feasible strategy comparison

The maintained comparison evaluates three feasible approaches under the same maximum disposal policy and operational constraints.

| Strategy | Modeled net recovery value | Non-disposal rate |
|---|---:|---:|
| Feasible rule-based | R$384,990.61 | 100.00% |
| Feasible economic greedy | R$389,449.36 | 90.01% |
| MILP optimization | R$391,321.05 | 90.01% |

The rule-based approach follows an operationally interpretable assignment policy; the economic greedy approach prioritizes modeled value subject to feasibility. The MILP evaluates the assignment portfolio jointly.

Incremental modeled value over the feasible economic greedy strategy is

$$
391321.05-389449.36=1871.69.
$$

$$
\frac{1871.69}{389449.36}\times100\approx0.4806\%.
$$

This comparison is like-for-like in the modeled operating constraints. The greedy and MILP strategies also have the same realized non-disposal rate in this instance.

The rule-based approach has a different realized allocation despite sharing the same maximum disposal constraint. The original infeasible heuristic is excluded from the corrected economic comparison.

### Disposal-policy scenarios

The independent historical audit reproduced five optimal recovery-policy scenarios.

| Scenario | Maximum disposal policy | Modeled net value (R$) | Disposed items | Non-disposal |
|---|---:|---:|---:|---:|
| Profit Focused | 20% | 392,359.49 | 921 | 83.46% |
| Balanced | 10% | 391,321.05 | 556 | 90.01% |
| Green | 5% | 389,319.41 | 278 | 95.01% |
| Highly Circular | 2% | 387,540.57 | 111 | 98.01% |
| Zero Disposal | 0% | 385,064.18 | 0 | 100.00% |

A disposal cap is an upper bound, not a target number of disposed items; the profit-focused solution disposes of fewer than the maximum permitted count.

The change from the profit-focused scenario to the balanced scenario reduces disposal by 365 items at a modeled objective sacrifice of R$1,038.44 (approximately 0.26% of the profit-focused value).

The zero-disposal scenario assigns 921 additional items to non-disposal compared with the profit-focused scenario, at a modeled objective sacrifice of

$$
\frac{392359.49-385064.18}{392359.49}\times100
\approx1.8593\%.
$$

These are **different policy scenarios**. The policy sacrifice is not the same metric as the improvement over the feasible economic greedy baseline.

A 100% non-disposal allocation does not certify real recycling, emissions reduction, environmental compliance or zero waste.

## 13. Capacity Sensitivity and Stochastic Robustness

### One-at-a-time capacity expansion

The decision framework investigates how expanding a single recovery pathway's capacity changes the optimized modeled objective under the historical 10% disposal cap.

| Pathway | Gain from 10% expansion | Gain from 20% expansion | LP shadow price |
|---|---:|---:|---:|
| Resale | R$2,086.82 | R$3,814.93 | R$15.3927 |
| Repair | R$567.75 | R$1,052.89 | R$2.9997 |
| Refurbishment | R$0 | R$0 | R$0 |
| Recycling | R$0 | R$0 | R$0 |

Eight capacity expansion experiments were independently reproduced.

Resale capacity provides the largest modeled incremental value among the tested one-at-a-time expansions. A zero gain in a tested scenario means expansion did not improve that scenario's objective; it does not mean the pathway has no business value.

An LP shadow price is a local marginal value of relaxing a constraint in the relevant LP formulation. A discrete MILP capacity expansion is a finite reoptimization experiment. Their values need not imply the same gain for a large expansion.

Expansion costs are excluded. These figures are modeled incremental recovery values, not net returns from purchasing facilities or equipment.

### Stochastic return robustness

The maintained audit investigates recovery decisions across changed simulated return samples.

| Verification indicator | Result |
|---|---:|
| Return scenarios | 30 |
| Strategy evaluations | 90 |
| Optimal scenarios | 30/30 |
| Infeasible scenarios | 0 |
| Mean MILP modeled net recovery value | R$395,339.68 |
| Mean improvement over feasible rule-based | 1.8071% |
| Mean improvement over feasible economic greedy | 0.4966% |
| Improvement range over feasible economic greedy | 0.4170%–0.5822% |
| Mean absolute improvement over feasible greedy | R$1,950.79 |
| Mean local solver runtime | 1.03 seconds |

The experiments vary return samples using seeds 0–29 with a fixed 10% disposal cap, economic assumptions and capacity configuration.

All tested scenarios solved optimally. The results demonstrate robustness to this specific simulated sampling experiment, not robustness to all commercial return mechanisms, extreme operational conditions or economic uncertainty.

See [Simulation Robustness Report](docs/SIMULATION_ROBUSTNESS.md).

## 14. Interactive Business Decision-Support Application

The public Streamlit prototype transforms the mathematical model into a manager-operated recovery workspace.

[Launch the application](https://circular-supply-chain-intelligence.streamlit.app/)

![Business recovery optimization and financial results](docs/images/business-results.png)

### Manager-operated recovery workflow

```mermaid
flowchart LR
    A["Choose sample, historical batch or CSV"] --> B["Validate recovery data"]
    B --> C["Configure economics and constraints"]
    C --> D["Run optimization"]
    D --> E["Compare feasible strategies"]
    E --> F["Review KPIs and export decisions"]
```

### Input options

- Eight-item quick demonstration.
- Historical simulated recovery batch.
- External CSV upload for a new business scenario.

The required CSV columns are:

| Column | Purpose |
|---|---|
| `order_id` | Order identifier |
| `order_item_id` | Item identifier within the order |
| `price` | Product price used by the modeled economics |
| `freight_value` | Freight input used in the cost model |
| `recovery_condition` | Condition used to determine eligible pathways |

The application validates identifiers, numerical inputs and recovery conditions before constructing the model. Use the supplied demonstration or upload template for accepted condition values and formatting.

### Configurable business parameters

A user can modify pathway economics, processing capacity and the permitted disposal fraction, then generate a new optimization result on demand.

### Business outputs

The workspace supports:

- Item-level recovery recommendations.
- Modeled gross recovery revenue, processing costs and reverse freight.
- Net modeled recovery value.
- Pathway capacity utilization.
- Disposal and non-disposal allocation.
- Feasible rule-based, economic greedy and exact optimization comparisons.
- Downloadable operational and financial reports.

The historical research views provide additional context for delivery-risk analysis and policy trade-offs. The live optimizer is not dependent on executing the historical classifier or the stochastic inventory model.

Here **live** means on-demand computation for the selected batch; it does not imply continuous integration with an ERP, warehouse management system or real-world intervention system.

## 15. Scientific Verification and Engineering Quality

The project includes independent reproduction, analytical validation and automated application testing.

| Verification area | Release evidence |
|---|---|
| Data engineering | Historical order and order-item reconciliation |
| Inventory modeling | Analytical stationary-point and curvature checks |
| Machine learning | Historical benchmarks, chronological evaluation and business-rule comparison |
| Returns simulation | Reproducible historical seed and 30 stochastic scenarios |
| Recovery economics | Objective and component reconciliation |
| Recovery constraints | Unique assignment, eligibility, capacity and disposal-policy checks |
| Historical policy scenarios | 5/5 independently reproduced |
| Capacity expansion experiments | 8 |
| Stochastic strategy evaluations | 90 |
| Historical LP integrality gap | Zero within numerical tolerance |
| Maintained historical MILP model | 20,016 variables / 5,572 constraints |
| Historical local solver runtime | 1.04 seconds |
| Historical local solver pipeline runtime | 1.13 seconds |
| Dashboard execution checks in historical audit | 6/6 passed |
| Release automated test suite | 118/118 passed |
| Verified release commit | `f474bc0` |

Earlier independent verification reported 14 automated regression tests. The expanded v1.0.0 release verification reports 118 passing tests; the latter is the current headline test count.

Runtime measurements reflect the local test environment and tested batches. They are not production scalability promises.

### Independent validation principles

- Reconcile source identities and analytical population counts.
- Reproduce the objective value from selected assignments and economic coefficients.
- Check each selected assignment for eligibility.
- Confirm that every candidate has exactly one recovery assignment.
- Confirm pathway and disposal constraints.
- Compare economic results against feasible baselines.
- Evaluate sensitivity to capacity and simulated return populations.
- Separate exploratory historical prediction results from temporal validation.
- Verify the dashboard and regression behavior.

The release demonstrates an end-to-end decision-support prototype with testable analytical components and a deployed public demonstration.

## 16. Repository Structure and Technology Stack

```text
AI-Driven-Circular-Supply-Chain-Optimization/
├── data/
│   ├── raw/                         # source data
│   ├── processed/                   # processed analytical data
│   └── dashboard/
│       ├── app.py                    # Streamlit entry point
│       └── requirements.txt
├── notebooks/                       # analytical development
├── scripts/                         # audit and reproduction scripts
├── src/                             # reusable analytical/business logic
├── results/                         # analytical and verification outputs
├── tests/                           # regression and application tests
├── docs/
│   ├── VALIDATION_REPORT.md
│   ├── REPRODUCTION_GUIDE.md
│   ├── ML_DEVELOPMENT_REPORT.md
│   ├── SIMULATION_ROBUSTNESS.md
│   ├── environment-local.yml
│   └── images/
│       ├── dashboard-overview.png
│       └── business-results.png
├── .streamlit/                      # application configuration
├── requirements.txt
├── requirements-lock.txt
├── LICENSE
└── README.md
```

The repository retains the research notebooks and separate reusable implementation, alongside the business application and verification evidence.

### Technology stack

| Layer | Technologies |
|---|---|
| Programming and data processing | Python |
| Machine learning | scikit-learn, Logistic Regression, Random Forest, XGBoost |
| Stochastic inventory research | Numerical and analytical optimization |
| Recovery optimization | PuLP, CBC, Mixed-Integer Linear Programming |
| Interactive application | Streamlit |
| Visualization | Plotly |
| Engineering and testing | Git, Pytest, dependency lock files |
| Deployment | Public Streamlit application |

The pinned PuLP version produced deprecation warnings in the release environment. Compatibility with future versions should be explicitly tested before upgrading.

## 17. Installation and Reproduction

### Clone the repository

```bash
git clone https://github.com/abhisarthak/AI-Driven-Circular-Supply-Chain-Optimization.git

cd AI-Driven-Circular-Supply-Chain-Optimization

python -m venv .venv
source .venv/bin/activate

python -m pip install -r requirements.txt
```

The repository contains dependency configuration and a lock file. For the verified local environment and any platform-specific setup requirements, consult the [Reproduction Guide](docs/REPRODUCTION_GUIDE.md).

### Launch the business application

```bash
python -m streamlit run data/dashboard/app.py
```

Open the local URL printed in the terminal, or use the [public demonstration](https://circular-supply-chain-intelligence.streamlit.app/).

### Run the automated tests

```bash
python -m pytest tests -q
```

The exact release test environment and data/artifact prerequisites are documented in the reproduction instructions. The test count and runtime may differ if the source, dependencies or input fixtures change.

### Reproduce analytical results

The maintained reproduction guide documents the required data inputs and verification commands for the historical research modules and optimization results.

Follow its prescribed order for data preparation, inventory analysis, ML evaluation, returns simulation, recovery optimization and verification.

- [Reproduction Guide](docs/REPRODUCTION_GUIDE.md)
- [Independent Validation Report](docs/VALIDATION_REPORT.md)
- [Machine Learning Development Report](docs/ML_DEVELOPMENT_REPORT.md)
- [Simulation Robustness Report](docs/SIMULATION_ROBUSTNESS.md)

## 18. Limitations and Deployment Considerations

The public application demonstrates live scenario solving and decision delivery, but it is a research prototype rather than a production reverse-logistics or inventory management system.

### Data and predictive limitations

- Historical Olist deliveries are not verified commercial returns.
- Return selection and recovery conditions are simulated.
- Delivery-risk performance varies over time.
- The final logistic regression was outperformed by the delivery-time business rule in the reported retrospective period.
- Historical threshold exploration used a test dataset and is not a deployment threshold-validation exercise.
- Neither the classifier nor the business rule has been validated prospectively in a real operational intervention process.

### Economic and optimization limitations

- Recovery value, processing costs, freight assumptions, condition eligibility and capacities require business-specific calibration.
- The objective optimizes modeled net value under the stated constraints, not dollar savings against an actual commercial operation.
- The inventory model and recovery optimizer are not fully coupled.
- Expansion scenarios exclude investment costs.
- The non-disposal rate does not quantify emissions, material yield, recycling quality or environmental life-cycle impact.
- Stochastic robustness is limited to the simulated sampling assumptions and tested scenario conditions.

### Application and deployment limitations

- The application does not automatically process real returns or execute recovery instructions.
- Live optimization is on-demand rather than continuous enterprise integration.
- Commercial-scale performance, security, privacy, data quality and operational approval require further validation.
- Actual recovery outcomes and intervention effectiveness are needed to evaluate business impact.

A production implementation would require verified return data, product-condition labels, calibrated recovery economics, independent prospective validation, system integration and operator approval.

## 19. Documentation and Release Evidence

| Resource | Purpose |
|---|---|
| [Independent Validation Report](docs/VALIDATION_REPORT.md) | Audited data, analytical and optimization results |
| [Reproduction Guide](docs/REPRODUCTION_GUIDE.md) | Reproduce the research and verification workflow |
| [ML Development Report](docs/ML_DEVELOPMENT_REPORT.md) | Chronological modeling and benchmark development |
| [Simulation Robustness Report](docs/SIMULATION_ROBUSTNESS.md) | Evaluation across simulated return scenarios |
| [Source modules](src/) | Analytical implementation and business logic |
| [Notebooks](notebooks/) | Research development and analytical experiments |
| [Scripts](scripts/) | Reproduction and independent verification |
| [Results](results/) | Research and analytical evidence |
| [Automated tests](tests/) | Regression and application verification |
| [Release v1.0.0](https://github.com/abhisarthak/AI-Driven-Circular-Supply-Chain-Optimization/releases/tag/v1.0.0) | Stable public release |
| [Portfolio case study](https://abhishek-portfolio-sepia.vercel.app/projects/circular-supply-chain) | Business- and recruiter-facing demonstration |

Historical development is retained for traceability. The maintained v1.0.0 decision engine, release verification and corrected feasible benchmarks take precedence over superseded historical outputs.

### Dataset attribution

Brazilian E-Commerce Public Dataset by Olist.

Source: [Kaggle — Olist Brazilian E-Commerce](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce).

The historical source data is attributed to Olist. The modeled return batches, recovery coefficients and scenario results are analytical constructs of this project.

## Author

**Abhishek Kumar**

M.Tech — Operations Research and Data Analytics

Indian Institute of Technology Kharagpur

Operations Research · Optimization · Supply Chain Analytics · Machine Learning · Applied AI

[Professional Portfolio](https://abhishek-portfolio-sepia.vercel.app) · [GitHub](https://github.com/abhisarthak) · [LinkedIn](https://www.linkedin.com/in/abhisarthak25/)

Developed through an AI-assisted engineering workflow involving analytical design, implementation, debugging, evaluation and documentation.

---

**From historical supply chain data to feasible, transparent and economically informed circular recovery decisions.**
