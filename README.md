# AI-Driven Circular Supply Chain Decision Intelligence


## Independently Audited Results

The project includes standalone reproduction scripts,
verified analytical outputs and automated regression tests.

| Metric | Verified result |
|---|---:|
| Historical orders | 96,470 |
| Processed order items | 110,189 |
| Simulated returns | 5,567 |
| Binary decision variables | 27,835 |
| Explicit optimization constraints | 33,407 |
| Optimal disposal scenarios | 5/5 |
| Capacity expansion experiments | 8 |
| Balanced modeled recovery value | R$391,321.05 |
| Improvement over feasible economic greedy | 0.4806% |
| Additional items diverted under zero disposal | 921 |
| Zero-disposal economic sacrifice | 1.8593% |
| Maximum tested capacity expansion benefit | R$3,814.93 |
| Automated regression tests | 14/14 passed |
| Dashboard execution checks | 6/6 passed |

### Methodological Corrections and Limitations

- The original heuristic was infeasible and is excluded
  from the corrected economic comparison.
- Historical random-split XGBoost ROC AUC: 0.733850.
- Chronological Random Forest ROC AUC: 0.516534.
- The predictive component is not recommended for
  operational deployment.
- Returns and recovery economics are simulated or assumed.
- Non-disposal rate is a circularity proxy.
- Modeled economic benefits are not realized savings.

### Documentation

- [Independent Validation Report](docs/VALIDATION_REPORT.md)
- [Reproduction Guide](docs/REPRODUCTION_GUIDE.md)

### Quick Start

Install dependencies:

    python -m pip install -r requirements.txt

Run automated tests:

    python -m pytest tests/test_project.py -v

Launch the dashboard:

    python -m streamlit run data/dashboard/app.py

---


## 1. Project Overview

This project develops an integrated, data-driven decision-support framework for supply chain management by combining machine learning, circular recovery optimization, and interactive visualization.

Using the Brazilian Olist e-commerce dataset, the project investigates two interconnected supply chain challenges: **forward logistics reliability** and **reverse logistics recovery decisions**.

The first component focuses on predicting late deliveries. Multiple machine learning classification models are developed and evaluated to identify orders at risk of delayed delivery. Since late deliveries represent a relatively small proportion of the dataset, model evaluation considers precision, recall, F1-score, ROC-AUC, and PR-AUC rather than relying solely on accuracy. XGBoost probability-threshold tuning is further explored to balance the number of orders flagged for intervention against the proportion of late deliveries identified.

The second component focuses on circular supply chain decision-making. An optimization model evaluates five potential recovery pathways: resale, repair, refurbishment, recycling, and disposal. Different disposal-cap scenarios are compared to understand the trade-offs between modeled economic value and circular recovery performance.

Finally, an interactive Streamlit dashboard brings together the predictive analytics, recovery optimization results, scenario comparisons, and decision recommendations.

The overall objective is to demonstrate how predictive analytics and optimization can work together to transform supply chain data into actionable operational and strategic decisions.

### Key Components

- **Supply Chain Data Analysis:** Exploration and preparation of the Olist e-commerce dataset.
- **Late Delivery Prediction:** Classification models for identifying orders at risk of delayed delivery.
- **Model Comparison and Threshold Tuning:** Evaluation of Logistic Regression, Random Forest, and XGBoost, including probability-threshold analysis.
- **Circular Recovery Optimization:** Evaluation of resale, repair, refurbishment, recycling, and disposal decisions.
- **Scenario Analysis:** Comparison of economic and circularity trade-offs under different disposal constraints.
- **Decision Support Dashboard:** Interactive visualization of predictive insights, optimization outcomes, and strategic recommendations.

## 2. Business Problem and Objectives

### 2.1 Business Problem

Modern e-commerce supply chains face challenges across both forward and reverse logistics.

In forward logistics, delayed deliveries can negatively affect customer satisfaction, order fulfilment efficiency, and overall supply chain reliability. However, identifying potentially delayed orders in advance is difficult because delivery performance can depend on several interacting factors, including seller performance, shipping characteristics, geographical distance, and order-related information.

At the same time, reverse logistics introduces another important challenge: determining what should happen to products entering a recovery or end-of-life process.

Simply disposing of products may result in the loss of recoverable economic value and reusable resources. However, selecting recovery alternatives also involves trade-offs between processing costs, potential recovery value, operational capacity, and sustainability objectives.

These challenges motivate an integrated decision-support approach that addresses two complementary questions:

1. **Forward Logistics:** Can machine learning identify orders with a higher probability of late delivery so that limited intervention resources can be prioritized?
2. **Reverse Logistics:** How should candidate products be allocated across different recovery pathways to balance economic value and circular recovery performance?

### 2.2 Project Objectives

The project aims to address these questions through the following objectives:

**A. Forward Logistics — Late Delivery Prediction**

1. Analyse historical e-commerce order and delivery information to understand late-delivery patterns.
2. Develop classification models to estimate the probability of late delivery.
3. Compare Logistic Regression, Random Forest, and XGBoost using appropriate classification metrics.
4. Address the impact of class imbalance by evaluating precision-recall performance alongside ROC-AUC.
5. Perform probability-threshold tuning to identify an intervention strategy that captures a meaningful proportion of late deliveries without flagging every order.

**B. Reverse Logistics — Circular Recovery Optimization**

1. Evaluate five recovery alternatives: resale, repair, refurbishment, recycling, and disposal.
2. Incorporate modeled recovery values and processing costs into an optimization framework.
3. Compare alternative disposal-cap scenarios to understand their impact on economic objective value and circular recovery performance.
4. Analyse the trade-offs between maximizing modeled economic value and achieving higher circular recovery.

**C. Integrated Decision Support**

1. Consolidate predictive analytics and optimization outputs into a unified analytical workflow.
2. Develop an interactive Streamlit dashboard to communicate model performance, delivery risks, recovery allocations, and scenario comparisons.
3. Translate analytical results into understandable operational and strategic recommendations.

### 2.3 Expected Business Value

The framework is designed to demonstrate how data-driven methods can support better supply chain decisions.

| Business Area | Intended Value |
|---|---|
| Delivery management | Identify high-risk orders for targeted intervention |
| Resource allocation | Prioritize intervention efforts rather than treating every order equally |
| Product recovery | Evaluate alternative recovery pathways |
| Economic decision-making | Compare modeled recovery value under different constraints |
| Circularity | Quantify the proportion of candidate items allocated to non-disposal pathways |
| Management visibility | Present analytical results through an interactive dashboard |

### 2.4 Scope and Assumptions

The project is an analytical decision-support exercise based on historical e-commerce data and modeled recovery scenarios.

The late-delivery component evaluates predictive performance on historical order data. The recovery component uses modeled economic assumptions and candidate-item allocations rather than verified real-world recovery transactions.

Consequently, the reported results should be interpreted as analytical and scenario-based findings, not as measured improvements in an operational supply chain deployment.

## 3. Dataset Description

### 3.1 Dataset Overview

The project uses the **Brazilian E-Commerce Public Dataset by Olist**, which contains historical information related to e-commerce transactions and order fulfilment.

The dataset provides information about different stages of the e-commerce supply chain, including orders, customers, sellers, products, payments, reviews, and delivery-related activities.

These records provide an opportunity to analyse order fulfilment patterns and investigate factors associated with late deliveries.

For the forward-logistics prediction component, the data was consolidated into an order-level analytical dataset.

### 3.2 Order-Level Dataset

The prepared analytical dataset contains the following:

| Attribute | Value |
|---|---:|
| Unique orders | 96,470 |
| Prediction task | Binary classification |
| Target variable | Late delivery |
| Positive class | Late delivery |
| Negative class | On-time delivery |

Each observation represents an individual order, and the objective is to determine whether that order experienced a late delivery.

### 3.3 Target Variable

The prediction target distinguishes between late and non-late deliveries.

- **Late delivery (1):** The order was delivered after its estimated delivery date.
- **Not late (0):** The order was not delivered after its estimated delivery date.

The overall late-delivery distribution in the prepared dataset is:

| Delivery Category | Number of Orders | Percentage |
|---|---:|---:|
| Late deliveries | 7,826 | 8.11% |
| Non-late deliveries | 88,644 | 91.89% |
| **Total** | **96,470** | **100%** |

### 3.4 Class Imbalance

The dataset exhibits a significant class imbalance, with late deliveries representing approximately 8.11% of all orders.

This creates an important modeling challenge. A classifier could achieve high accuracy simply by predicting that most orders will not be late, while failing to identify a substantial proportion of genuinely delayed orders.

Therefore, model evaluation considers metrics such as precision, recall, F1-score, ROC-AUC, and PR-AUC. Particular attention is given to recall and precision-recall performance because the business objective is to identify potentially delayed orders for targeted intervention.

### 3.5 Dataset Scope and Limitations

The dataset represents historical e-commerce transactions and delivery outcomes. It supports retrospective analysis of delivery patterns and the development of late-delivery prediction models.

The predictive results should not automatically be interpreted as proof that every flagged order could have been prevented from becoming late. The model identifies statistical risk based on available historical information; actual prevention depends on whether suitable operational interventions are possible.

The exact source-table joins, final feature list, missing-value treatment, and train-test partitioning are documented in the subsequent methodology sections.

## 4. Data Preparation and Feature Engineering

### 4.1 Data Integration

The original Olist dataset consists of multiple interconnected tables containing information about orders and different aspects of the e-commerce fulfilment process.

These datasets were consolidated into an order-level analytical dataset for the late-delivery prediction task.

The resulting dataset contains:

- 96,470 unique orders.
- Approximately 23–24 analytical columns.
- One target variable representing late-delivery status.
- Explanatory variables used to identify patterns associated with delivery delays.

The order-level structure ensures that each observation corresponds to an individual order rather than an individual transaction, product, or customer record.

### 4.2 Data Cleaning and Preparation

Data preparation is an important step because the original transactional tables may contain missing values, inconsistent data types, duplicate records, and variables that are not directly suitable for machine learning.

The preparation workflow focuses on producing a consistent analytical dataset in which the target variable and explanatory features can be used for model development.

The exact cleaning operations, missing-value treatment, duplicate handling, and data-type conversions will be documented after verification against the implementation.

### 4.3 Target Variable Construction

The prediction target represents whether an order was delivered later than its estimated delivery date.

The target is formulated as a binary classification variable:

- `1` — Late delivery.
- `0` — Non-late delivery.

This formulation allows classification models to estimate the probability that an order belongs to the late-delivery category.

### 4.4 Feature Engineering

The prepared order-level dataset contains explanatory variables intended to capture information relevant to delivery performance.

These features form the input to the machine learning pipeline. Their exact names, data types, transformations, and business interpretations will be documented in the feature description table after checking the final modeling notebook.

### 4.5 Final Modeling Dataset

After data preparation, the resulting dataset is used for model training and evaluation.

| Dataset characteristic | Value |
|---|---:|
| Unique orders | 96,470 |
| Analytical columns | Approximately 23–24 |
| Target variable | Late delivery |
| Problem type | Binary classification |
| Positive class proportion | 8.11% |

The prepared dataset serves as the common input for comparing the classification models discussed in the next section.


## 5. Machine Learning Methodology and Model Development

### 5.1 Problem Formulation

Late-delivery prediction is formulated as a supervised binary classification problem.

Given the available order-level features, the objective is to estimate the probability that an order will experience a late delivery.

The target variable is defined as:

- `1`: Late delivery
- `0`: Non-late delivery

The classification models learn relationships between the explanatory variables and historical delivery outcomes to identify orders associated with a higher risk of delay.

### 5.2 Models Evaluated

Three machine learning algorithms were explored:

**1. Logistic Regression**

Logistic Regression is a statistical classification algorithm that estimates the probability of an observation belonging to a particular class.

It provides a useful baseline model and allows the relationship between input features and predicted delivery risk to be examined.

**2. Random Forest Classifier**

Random Forest is an ensemble learning algorithm that combines predictions from multiple decision trees.

It can capture nonlinear relationships and interactions between features, making it useful for modelling complex delivery patterns.

**3. XGBoost Classifier**

XGBoost is a gradient-boosting algorithm that builds an ensemble of decision trees sequentially, with subsequent trees learning from the errors of earlier trees.

It is capable of modelling complex relationships and is particularly useful for structured tabular datasets.

### 5.3 Model Evaluation Metrics

Because late deliveries account for only approximately 8.11% of the dataset, accuracy alone is not sufficient to evaluate model performance.

The following metrics are considered:

- **Accuracy:** Proportion of all predictions that are correct.
- **Precision:** Proportion of predicted late deliveries that are actually late.
- **Recall:** Proportion of actual late deliveries correctly identified.
- **F1-score:** Harmonic mean of precision and recall.
- **ROC-AUC:** Measures the model's ability to distinguish between the two classes across classification thresholds.
- **PR-AUC:** Measures the precision-recall trade-off across different thresholds and is particularly informative for imbalanced classification problems.

### 5.4 Model Comparison

The recorded model evaluation results are:

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.6371 | 0.1239 | 0.5719 | 0.2036 | 0.6496 | 0.1428 |
| Random Forest | 0.7844 | 0.1913 | 0.5137 | 0.2788 | 0.7280 | 0.2203 |
| XGBoost | 0.9185 | 0.4429 | 0.0198 | 0.0379 | 0.7338 | 0.2244 |

### 5.5 Model Evaluation Insights

The comparison highlights several important observations:

- Logistic Regression provides a baseline for identifying late deliveries, with relatively high recall but lower precision.
- Random Forest achieves a better balance between precision and recall than Logistic Regression.
- XGBoost achieves the highest ROC-AUC and PR-AUC among the three models, indicating stronger overall ranking performance across classification thresholds.
- However, XGBoost's default classification threshold of 0.50 produces very low recall, identifying only a small proportion of actual late deliveries.

This demonstrates an important distinction between a model's ability to rank observations by risk and its performance at a particular classification threshold.

### 5.6 Model Selection Consideration

Based on the recorded ROC-AUC and PR-AUC results, XGBoost emerged as the strongest candidate for further threshold-based analysis.

However, its default threshold of 0.50 was not suitable for the intended intervention strategy because of its extremely low recall.

Therefore, probability-threshold tuning was performed to investigate how the model could capture more late deliveries while keeping the number of flagged orders within a manageable range.

The final intervention strategy is discussed in the next section.

### **Section 6 — Probability Threshold Tuning and Late-Delivery Intervention Strategy**

This is one of the most important sections of the project because it demonstrates how we translated machine learning predictions into an operational decision.

The central idea is simple: **predicting which orders are risky is not enough; we also need to decide how many orders the business should intervene on.**

### **6.1 Why Threshold Tuning Was Necessary**

XGBoost estimates a probability of late delivery for each order.

A conventional binary classifier uses a default probability threshold of 0.50:

- Probability ≥ 0.50 → Late delivery (1).
- Probability below 0.50 → Non-late delivery (0).

However, the default threshold produced only 1.98% recall in our recorded evaluation.

This means that the model identified only a very small proportion of actual late deliveries.

Since the objective was to identify more potentially delayed orders for intervention, we explored lower probability thresholds.

### **6.2 Threshold Optimization**

Instead of using a fixed threshold of 0.50, multiple thresholds were evaluated to understand the trade-off between precision, recall, and intervention workload.

| Threshold | Precision | Recall | F1-score | Flagged orders |
| --------- | --------- | ------ | -------- | -------------- |
| 0.05      | 12.43%    | 79.49% | 21.50%   | 10,005         |
| 0.10      | 18.83%    | 54.12% | 27.94%   | 4,498          |
| 0.15      | 24.00%    | 40.38% | 30.11%   | 2,633          |
| 0.20      | 28.49%    | 30.16% | 29.30%   | 1,657          |
| 0.25      | 31.27%    | 21.92% | 25.77%   | 1,097          |
| 0.30      | 35.30%    | 15.65% | 21.69%   | 694            |
| 0.35      | 37.99%    | 11.12% | 17.20%   | 458            |
| 0.40      | 40.60%    | 6.90%  | 11.80%   | 266            |
| 0.45      | 42.75%    | 3.77%  | 6.93%    | 138            |
| 0.50      | 44.29%    | 1.98%  | 3.79%    | 70             |

### **6.3 Selecting the Intervention Threshold**

A threshold of **0.10** was selected for the recorded intervention analysis.

At this threshold, the model achieved:

## **XGBoost — Threshold 0.10**

# **54.12%**

Recall

# **18.83%**

Precision

# **4,498**

Flagged test-set orders

# **23.31%**

Share of test set flagged

The interpretation is:

- The model flagged 4,498 orders in the held-out test set.
- These orders represented approximately 23.31% of the test set.
- The model identified 54.12% of all actual late deliveries in that test set.
- Of the flagged orders, 18.83% were actually late.

The denominator is important: 4,498 is a test-set count, not 23.31% of the complete 96,470-order dataset.

### **6.4 Comparison with Random Targeting**

To understand whether model-based prioritization adds value, we can compare it with a hypothetical strategy that randomly selects the same proportion of orders for intervention.

The model captures 54.12% of actual late deliveries while flagging 23.31% of the test set.

The corresponding relative capture lift is:

\\[ \text{Capture Lift} = \frac{54.12}{23.31} \approx 2.32 \\]

This means the model captures approximately **2.32 times as many late deliveries as random targeting of the same proportion of orders**, assuming the same test population and intervention budget.

### **6.5 Operational Interpretation**

The threshold represents a business decision rather than merely a technical parameter.

- A lower threshold identifies more potentially late orders but increases the intervention workload and false positives.
- A higher threshold reduces the number of flagged orders but misses more actual late deliveries.
- The selected threshold of 0.10 represents one possible balance between delivery-risk capture and intervention capacity.

This approach allows a supply chain team to prioritize potentially problematic orders instead of allocating the same intervention effort to every order.

### **6.6 Important Limitation**

The threshold of 0.10 is a selected analytical operating point, not a universally optimal threshold.

The final choice should depend on intervention costs, the consequences of missed late deliveries, available operational capacity, and the effectiveness of interventions.

The analysis demonstrates potential prioritization value, but it does not establish that flagged orders were successfully prevented from becoming late.

### **Understanding the threshold trade-off**

Precision and recall across thresholds

Recorded XGBoost threshold-tuning results.

PrecisionRecall

0%25%50%75%100%0.050.100.150.200.250.300.350.400.450.50


## 7. Delivery Risk Segmentation and Decision Prioritization

### 7.1 Motivation

The late-delivery prediction model generates risk estimates for individual orders. However, presenting thousands of individual probability scores is not always practical for operational decision-making.

To make the predictions more actionable, orders can be grouped into risk categories based on their estimated probability of late delivery.

This creates a more interpretable view of delivery risk and helps identify orders that may require closer monitoring or intervention.

### 7.2 Risk Categories

The project uses four risk segments:

- **Low Risk:** Orders with relatively low predicted delivery risk.
- **Medium Risk:** Orders with a moderate predicted probability of late delivery.
- **High Risk:** Orders with elevated predicted delivery risk.
- **Critical Risk:** Orders with the highest predicted delivery risk.

These categories provide a structured way to interpret model outputs and communicate delivery risk.

### 7.3 Risk Segment Validation

The recorded risk-segmentation analysis produced the following results:

| Risk Category | Actual Late-Delivery Rate | Average Predicted Risk |
|---|---:|---:|
| Low | 4.85% | 4.44% |
| Medium | 13.20% | 13.93% |
| High | 26.17% | 27.60% |
| Critical | 40.60% | 47.50% |

The results show an increasing relationship between the assigned risk category and the observed late-delivery rate.

In particular, the Critical category has a substantially higher observed late-delivery rate than the Low category.

This indicates that the risk segmentation provides an interpretable way to distinguish orders with different levels of delivery risk.

### 7.4 Operational Interpretation

The risk categories can support differentiated monitoring strategies:

| Risk Category | Possible Operational Response |
|---|---|
| Low | Routine order monitoring |
| Medium | Periodic delivery-status monitoring |
| High | Proactive seller or logistics coordination |
| Critical | Priority review and possible intervention |

These responses represent potential applications of the risk scores. They should not be interpreted as interventions that were actually executed or evaluated in the project.

### 7.5 Decision-Support Value

Risk segmentation bridges the gap between model predictions and operational decision-making.

Instead of treating every order equally, supply chain teams can use risk categories to:

- Identify orders requiring closer monitoring.
- Prioritize limited intervention resources.
- Communicate delivery risk more clearly.
- Compare observed delivery outcomes across predicted risk groups.

The segmentation therefore provides an additional layer of interpretability to the late-delivery prediction framework.

## 8. Circular Supply Chain and Recovery Optimization

### 8.1 Motivation

Traditional supply chain management primarily focuses on moving products from suppliers to customers. However, sustainable supply chain management also considers what happens to products after their initial use or when they become candidates for recovery.

Circular supply chain management aims to retain product value and reduce unnecessary disposal by considering alternative recovery pathways.

Depending on product condition, economic feasibility, and recovery constraints, different products may be suitable for resale, repair, refurbishment, or recycling rather than disposal.

The objective of this component is to evaluate how candidate products can be allocated across alternative recovery pathways while considering modeled economic returns and disposal constraints.

### 8.2 Recovery Pathways

The optimization framework considers five recovery alternatives:

**1. Resale**

Products that meet the assumed resale eligibility conditions can be directed towards resale to recover a substantial portion of their original economic value.

**2. Repair**

Products requiring corrective work can be considered for repair before being returned to a usable condition.

**3. Refurbishment**

Products that are not suitable for direct resale but have potential for restoration can be assigned to refurbishment.

**4. Recycling**

Products that cannot be economically recovered through resale, repair, or refurbishment can be considered for material recovery through recycling.

**5. Disposal**

Products that are not allocated to the other recovery pathways can be assigned to disposal. This represents the non-circular alternative in the modeled recovery framework.

### 8.3 Optimization Objective

The optimization model evaluates the allocation of candidate items across the five recovery pathways.

The primary economic objective is to maximize the modeled net recovery value, considering the assumed recovery values and associated processing costs.

At the same time, disposal constraints are introduced to examine how restricting the proportion of items assigned to disposal affects the economic objective and overall circular recovery performance.

The model therefore explores the relationship between two important dimensions:

- **Economic performance:** Maximizing modeled net recovery value.
- **Circular recovery performance:** Increasing the proportion of candidate items allocated to non-disposal pathways.

### 8.4 Scenario-Based Decision Analysis

Rather than evaluating only one recovery configuration, the project compares multiple scenarios with different disposal constraints.

This allows decision-makers to understand how stricter circularity requirements influence the allocation of items and the resulting modeled economic value.

The scenarios include:

- Balanced recovery.
- Profit-focused recovery.
- Green recovery.
- Highly circular recovery.
- Zero-disposal recovery.

The numerical results and scenario-specific trade-offs are presented in the following sections.

### 8.5 Modeling Scope

The recovery optimization is a modeled decision exercise based on candidate items and assumed recovery economics.

The 5,567-item population is described as a candidate recovery population, not as a verified dataset of actual returned products.

Similarly, the recovery values and processing costs represent modeling assumptions rather than independently verified real-world operational costs.

The purpose of this analysis is to demonstrate how optimization can support recovery-allocation decisions under alternative economic and circularity constraints.

## 9. Optimization Model Formulation and Economic Assumptions

### 9.1 Decision-Making Framework

The recovery optimization component evaluates how a population of 5,567 candidate items can be allocated across five recovery pathways:

1. Resale
2. Repair
3. Refurbishment
4. Recycling
5. Disposal

The objective is to maximize the modeled net recovery value while examining the impact of different disposal constraints.

The framework evaluates the economic contribution of alternative recovery pathways using assumed recovery values and associated processing costs.

### 9.2 Economic Assumptions

The model incorporates the following recorded assumptions:

| Parameter | Modeling Assumption |
|---|---|
| Reverse logistics cost | 80% of freight value |
| Resale recovery value | 70% of product price for products meeting the specified review-score condition |
| Refurbishment recovery value | 50% of product price for products within the specified review-score range |
| Recycling recovery value | 15% of product price |
| Disposal cost | 5% of product price |
| Repair economics | Formula to be verified from implementation |

These values are scenario assumptions used to construct the recovery model. They should not be interpreted as actual costs or recovery rates reported by Olist.

### 9.3 Economic Objective

The model evaluates the net economic value associated with different recovery allocations.

Conceptually, the objective considers:

- Economic value recovered through resale, repair, refurbishment, and recycling.
- Reverse logistics and recovery processing costs.
- Costs associated with disposal.

The model seeks an allocation that maximizes the resulting modeled net recovery value while satisfying the applicable recovery and disposal constraints.

The exact objective-function equation and its coefficients will be documented after verification of the optimization code.

### 9.4 Disposal Constraints

To investigate the relationship between economic performance and circular recovery, the model compares scenarios with different restrictions on disposal.

A tighter disposal constraint requires a larger proportion of candidate items to be allocated to non-disposal recovery pathways.

This makes it possible to examine whether higher circular recovery can be achieved without a substantial reduction in modeled economic value.

### 9.5 Optimization Scenarios

The project evaluates five scenarios:

| Scenario | Decision Focus |
|---|---|
| Balanced | Balance modeled economic value and circular recovery |
| Profit Focused | Prioritize maximum modeled economic value |
| Green | Apply a stricter disposal constraint |
| Highly Circular | Further restrict disposal to increase circular recovery |
| Zero Disposal | Allocate all candidate items to non-disposal pathways |

### 9.6 Modeling Limitations

The optimization results depend on the assumed recovery values, processing costs, candidate-item population, and operational constraints.

The model should therefore be interpreted as a scenario-based decision framework rather than a direct measurement of actual reverse-logistics performance.

The specific optimization library, solver, variable types, repair economics, and mathematical constraints should be established from the implementation before making more detailed technical claims.

## 10. Optimization Results and Scenario Comparison

### 10.1 Scenario Analysis

The optimization model was evaluated under five different scenarios to investigate the trade-off between modeled economic value and circular recovery.

Each scenario represents a different recovery strategy, with varying restrictions on the proportion of candidate items allocated to disposal.

The recorded results are summarized below.

### 10.2 Scenario Comparison

| Scenario | Modeled Objective Value | Disposal Items | Circular Recovery |
|---|---:|---:|---:|
| Balanced | 391,321.05 | 556 | 90.01% |
| Profit Focused | 392,359.49 | 921 | 83.46% |
| Green | 389,319.41 | 278 | 95.01% |
| Highly Circular | 387,540.57 | 111 | 98.01% |
| Zero Disposal | 385,064.18 | 0 | 100.00% |

*Objective values are reported in the model's units. The underlying currency and interpretation should be confirmed from the implementation.*

### 10.3 Balanced Scenario

The Balanced scenario aims to achieve a compromise between modeled economic value and circular recovery.

Its recorded results are:

- Modeled objective value: 391,321.05
- Total candidate items: 5,567
- Disposal items: 556
- Circular recovery rate: 90.01%

Recovery allocation:

| Recovery Pathway | Items |
|---|---:|
| Resale | 1,500 |
| Repair | 2,000 |
| Refurbishment | 1,378 |
| Recycling | 133 |
| Disposal | 556 |
| **Total** | **5,567** |

This scenario demonstrates how the model allocates candidate items across multiple recovery pathways while retaining a relatively high modeled economic objective value.

### 10.4 Profit-Focused Scenario

The Profit Focused scenario prioritizes maximizing the modeled economic objective value.

Its recorded results are:

- Modeled objective value: 392,359.49
- Disposal items: 921
- Circular recovery rate: 83.46%

Recovery allocation:

| Recovery Pathway | Items |
|---|---:|
| Resale | 1,500 |
| Repair | 2,000 |
| Refurbishment | 1,131 |
| Recycling | 15 |
| Disposal | 921 |
| **Total** | **5,567** |

Compared with the Balanced scenario, the Profit Focused scenario produces a higher modeled objective value but allocates more items to disposal.

### 10.5 Green Scenario

The Green scenario introduces a stricter disposal restriction to improve circular recovery.

Recorded results:

- Modeled objective value: 389,319.41
- Disposal items: 278
- Circular recovery rate: 95.01%

This scenario illustrates how stricter disposal restrictions can increase the proportion of candidate items assigned to recovery pathways, with a corresponding change in modeled economic performance.

### 10.6 Highly Circular Scenario

The Highly Circular scenario further restricts disposal.

Recorded results:

- Modeled objective value: 387,540.57
- Disposal items: 111
- Circular recovery rate: 98.01%

The scenario demonstrates the possibility of achieving very high circular recovery while retaining a substantial portion of the modeled economic objective value.

### 10.7 Zero Disposal Scenario

The Zero Disposal scenario imposes a complete restriction on disposal.

Recorded results:

- Modeled objective value: 385,064.18
- Disposal items: 0
- Circular recovery rate: 100%

All candidate items are allocated to one of the four non-disposal recovery pathways.

### 10.8 Economic and Circularity Trade-off

The Balanced scenario achieves approximately 90.01% circular recovery, while the Profit Focused scenario achieves approximately 83.46%.

The difference in their modeled objective values is:

\[
392359.49 - 391321.05 = 1038.44
\]

Relative to the Profit Focused objective value:

\[
\frac{1038.44}{392359.49}\times100
\approx 0.26\%
\]

Therefore, the Balanced scenario has a modeled objective value approximately 0.26% lower than the Profit Focused scenario, while achieving a higher circular recovery rate.

This illustrates an important decision-making insight: a relatively small reduction in modeled economic value can correspond to a meaningful improvement in circular recovery performance.

### 10.9 Key Findings

The scenario analysis highlights the following:

- The Profit Focused scenario achieves the highest recorded modeled objective value.
- The Balanced scenario achieves approximately 90% circular recovery with an objective value close to the Profit Focused scenario.
- The Green and Highly Circular scenarios demonstrate progressively higher recovery rates under stricter disposal restrictions.
- The Zero Disposal scenario achieves 100% circular recovery within the modeled allocation framework.
- The results illustrate the trade-off between modeled economic performance and circular recovery objectives.

## 11. Streamlit Dashboard and Decision Support

### 11.1 Dashboard Overview

An interactive dashboard was developed using Streamlit to consolidate the outputs of the supply chain analytics and circular recovery optimization framework.

The dashboard provides a unified interface for exploring late-delivery prediction results, understanding delivery risk, examining recovery allocations, comparing optimization scenarios, and reviewing decision recommendations.

It connects the analytical components of the project through a common decision-support interface.

### 11.2 Dashboard Modules

The application is organized into five main sections.

**1. Executive Overview**

Provides a high-level summary of the supply chain analysis, including key performance indicators and an overview of the predictive and optimization components.

**2. Late Delivery Intelligence**

Presents the late-delivery prediction analysis, including model-related insights and delivery-risk information. It helps users understand the distribution of delivery risks and the potential value of targeted interventions.

**3. Circular Recovery Optimization**

Displays the allocation of candidate items across resale, repair, refurbishment, recycling, and disposal pathways.

It provides visibility into the modeled recovery strategy and its associated economic outcomes.

**4. Scenario Trade-offs**

Allows users to examine and compare alternative recovery scenarios, including Balanced, Profit Focused, Green, Highly Circular, and Zero Disposal.

The comparison highlights the relationship between modeled economic objective values, disposal allocations, and circular recovery rates.

**5. Decision Recommendations**

Consolidates the analytical findings into decision-oriented insights, helping users understand the implications of alternative delivery-risk and recovery strategies.

### 11.3 Technology Used

The dashboard is developed using Streamlit, with Python-based data processing and analytical outputs supporting the visualizations.

The application reads its supporting dashboard datasets from the project directory and presents the results through an interactive interface.

### 11.4 Decision-Support Value

The dashboard translates technical model outputs into information that can be interpreted by supply chain analysts and decision-makers.

It supports:

- Understanding late-delivery risk patterns.
- Reviewing model-based intervention insights.
- Examining recovery allocations across different pathways.
- Comparing economic and circularity trade-offs.
- Communicating analytical findings through a centralized interface.

The dashboard acts as the presentation and decision-support layer of the project, connecting predictive analytics with optimization-based recovery planning.

### 11.5 Application Scope

The dashboard presents analytical outputs and modeled scenarios. It should be interpreted as a decision-support prototype rather than a live supply chain execution system.

Actual delivery interventions, product recovery operations, and their real-world outcomes are outside the scope of the demonstrated analytical results.

## 12. Project Architecture and Repository Structure

### 12.1 Project Architecture

The project follows a modular analytical workflow consisting of data preparation, predictive modeling, optimization, and dashboard visualization.

The architecture can be divided into four major components:

1. **Data Layer:** Contains the source and prepared datasets used for supply chain analysis.
2. **Predictive Analytics Layer:** Performs late-delivery classification, model evaluation, and probability-threshold analysis.
3. **Optimization Layer:** Evaluates candidate-item allocation across alternative circular recovery pathways and disposal scenarios.
4. **Presentation Layer:** Uses Streamlit to communicate analytical results through an interactive dashboard.

### 12.2 Repository Structure

The dashboard implementation is located in `data/dashboard/app.py`, with its supporting CSV files stored in the same directory.

The verified dashboard-related structure is:

```text
project-root/
│
└── data/
    └── dashboard/
        ├── app.py
        ├── dashboard_kpis.csv
        ├── dashboard_portfolio.csv
        ├── dashboard_pumps.csv
        └── dashboard_strategy.csv
```

The remaining repository structure, including the source notebooks, modeling scripts, optimization implementation, and other datasets, will be added after inspecting the actual repository.

### 12.3 Dashboard Data Integration

The Streamlit application reads its supporting CSV files relative to the application directory.

This allows the dashboard to access its analytical outputs without relying on hardcoded absolute file paths.

The dashboard acts as the presentation layer, bringing together the outputs of the predictive analytics and circular recovery components.

### 12.4 Reproducibility

The repository is intended to provide a clear separation between analytical development, generated outputs, and dashboard presentation.

The complete execution instructions, dependency list, and data preparation workflow will be documented after the repository structure and environment configuration have been verified.

## 13. Installation and Execution

### 13.1 Prerequisites

The project uses Python and Streamlit for its analytical dashboard.

Before running the application, ensure that Python and the required project dependencies are installed.

The exact Python version and dependency versions should be taken from the project's environment configuration to ensure reproducibility.

### 13.2 Environment Setup

Create and activate a dedicated Python environment:

```bash
conda create -n supplychain python=3.x
conda activate supplychain
```

Install the project dependencies using the dependency file provided in the repository.

For example, if the repository contains a `requirements.txt` file:

```bash
pip install -r requirements.txt
```

The Python version and dependency installation instructions should be updated to match the verified project configuration.

### 13.3 Launching the Dashboard

From the project root directory, run:

```bash
python -m streamlit run data/dashboard/app.py
```

Streamlit will start the application and provide a local URL through which the dashboard can be accessed in a web browser.

### 13.4 Dashboard Data Requirements

The dashboard requires its supporting CSV files to be available in the expected directory.

Ensure that the required files are present alongside `app.py` before launching the application.

### 13.5 Reproducibility Notes

For a reproducible setup, the repository should include:

- A dependency file specifying the required Python packages.
- The verified Python version.
- The expected input and dashboard data files.
- Instructions for preparing the analytical outputs, where applicable.
- Any required configuration or environment variables.

The final installation instructions should be updated after checking the repository's dependency and environment files.

## 14. Results, Key Findings, and Business Implications

The project combines predictive analytics and optimization to examine two important dimensions of supply chain decision-making: delivery reliability and circular recovery.

### 14.1 Late-Delivery Prediction Results

Three machine learning models were evaluated for identifying potentially late deliveries.

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 63.71% | 12.39% | 57.19% | 20.36% | 0.6496 | 0.1428 |
| Random Forest | 78.44% | 19.13% | 51.37% | 27.88% | 0.7280 | 0.2203 |
| XGBoost | 91.85% | 44.29% | 1.98% | 3.79% | 0.7338 | 0.2244 |

**Key findings:**

- XGBoost achieved the highest recorded ROC-AUC and PR-AUC, indicating stronger ranking performance among the three evaluated models.
- Its default-threshold recall was very low, meaning that it identified only a small proportion of actual late deliveries at that operating point.
- Random Forest achieved a more balanced precision-recall result than XGBoost at the recorded default threshold.
- Accuracy alone is not sufficient for evaluating this problem because late deliveries represent a minority class.

### 14.2 Threshold-Based Intervention Results

To examine how prediction probabilities could support operational prioritization, different classification thresholds were evaluated.

At a threshold of 0.10, the recorded XGBoost results were:

| Metric | Result |
|---|---:|
| Precision | 18.83% |
| Recall | 54.12% |
| F1-Score | 27.94% |
| Flagged orders | 4,498 |
| Share of held-out test set flagged | 23.31% |

At this threshold, the model identifies approximately 54% of actual late deliveries while flagging approximately 23% of the held-out test population.

This corresponds to approximately 2.32 times the late-delivery capture rate of random targeting at the same selection proportion, assuming the figures use the same evaluation population.

**Business implication:** Instead of treating every order equally, an operations team could use predicted risk to prioritize a manageable subset of orders for additional monitoring and proactive coordination.

The threshold represents a possible operating choice, not a universally optimal setting. Its suitability depends on intervention capacity and the relative cost of missed delays versus unnecessary alerts.

### 14.3 Delivery Risk Segmentation

The project also examines four delivery-risk categories.

| Risk Category | Actual Late Rate | Average Predicted Risk |
|---|---:|---:|
| Low | 4.85% | 4.44% |
| Medium | 13.20% | 13.93% |
| High | 26.17% | 27.60% |
| Critical | 40.60% | 47.50% |

The recorded results show increasing actual late-delivery rates across the risk categories.

**Business implication:** Risk categories can make model outputs easier to interpret and can help operations teams distinguish routine orders from orders that may need closer attention.

The exact category boundaries and evaluation population should be verified against the implementation before these results are treated as final.

### 14.4 Circular Recovery Optimization Results

The reverse-logistics component evaluates five possible recovery pathways:

- Resale
- Repair
- Refurbishment
- Recycling
- Disposal

The optimization model was evaluated using five scenarios with different recovery and disposal trade-offs.

| Scenario | Modeled Objective Value | Items Disposed | Circular Recovery Rate |
|---|---:|---:|---:|
| Balanced | 391,321.05 | 556 | 90.01% |
| Profit Focused | 392,359.49 | 921 | 83.46% |
| Green (5% cap) | 389,319.41 | 278 | 95.01% |
| Highly Circular (2%) | 387,540.57 | 111 | 98.01% |
| Zero Disposal | 385,064.18 | 0 | 100.00% |

The circular recovery rate is calculated as:

\[
\text{Circular Recovery Rate}
=
\frac{\text{Total Candidate Items}-\text{Disposal Items}}
{\text{Total Candidate Items}}
\times 100
\]

**Key findings:**

- The Profit Focused scenario achieves the highest recorded objective value but also results in the largest number of disposed items.
- The Balanced scenario achieves approximately 90% circular recovery.
- The Green and Highly Circular scenarios reduce the number of items assigned to disposal while maintaining a high modeled objective value.
- The Zero Disposal scenario assigns all candidate items to non-disposal pathways, achieving a 100% allocation-based circular recovery rate.

These results demonstrate how changing scenario constraints or priorities can alter the allocation of candidate items across recovery pathways.

### 14.5 Overall Business Implications

The combined analytical framework provides four important decision-support capabilities:

1. **Proactive delivery monitoring:** Use predicted delivery risk to identify orders that may require attention.
2. **Workload prioritization:** Adjust classification thresholds according to the available operational capacity for reviewing flagged orders.
3. **Recovery pathway allocation:** Evaluate how candidate items can be distributed across resale, repair, refurbishment, recycling, and disposal.
4. **Scenario-based decision-making:** Compare economic objective values and allocation-based circular recovery rates before selecting a recovery strategy.

### 14.6 Overall Project Takeaway

The central contribution of this project is the integration of predictive analytics with optimization-based decision support.

The forward-logistics component estimates delivery risk, while the reverse-logistics component evaluates alternative recovery allocations. The Streamlit dashboard brings these analytical outputs together to support a more structured view of supply chain decisions.

The results are based on historical data and modeled assumptions. They should therefore be interpreted as analytical decision-support findings rather than measured improvements in operational performance or environmental impact.

## 15. Limitations, Assumptions, and Future Improvements

Although the project integrates predictive analytics and circular recovery optimization, several limitations should be considered when interpreting its results.

### 15.1 Machine Learning Limitations

**1. Class Imbalance**

Late deliveries represent approximately 8.11% of the prepared order-level dataset. This creates a class imbalance problem in which a model may achieve high accuracy while failing to identify a substantial proportion of late deliveries.

Consequently, the project considers precision, recall, F1-score, ROC-AUC, and PR-AUC rather than relying on accuracy alone.

**2. Threshold Sensitivity**

The classification threshold directly affects the number of orders flagged for intervention.

A lower threshold can identify more potentially late deliveries but may also increase false-positive alerts and operational workload.

The threshold of 0.10 represents one evaluated operating point. Its suitability depends on the organization's intervention capacity and business priorities.

**3. Historical Data Dependence**

The predictive models are based on historical e-commerce data. Changes in logistics networks, customer behavior, delivery partners, and operational conditions may affect future model performance.

Periodic evaluation and model recalibration would therefore be necessary before practical deployment.

**4. Predictive Performance Does Not Guarantee Operational Improvement**

Identifying a potentially late order does not automatically prevent a delay.

Actual improvement would depend on whether suitable interventions are available, whether operations teams act on the alerts, and whether those interventions are effective.

### 15.2 Optimization Limitations and Modeling Assumptions

**1. Assumption-Based Economic Parameters**

The reverse-logistics model uses assumed economic parameters, including:

- Reverse logistics cost modeled as 80% of freight value.
- Recycling recovery value modeled as 15% of product price.
- Disposal cost modeled as 5% of product price.
- Resale and refurbishment recovery values modeled using specified product-price percentages.

These values are modeling assumptions rather than verified transaction-level recovery costs or revenues.

**2. Candidate-Item Population**

The optimization component evaluates 5,567 candidate items.

The results should be interpreted within the scope of this modeled population. They should not automatically be generalized to every returned product or to an entire real-world supply chain.

**3. Simplified Recovery Pathways**

The model considers five recovery options: resale, repair, refurbishment, recycling, and disposal.

In practice, recovery decisions may also depend on product condition, inspection results, spare-parts availability, repair capacity, market demand, transportation distance, and processing time.

**4. Environmental Impact Is Not Directly Measured**

The circular recovery rate is based on the proportion of candidate items assigned to non-disposal pathways.

It does not directly measure carbon emissions avoided, energy savings, material recovery, landfill impact, or other environmental outcomes.

A 100% modeled circular recovery rate should therefore not be interpreted as zero environmental impact.

### 15.3 Dashboard Limitations

The Streamlit dashboard is an analytical decision-support prototype.

It presents model outputs, recovery allocations, and scenario comparisons. It does not currently establish a live connection to logistics systems, automatically execute interventions, or control real-world recovery operations.

Its usefulness therefore depends on the quality, availability, and correctness of the underlying analytical outputs.

### 15.4 Future Improvements

The following improvements could make the framework more realistic and operationally useful.

| Area | Potential Improvement |
|---|---|
| Predictive modeling | Evaluate additional models and improve minority-class detection |
| Model evaluation | Use time-based validation and monitor performance drift |
| Threshold selection | Incorporate intervention costs and operational capacity |
| Explainability | Use SHAP to understand important delivery-risk drivers |
| Delivery intelligence | Incorporate real-time shipment tracking and logistics updates |
| Recovery optimization | Calibrate economic assumptions using actual recovery data |
| Optimization constraints | Incorporate repair capacity, processing time, and inventory limitations |
| Environmental analysis | Include carbon emissions and material-recovery measurements |
| Dashboard | Integrate live data feeds and decision feedback |
| Model monitoring | Track prediction quality and periodically retrain models |

### 15.5 Research and Practical Extensions

A natural extension is to develop a more integrated supply chain decision system in which delivery-risk information and reverse-logistics decisions are connected to operational planning.

For example, future versions could combine:

- Delivery-risk forecasting.
- Real-time logistics monitoring.
- Product-condition assessment.
- Recovery-pathway optimization.
- Economic and environmental scenario analysis.
- Feedback from actual operational decisions.

This would move the project from retrospective analysis and scenario evaluation toward a more comprehensive decision-intelligence framework.

### 15.6 Final Perspective

The project demonstrates how machine learning and mathematical optimization can address different but complementary supply chain challenges.

Its predictive component estimates the likelihood of late deliveries, while its optimization component evaluates alternative recovery allocations under modeled economic assumptions.

The most important future step is to validate these analytical results using operational data, realistic cost parameters, and measured business and environmental outcomes.

## 16. Conclusion and Project Contributions

### 16.1 Conclusion

The **AI-Driven Circular Supply Chain Decision Intelligence** project explores how machine learning and mathematical optimization can support more informed supply chain decisions.

The project addresses two complementary challenges:

- **Forward logistics:** Predicting potentially late deliveries using machine learning classification models and translating prediction probabilities into risk-based intervention priorities.
- **Reverse logistics:** Evaluating alternative recovery pathways for candidate items through optimization-based allocation and scenario analysis.

For forward logistics, Logistic Regression, Random Forest, and XGBoost were evaluated. The analysis highlights the importance of probability-threshold selection when dealing with imbalanced classification problems.

For reverse logistics, five recovery pathways—resale, repair, refurbishment, recycling, and disposal—were considered. Multiple scenarios were evaluated to understand the trade-offs between the modeled economic objective and allocation-based circular recovery.

A Streamlit dashboard brings together the analytical outputs and presents them through an interactive decision-support interface.

### 16.2 Key Project Contributions

The main contributions of the project are:

1. **Predictive delivery intelligence:** Developed a machine learning approach to identify orders with an increased likelihood of late delivery.
2. **Threshold-based prioritization:** Examined how probability thresholds influence the number of flagged orders and the detection of late deliveries.
3. **Risk-based decision support:** Organized delivery-risk predictions into categories to make model outputs easier to interpret.
4. **Circular recovery optimization:** Modeled the allocation of candidate items across five alternative recovery pathways.
5. **Scenario-based analysis:** Compared different recovery strategies to examine trade-offs between modeled economic value and circular recovery.
6. **Interactive visualization:** Integrated the analytical outputs into a Streamlit dashboard for accessible decision support.

### 16.3 Final Takeaway

The project demonstrates the complementary roles of predictive analytics and prescriptive optimization in supply chain management.

Machine learning helps estimate what might happen, while optimization helps evaluate what decisions could be made under specified constraints and assumptions.

By bringing these capabilities together, the project provides a foundation for a more integrated, data-driven approach to supply chain decision-making and circular resource recovery.

The results should be interpreted within the limitations of the historical dataset and modeled economic assumptions. Further validation using operational data and measured recovery outcomes would be necessary before real-world deployment.

## 17. Technology Stack

The project combines programming, machine learning, mathematical optimization, and interactive data visualization.

### 17.1 Core Technologies

| Technology / Component | Purpose |
|---|---|
| Python | Primary programming language for analytical development |
| Streamlit | Development of the interactive decision-support dashboard |
| Logistic Regression | Baseline classification model for late-delivery prediction |
| Random Forest | Ensemble learning model for delivery-risk classification |
| XGBoost | Gradient-boosting model for delivery-risk classification |
| Mathematical Optimization | Evaluation of candidate-item allocations across recovery pathways |
| CSV | Storage and exchange of dashboard input data |

### 17.2 Analytical Components

**Machine Learning**

The predictive analytics component evaluates classification models to estimate the likelihood of late deliveries. Model performance is examined using classification metrics and probability-threshold analysis.

**Optimization**

The reverse-logistics component evaluates alternative allocations across resale, repair, refurbishment, recycling, and disposal under modeled economic assumptions.

**Data Visualization**

The Streamlit dashboard presents predictive outputs, recovery allocations, and scenario comparisons through five analytical sections.

### 17.3 Implementation Details to Verify

The following implementation details should be confirmed from the source code before publishing the final technology list:

- Data manipulation and preprocessing libraries.
- Machine learning implementation libraries.
- Optimization modeling package and solver.
- Visualization and plotting libraries.
- Python version and package dependencies.

The final dependency list should match the project's actual environment configuration rather than assumed requirements.

## 18. Results Visualization and Dashboard Screenshots

This section presents the key analytical outputs and dashboard views generated by the project.

The visualizations are intended to make the predictive results, recovery allocations, and scenario trade-offs easier to understand.

### 18.1 Late-Delivery Prediction Analysis

The predictive analytics component can be presented through the following visualizations:

- **Class Distribution:** Distribution of late and non-late deliveries in the prepared dataset.
- **Model Performance Comparison:** Comparison of Logistic Regression, Random Forest, and XGBoost using classification metrics.
- **Precision-Recall Analysis:** Examination of the trade-off between identifying late deliveries and limiting false-positive alerts.
- **Threshold Analysis:** Comparison of model performance and flagged-order volume across different probability thresholds.
- **Delivery Risk Segmentation:** Comparison of actual late-delivery rates and average predicted risk across risk categories.

### 18.2 Circular Recovery Optimization

The optimization component can be presented through:

- **Recovery Allocation:** Distribution of candidate items across resale, repair, refurbishment, recycling, and disposal.
- **Scenario Comparison:** Comparison of modeled objective values across the five optimization scenarios.
- **Circular Recovery Comparison:** Comparison of allocation-based circular recovery rates.
- **Disposal Analysis:** Examination of how different scenario priorities influence the number of items assigned to disposal.

### 18.3 Interactive Streamlit Dashboard

The dashboard brings together the project's analytical outputs through five sections:

1. Executive Overview
2. Late Delivery Intelligence
3. Circular Recovery Optimization
4. Scenario Trade-offs
5. Decision Recommendations

Screenshots of these sections should be added below to demonstrate the dashboard's interface and analytical capabilities.

### 18.4 Dashboard Screenshots

*Screenshots will be added after capturing the actual application.*

### 18.5 Visualization Interpretation

The visualizations should be interpreted in conjunction with the underlying model metrics and optimization assumptions.

Predictive visualizations describe model performance on the evaluated data, while optimization visualizations describe allocations under the specified scenario assumptions.

They should not be interpreted as evidence of measured operational improvements or environmental impact.

## 19. References and Acknowledgements

### 19.1 Dataset Reference

**Brazilian E-Commerce Public Dataset by Olist**

The project uses the Brazilian E-Commerce Public Dataset by Olist, which provides e-commerce order, customer, seller, product, payment, review, and delivery-related information.

- Dataset: Brazilian E-Commerce Public Dataset by Olist
- Platform: Kaggle
- Link: https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce

The dataset is used for the forward-logistics analysis and provides the historical information required for delivery-related predictive modeling.

### 19.2 Tools and Technologies

The project uses Python-based analytical development and Streamlit for dashboard visualization. The final repository should document the exact software packages and optimization tools used in the implementation.

### 19.3 Acknowledgements

I acknowledge Olist for making the Brazilian e-commerce dataset publicly available for research and analytical exploration.

I also acknowledge the open-source Python ecosystem and the developers of the tools and libraries used in the project.

### 19.4 Research References

Research papers and external references relevant to supply chain analytics, delivery-risk prediction, reverse logistics, and circular economy modeling will be listed here after verifying the sources used during project development.

