# Healthcare Fraud Detection Using Federated Learning and Concept Drift Adaptation

**MSc Data Analytics Research Thesis | National College of Ireland | 2026**

## Project Overview

This research investigates the effectiveness of centralised, local-only, federated, and drift-aware federated learning approaches for detecting potentially fraudulent healthcare providers using historical insurance claims data.

The project addresses three major challenges in healthcare fraud detection: data-sharing restrictions, class imbalance, and evolving fraud patterns.

Using a public healthcare insurance dataset containing 5,410 providers, the study develops a comparative machine learning framework incorporating provider-level feature engineering, distributed learning, drift detection, adaptive model training, and statistical performance evaluation.

## Research Problem

Traditional healthcare fraud detection models rely on centralised access to sensitive information and often assume that fraud patterns remain consistent over time.

This research evaluates whether federated learning can support collaborative model training without exchanging raw records during federated training and whether drift-aware adaptation can improve model resilience when data distributions change.

## Research Objectives

- Develop a provider-level healthcare fraud detection framework with provider overlap checks.
- Engineer and select informative features from healthcare insurance claims.
- Compare centralised, local-only, and federated learning approaches.
- Implement Federated Averaging (FedAvg) from first principles.
- Simulate heterogeneous, non-IID federated client populations.
- Detect simulated distribution shifts using the Population Stability Index (PSI).
- Develop an adaptive learning-rate mechanism for drift recovery.
- Evaluate predictive performance using fraud-appropriate metrics and bootstrap confidence intervals.
- Assess the practical value of risk-based healthcare fraud investigation.

## Technologies and Tools

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Imbalanced Learning | Imbalanced-learn, SMOTE |
| Distributed Learning | Custom FedAvg implementation |
| Drift Detection | Population Stability Index |
| Statistical Analysis | Mann–Whitney U Test, Mutual Information, Spearman Correlation, Bootstrap Resampling |
| Data Visualisation | Matplotlib, Seaborn |
| Development Environment | Jupyter Notebook, Visual Studio Code |
| Version Control | Git, GitHub |

## Dataset

The project uses the publicly available Healthcare Provider Fraud Detection Analysis dataset, containing historical US Medicare-style insurance claims.

Dataset source: https://www.kaggle.com/datasets/rohitrox/healthcare-provider-fraud-detection-analysis

Four source datasets were integrated:

- Beneficiary information
- Inpatient insurance claims
- Outpatient insurance claims
- Provider-level PotentialFraud labels

### Dataset Summary

| Attribute | Value |
|---|---:|
| Total healthcare providers | 5,410 |
| Potentially fraudulent providers | 506 |
| Positive-class prevalence | 9.35% |
| Training providers | 4,328 |
| Testing providers | 1,082 |
| Engineered candidate features | 26 |
| Selected features | 13 |
| Simulated federated clients | 5 |

The classification target is defined at the provider level rather than the individual claim level.

## Research Methodology

### 1. Data Preparation and Feature Engineering

The raw healthcare datasets were cleaned, merged, and aggregated into a unified provider-level dataset.

Engineered features represent reimbursement amounts, claim frequency, patient characteristics, geographical coverage, diagnosis diversity, and claim duration.

Statistical significance testing, mutual information, and correlation-based feature selection were used to reduce 26 candidate features to 13 selected features.

A stratified 80/20 provider-level train-test split was used, with checks to prevent the same provider from appearing in both partitions.

### 2. Class Imbalance Evaluation

Four strategies were compared:

- Original class distribution
- Balanced class weighting
- SMOTE oversampling
- Random undersampling

The original class distribution achieved the strongest cross-validated AUPRC and F1-score among the tested strategies and was retained for final modelling.

### 3. Comparative Machine Learning Framework

Four Logistic Regression-based learning approaches were implemented:

**Centralised Learning**

A baseline model trained using the complete training dataset.

**Local-Only Learning**

Five independently trained models whose predicted probabilities are combined during evaluation.

**Federated Learning**

A custom FedAvg implementation that aggregates locally trained model parameters across five simulated non-IID clients.

**Drift-Aware Federated Learning**

An adaptive federated learning approach incorporating PSI-based drift detection and temporary learning-rate adjustments at affected clients.

### 4. Drift Detection and Adaptation

A controlled distribution shift was introduced at two of the five simulated federated sites.

The Population Stability Index was used to monitor changes in predicted fraud-risk distributions.

When drift exceeded the defined threshold, the affected sites temporarily increased their learning rate to improve model recovery.

### 5. Statistical Evaluation

Model performance was evaluated using:

- Area Under the Precision-Recall Curve (AUPRC)
- Precision
- Recall
- F1-score
- Matthews Correlation Coefficient (MCC)
- False Positive Rate
- Precision@K and Recall@K
- Bootstrap confidence intervals

These metrics were selected to provide meaningful evaluation for imbalanced fraud classification.

## Experimental Configuration

| Parameter | Value |
|---|---:|
| Random seed | 42 |
| Federated clients | 5 |
| Dirichlet concentration | 3.0 |
| Train-test split | 80:20 |
| Logistic Regression C | 100 |
| Feature scaling | RobustScaler |
| Federated training rounds | 150 |
| Local epochs per round | 5 |
| Base learning rate | 0.5 |
| PSI threshold | 0.20 |
| Adaptive learning-rate multiplier | 2.0 |
| Adaptation duration | 10 rounds |
| Bootstrap resamples | 2,000 |

## Experimental Results

### Original Test Dataset

Results at the default classification threshold of 0.50:

| Learning Approach | Precision | Recall | F1 | AUPRC | MCC |
|---|---:|---:|---:|---:|---:|
| Centralised | 0.811 | 0.594 | 0.686 | 0.787 | 0.668 |
| Local-Only | 0.797 | 0.545 | 0.647 | 0.784 | 0.631 |
| Federated Learning | 0.806 | 0.535 | 0.643 | 0.774 | 0.629 |

### Drift Recovery Performance

| Metric | Standard Federated | Drift-Aware Federated |
|---|---:|---:|
| Worst-case AUPRC | 0.441 | 0.563 |
| Mean recovery AUPRC | 0.691 | 0.713 |
| Final recovery AUPRC | 0.733 | 0.736 |

The drift-aware approach improved worst-case AUPRC by 12.2 percentage points during the simulated recovery period.

Both approaches converged to similar final performance, indicating that drift adaptation primarily improves short-term resilience and recovery.

### Statistical Validation

Bootstrap analysis demonstrated that centralised learning achieved significantly higher AUPRC than standard federated learning under the evaluated conditions.

The difference between federated and local-only learning was not statistically significant. Centralised and local-only learning were also not statistically distinguishable in this comparison.

## Risk-Based Fraud Investigation

The centralised model demonstrated practical potential for prioritising healthcare provider investigations.

| Top-K Providers Reviewed | Positive Labels Captured | Precision@K |
|---|---:|---:|
| 10 | 10 of 101 | 100% |
| 25 | 23 of 101 | 92% |
| 50 | 44 of 101 | 88% |
| 100 | 73 of 101 | 73% |
| 200 | 91 of 101 | 45.5% |

Reviewing the top 200 highest-risk providers, representing approximately 18.5% of the test population, captured 90.1% of providers carrying positive fraud labels.

This demonstrates the potential value of machine learning for prioritising limited investigation resources.

## Key Research Contributions

- Provider-level feature engineering from multiple healthcare claims datasets.
- Controlled comparison of four machine learning training paradigms.
- Custom implementation of Federated Averaging.
- Simulation of heterogeneous federated client populations.
- PSI-based drift detection and adaptive learning-rate recovery.
- Statistical comparison using bootstrap confidence intervals.
- Risk-ranking evaluation for healthcare fraud investigation.
- Critical assessment of distributed learning trade-offs and limitations.

## Business Value

This research explores potential applications in healthcare insurance analytics, fraud risk assessment, audit prioritisation, and distributed machine learning.

The proposed approach could support investigators by ranking potentially suspicious healthcare providers and evaluating how predictive models respond to changing data conditions.

The framework is designed as a research-oriented decision-support approach, not as an automated system for determining fraudulent conduct.

## Limitations

- Uses a public, secondary, de-identified research dataset.
- Federated client boundaries and distribution shifts were simulated.
- Fraud labels are available at provider level, not claim level.
- Experiments were conducted using one fixed random seed.
- Federated preprocessing used a centrally fitted feature scaler.
- FedAvg does not independently guarantee formal privacy protection.
- Drift adaptation was evaluated under a limited simulated scenario.
- Formal fairness and subgroup-bias analysis was outside the evaluated scope.

## Future Research

- Validation using real multi-institution healthcare datasets.
- Differential privacy and secure aggregation.
- Evaluation across multiple random seeds and drift scenarios.
- Detection of naturally occurring concept drift.
- Expanded model explainability for fraud investigators.
- Fairness and subgroup-bias assessment.
- Evaluation of alternative federated learning algorithms.

## Conclusion

This research demonstrates the feasibility of provider-level healthcare fraud detection using centralised and federated machine learning approaches while examining the trade-off between predictive performance and decentralised training.

The experimental results highlight the importance of realistic evaluation, class imbalance management, statistical validation, and adaptive model recovery under changing data distributions.

## Author

**Ruchita Raut**

MSc in Data Analytics  
School of Computing  
National College of Ireland  
Dublin, Ireland

**Academic Supervisor:** Ahmed Makki

**Research Year:** 2026

## Disclaimer

This project was developed for academic research and educational purposes. Its results should not be interpreted as confirmed evidence of fraud, a formal privacy guarantee, or validation of a production-ready healthcare fraud detection system.