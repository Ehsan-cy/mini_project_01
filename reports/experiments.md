# Experiment 1: Feature Scaling on KNN

| KNN Model | Accuracy | Fraud Precision | Fraud Recall | Fraud F1 |
|---|---:|---:|---:|---:|
| Without Scaling (`k=5`) | 0.9984 | 1.00 | 0.02 | 0.04 |
| With Scaling (`k=5`) | 0.9994 | 0.96 | 0.68 | 0.80 |

Without scaling, KNN detected 2 of 95 fraud cases; with scaling, it detected 65 of 95. KNN relies on distances, so large feature ranges can dominate unless features are scaled.

Decision Trees split on thresholds within individual features and are generally less sensitive to scaling.

---

# Experiment 2: KNN Hyperparameter Analysis

Each KNN model was fitted on `X_fit` and evaluated on `X_val`. The F1 scores use the default classification threshold of 0.5. The final test set was not used for this comparison.

| k | Train F1 | Validation F1 | F1 Gap | Validation Precision | Validation Recall |
|---:|---:|---:|---:|---:|---:|
| 1 | 1.0000 | 0.8828 | 0.1172 | 0.9275 | 0.8421 |
| 5 | 0.8587 | 0.8671 | -0.0085 | 0.9254 | 0.8158 |
| 20 | 0.8064 | 0.8194 | -0.0131 | 0.8676 | 0.7763 |

`k=1` reaches a perfect Train F1 but has a 0.1172 gap from Validation F1, indicating overfitting. `k=5` has a much smaller gap and was selected as the final KNN setting. Its validation Recall at threshold 0.5 is 0.8158; threshold 0.3 raises Recall to 0.8553 in Experiment 3.

---

# Experiment 3: Classification Thresholds

Thresholds were compared on the validation split for the three models.

## Logistic Regression

| Threshold | Precision | Recall | F1 |
|---:|---:|---:|---:|
| 0.3 | 0.8689 | 0.6974 | 0.7737 |
| 0.5 | 0.9123 | 0.6842 | 0.7820 |
| 0.7 | 0.9412 | 0.6316 | 0.7559 |

## KNN (`k=5`)

| Threshold | Precision | Recall | F1 |
|---:|---:|---:|---:|
| 0.3 | 0.8904 | 0.8553 | 0.8725 |
| 0.5 | 0.9254 | 0.8158 | 0.8671 |
| 0.7 | 0.9828 | 0.7500 | 0.8507 |

## Decision Tree

| Threshold | Precision | Recall | F1 |
|---:|---:|---:|---:|
| 0.3 | 0.7073 | 0.7632 | 0.7342 |
| 0.5 | 0.7073 | 0.7632 | 0.7342 |
| 0.7 | 0.7073 | 0.7632 | 0.7342 |

Because Recall is the priority, KNN with threshold 0.3 was selected among the tested model-threshold pairs. It has validation Recall 0.8553.

---

# Final Model Selection and Test Results

The final model is scaled KNN with `k=5` and threshold `0.3`. It was fitted on the training split and evaluated once on the held-out test split.

| Metric | Test result (fraud class) |
|---|---:|
| Precision | 0.91 |
| Recall | 0.76 |
| F1 | 0.83 |
| Support | 95 |

Confusion matrix, rows actual and columns predicted in order `[0, 1]`: `[[56644, 7], [23, 72]]`. Thus the test result contains 7 false positives and 23 false negatives. The validation Recall is higher than test Recall, illustrating why the held-out test result is the final generalization estimate.
