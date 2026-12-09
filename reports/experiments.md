# Experiment 1: Feature Scaling on KNN

| KNN Model | Accuracy | Fraud Precision | Fraud Recall | Fraud F1 |
|---|---:|---:|---:|---:|
| Without Scaling (`k=5`) | 0.9984 | 1.00 | 0.02 | 0.04 |
| With Scaling (`k=5`) | 0.9994 | 0.96 | 0.68 | 0.80 |

Without scaling, KNN detected 2 of 95 fraud cases; with scaling, it detected 65 of 95. KNN relies on distances, so large feature ranges can dominate unless features are scaled.

Decision Trees split on thresholds within individual features and are generally less sensitive to scaling.

---

# Experiment 2: KNN Hyperparameter Analysis

The table reports mean scores from 5-fold stratified cross-validation on the training set.

| k | Mean Precision | Mean Recall | Mean F1 |
|---:|---:|---:|---:|
| 1 | 0.8882 | 0.7910 | 0.8359 |
| 5 | 0.9157 | 0.7646 | 0.8318 |
| 20 | 0.8533 | 0.7514 | 0.7974 |

`k=1` has the highest mean Recall, while `k=5` was retained as the final setting to avoid the overfitting risk associated with `k=1`. The current output does not include training F1, so it does not quantify the train-validation gap.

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
