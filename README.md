# mini_project_01: Credit Card Fraud Detection

## 1. Problem Description

### Business Scenario
A payment provider needs to identify potentially fraudulent credit card transactions so they can be investigated or blocked.

### Objective
The objective is to classify each transaction as legitimate (`0`) or fraudulent (`1`). Since missing a fraudulent transaction can be costly, fraud-class Recall is an important evaluation metric.

### Dataset
This project uses the Credit Card Fraud Detection dataset from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).

The dataset file is not included in this repository because of its large size. Download `creditcard.csv` from Kaggle and place it in the `data` folder:

```text
mini_project_01/
├── data/
│   └── creditcard.csv
├── models/
├── reports/
└── src/
```

## 2. Data Analysis

### Dataset Statistics

- Original rows: **284,807**
- Columns: **31** (30 input features and the target column)
- Legitimate transactions (`Class = 0`): **284,315** (**99.8273%**)
- Fraudulent transactions (`Class = 1`): **492** (**0.1727%**)
- Duplicate rows removed during preparation: **1,081**
- Missing values: **None**

### Feature Information

The dataset contains `Time`, `Amount`, and anonymized features `V1` through `V28`. The target column is `Class`, where `0` represents a legitimate transaction and `1` represents fraud.

The dataset is highly imbalanced: fraudulent transactions make up only about **0.17%** of the original data.

## 3. Initial Hypothesis

Before training, I expected Logistic Regression to be a strong starting model because it is less likely to overfit than an unrestricted Decision Tree. I expected Recall to be especially important because failing to detect fraud can be costly. Precision and F1-score are also important for measuring false alarms and balancing Precision with Recall.

I expected a model predicting every transaction as legitimate to have high Accuracy but zero fraud Recall. I also expected scaling to affect KNN because it relies on distances, while Decision Tree would be less sensitive to scaling. An unrestricted Decision Tree could overfit by learning overly specific patterns.

### After Training Analysis

- **Was the initial hypothesis correct?**  
  Partly. KNN performed best in this evaluation, although Logistic Regression was expected to be a strong starting model.

- **Which model performed best?**  
  KNN performed best overall in the initial test-set comparison, with fraud Precision of **0.92**, Recall of **0.81**, and F1-score of **0.86**. It detected 79 of 98 fraud cases.

- **Which metric was most informative?**  
  Fraud-class Recall and F1-score were more informative than Accuracy. Accuracy was at least 0.999 for all models, largely because legitimate transactions make up most of the dataset.

- **How did class imbalance affect the results?**  
  The test set contained 56,864 legitimate transactions and only 98 fraud cases. This imbalance can make Accuracy look excellent even when a model misses some fraud cases.

- **What was the trade-off between False Positives and False Negatives?**  
  At the default threshold, KNN had 7 False Positives and 19 False Negatives. Logistic Regression had 13 False Positives and 36 False Negatives, while Decision Tree had 24 False Positives and 25 False Negatives.

## 4. Model Comparison

The models were evaluated using Accuracy, Precision, Recall, F1-score, and a confusion matrix. Fraud-class Precision, Recall, and F1-score are more informative than Accuracy for this imbalanced classification problem.

### Test Set Results

| Model | Accuracy | Fraud Precision | Fraud Recall | Fraud F1 |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.9991 | 0.83 | 0.63 | 0.72 |
| KNN (`k=5`) | 0.9995 | 0.92 | 0.81 | 0.86 |
| Decision Tree | 0.9991 | 0.75 | 0.74 | 0.75 |

### Confusion Matrices

Rows are actual classes and columns are predicted classes, in the order `[0, 1]`.

- **Logistic Regression:** `[[56851, 13], [36, 62]]`
- **KNN (`k=5`):** `[[56857, 7], [19, 79]]`
- **Decision Tree:** `[[56840, 24], [25, 73]]`

For KNN at the default threshold of 0.5, the confusion matrix shows 7 False Positives and 19 False Negatives.

### 5-Fold Stratified Cross-Validation

Stratified 5-fold cross-validation preserves the class proportions across folds. Each fold is used once for evaluation, and the reported values are the mean scores across the five folds.

| Model | Mean Precision | Mean Recall | Mean F1 |
|---|---:|---:|---:|
| Logistic Regression | 0.8702 | 0.6200 | 0.7232 |
| KNN | 0.9374 | 0.7744 | 0.8479 |
| Decision Tree | 0.7449 | 0.7724 | 0.7581 |

KNN achieved the highest mean Precision and F1-score in cross-validation.

## 5. Scaling Experiment

KNN was compared with and without feature scaling using `k=5` and the same train/test split.

| KNN Model | Accuracy | Fraud Precision | Fraud Recall | Fraud F1 |
|---|---:|---:|---:|---:|
| Without Scaling (`k=5`) | 0.9983 | 1.00 | 0.03 | 0.06 |
| With Scaling (`k=5`) | 0.9995 | 0.92 | 0.81 | 0.86 |

Without scaling, KNN detected only 3 of 98 fraud cases. With scaling, it detected 79 of 98 fraud cases.

KNN is sensitive to scaling because it uses distances to find neighboring samples. Features with larger numeric ranges can dominate those distances. Scaling puts features on comparable ranges.

Decision Trees are generally less sensitive to scaling because they split on thresholds within individual features. Scaling changes the threshold values but usually preserves the ordering of samples.

## 6. Hyperparameter Experiment

KNN was evaluated with different values of `k`.

| K | Fraud Precision | Fraud Recall | Fraud F1 |
|---:|---:|---:|---:|
| 1 | 0.8696 | 0.8163 | 0.8421 |
| 5 | 0.9186 | 0.8061 | 0.8587 |
| 20 | 0.8452 | 0.7245 | 0.7802 |

For `k=1`, training F1 was **1.0000** and test F1 was **0.8421**, suggesting overfitting. For `k=5`, training F1 was **0.8667** and test F1 was **0.8587**, showing a smaller gap and better generalization. For `k=20`, test F1 decreased to **0.7802**.

Among the tested values, `k=5` provided the best balance because it had the highest test F1 and Precision while keeping Recall close to the highest observed Recall.

## 7. Final Model Selection

The selected model is **KNN with `k=5` and a classification threshold of `0.3`**.

KNN achieved the strongest cross-validation results, with mean Precision of **0.9374**, mean Recall of **0.7744**, and mean F1-score of **0.8479**. At the default threshold of 0.5, it achieved test Precision of **0.9186**, Recall of **0.8061**, and F1-score of **0.8587**. Its training and test F1-scores for `k=5` were also close: **0.8667** and **0.8587**.

At threshold 0.3, KNN achieved Precision of **0.8646**, Recall of **0.8469**, and F1-score of **0.8557**. The lower threshold improves Recall, which means fewer fraudulent transactions are missed, but lowers Precision, which can create more False Positives.

This choice prioritizes detecting fraud while keeping the F1-score close to its value at threshold 0.5. Since the dataset is highly imbalanced, fraud-class metrics and the confusion matrix are more useful than Accuracy alone.

## 8. Running Instructions

### Project Structure

```text
mini_project_01/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   └── creditcard.csv
├── models/
│   └── model.pkl
├── reports/
│   └── experiments.md
└── src/
    ├── data_prep.py
    ├── train.py
    ├── predict.py
    ├── input.json
    └── output.json
```

### Installation

Install the required packages:

```bash
pip install -r requirements.txt
```

### Training

Download `creditcard.csv` from Kaggle and place it in `data/creditcard.csv`. From the project root, run:

```bash
python src/train.py
```

The trained model is saved as `models/model.pkl`.

### Prediction

Place a transaction in `src/input.json`. The JSON object must include all features required by the trained model. From the project root, run:

```bash
python src/predict.py
```

The prediction result is written to `src/output.json`.

## 9. Reflection

### Question 1: Why is Accuracy a misleading metric for this dataset?

The dataset contains far more legitimate transactions than fraudulent ones. A model can achieve very high Accuracy by predicting most transactions as legitimate while still missing many fraud cases. Fraud-class Precision, Recall, and F1-score provide a clearer view of its performance.

### Question 2: What is the trade-off between detecting more fraudulent transactions and generating more false alarms?

Lowering the classification threshold generally increases Recall, so fewer fraudulent transactions are missed. However, it can also lower Precision by flagging more legitimate transactions as fraud. This creates more False Positives that may need investigation.

### Question 3: If you had one additional week, what would you improve in your fraud detection system?

I would tune the classification threshold using a validation set and compare additional models and class-imbalance handling methods. I would also evaluate the operational cost of False Positives and False Negatives before deployment.
