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

I expected a model predicting every transaction as legitimate to have high Accuracy but low fraud Recall. I also expected scaling to affect KNN because it relies on distances, while Decision Tree would be less sensitive to scaling. An unrestricted Decision Tree could overfit by learning overly specific patterns.

### After Training Analysis

- **Was the initial hypothesis correct?**  
  Partly. KNN (`k=5`, threshold `0.3`) was selected because it achieved the strongest validation Recall among the compared model-threshold combinations.

- **Which model performed best?**  
  The final KNN model (`k=5`, threshold `0.3`) achieved test fraud Precision **0.91**, Recall **0.76**, and F1-score **0.83**. It detected 72 of 95 fraud cases.

- **Which metric was most informative?**  
  Fraud-class Recall and F1-score were more informative than Accuracy. Accuracy was at least 0.999 for all models, largely because legitimate transactions make up most of the dataset.

- **How did class imbalance affect the results?**  
  The test set contained 56,651 legitimate transactions and only 95 fraud cases. This imbalance can make Accuracy look excellent even when a model misses some fraud cases.

- **What was the trade-off between False Positives and False Negatives?**  
  For the final KNN (`k=5`, threshold `0.3`), there were 7 False Positives and 23 False Negatives. At the default threshold 0.5 in the initial model comparison, Logistic Regression had 10 False Positives and 40 False Negatives; KNN had 3 and 30; Decision Tree had 26 and 28.

## 4. Model Comparison

The models were evaluated using Accuracy, Precision, Recall, F1-score, and a confusion matrix. Fraud-class Precision, Recall, and F1-score are more informative than Accuracy for this imbalanced classification problem.

### Test Set Results

| Model | Accuracy | Fraud Precision | Fraud Recall | Fraud F1 |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.9991 | 0.85 | 0.58 | 0.69 |
| KNN (`k=5`) | 0.9994 | 0.96 | 0.68 | 0.80 |
| Decision Tree | 0.9990 | 0.72 | 0.71 | 0.71 |

### Confusion Matrices

Rows are actual classes and columns are predicted classes, in the order `[0, 1]`.

- **Logistic Regression:** `[[56641, 10], [40, 55]]`
- **KNN (`k=5`):** `[[56648, 3], [30, 65]]`
- **Decision Tree:** `[[56625, 26], [28, 67]]`

For KNN at the default threshold of 0.5, the confusion matrix shows 3 False Positives and 30 False Negatives.

### 5-Fold Stratified Cross-Validation

Stratified 5-fold cross-validation preserves the class proportions across folds. Each fold is used once for evaluation, and the reported values are the mean scores across the five folds.

| Model | Mean Precision | Mean Recall | Mean F1 |
|---|---:|---:|---:|
| Logistic Regression | 0.8633 | 0.6056 | 0.7096 |
| KNN | 0.9157 | 0.7646 | 0.8318 |
| Decision Tree | 0.7583 | 0.7431 | 0.7495 |

KNN achieved the highest mean Precision, Recall, and F1-score in this cross-validation comparison.

## 5. Scaling Experiment

KNN was compared with and without feature scaling using `k=5` and the same train/test split.

| KNN Model | Accuracy | Fraud Precision | Fraud Recall | Fraud F1 |
|---|---:|---:|---:|---:|
| Without Scaling (`k=5`) | 0.9984 | 1.00 | 0.02 | 0.04 |
| With Scaling (`k=5`) | 0.9994 | 0.96 | 0.68 | 0.80 |

Without scaling, KNN detected only 2 of 95 fraud cases. With scaling, it detected 65 of 95 fraud cases.

KNN is sensitive to scaling because it uses distances to find neighboring samples. Features with larger numeric ranges can dominate those distances. Scaling puts features on comparable ranges.

Decision Trees are generally less sensitive to scaling because they split on thresholds within individual features. Scaling changes the threshold values but usually preserves the ordering of samples.

## 6. Hyperparameter Experiment

KNN was trained on `X_fit` and compared on the separate validation split (`X_val`) for `k=1`, `5`, and `20`. The table reports F1 at the default prediction threshold of 0.5.

| k | Train F1 | Validation F1 | F1 Gap | Validation Precision | Validation Recall |
|---:|---:|---:|---:|---:|---:|
| 1 | 1.0000 | 0.8828 | 0.1172 | 0.9275 | 0.8421 |
| 5 | 0.8587 | 0.8671 | -0.0085 | 0.9254 | 0.8158 |
| 20 | 0.8064 | 0.8194 | -0.0131 | 0.8676 | 0.7763 |

`k=1` has a perfect training F1 but a 0.1172 train-validation gap, which is evidence of overfitting. `k=5` has a much smaller gap and was retained for the final model. Its validation Recall at threshold 0.5 is 0.8158; the later threshold experiment raises it to 0.8553 at threshold 0.3.

## 7. Final Model Selection

The selected model is **KNN with `k=5` and a classification threshold of `0.3`**.

KNN achieved the strongest mean cross-validation results: Precision **0.9157**, Recall **0.7646**, and F1 **0.8318**. At threshold 0.5, the initial KNN test comparison gave Precision **0.96**, Recall **0.68**, and F1 **0.80**.

On the validation split, KNN at threshold 0.3 achieved Precision **0.8904**, Recall **0.8553**, and F1 **0.8725**. On the untouched test set, the final model achieved Precision **0.91**, Recall **0.76**, and F1 **0.83**. The lower threshold improves Recall, which means fewer fraudulent transactions are missed, but lowers Precision, which can create more False Positives.

This choice prioritizes detecting fraud: on validation, lowering the threshold from 0.5 to 0.3 increased Recall from 0.8158 to 0.8553, while F1 changed from 0.8671 to 0.8725. Since the dataset is highly imbalanced, fraud-class metrics and the confusion matrix are more useful than Accuracy alone.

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
