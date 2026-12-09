# mini_project_01

## دیتاست

* The dataset file is not included in this repository because of its large size.
* بخاطر حجم زیاد فایل دیتاست ، لینک دانلود آن جداگانه قرار گرفته است.
* download link: [https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud]

* پس از دانلود، فایل `creditcard.csv` را داخل پوشهٔ `data` در ریشهٔ پروژه قرار دهید
* after downloading `creditcard.csv` , put it in `data` folder.

mini_project_01/
└── data/
    └── creditcard.csv

---
# Hypothesis

## Before Training 
1. **Logistic Regression** is a good starting model because it performs well on this dataset and is less likely to overfit than a Decision Tree. Choose the final model using fraud detection metrics.

2. **Recall** is important because missing fraud can be costly. Precision also matters to limit false alarms, so the **F1-score** helps balance both.

3. The model would have high accuracy because most transactions are legitimate, but it would miss every fraudulent transaction. Fraud recall would be **0%**.

4. **Yes.** KNN uses distances, so features with larger scales can dominate. Feature scaling usually improves its performance.

5. **Yes.** A Decision Tree can learn overly specific patterns, especially without a depth limit. Limiting its depth can reduce overfitting.


### After Training Analysis

- **Was the initial hypothesis correct?**  
  Partly. KNN performed best in this evaluation, although Logistic Regression was expected to be a strong starting model.

- **Which model performed best?**  
  KNN performed best overall for fraud detection, with **0.81 recall**, **0.92 precision**, and an **F1-score of 0.86** for fraud. It detected 79 of 98 fraud cases.

- **Which metric was most informative?**  
  Fraud-class **recall** and **F1-score** were more informative than accuracy. Accuracy was 0.999 or higher for all models, largely because legitimate transactions make up most of the dataset.

- **How did class imbalance affect the results?**  
  The dataset contained 56,864 legitimate transactions and only 98 fraud cases in the test set. This imbalance makes accuracy look excellent even when a model misses some fraud cases.

- **What was the trade-off between False Positives and False Negatives?**  
  KNN had 7 false positives and 19 false negatives. It caught the most fraud while producing the fewest false alarms among these models. Logistic Regression had 13 false positives and 36 false negatives, while Decision Tree had 24 false positives and 25 false negatives.
---