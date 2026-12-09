# Experiment 1 : 

### Effect of Feature Scaling on KNN

| KNN Model | Accuracy | Fraud Precision | Fraud Recall | Fraud F1 |
|---|---:|---:|---:|---:|
| Without Scaling (k=5) | 0.9983 | 1.00 | 0.03 | 0.06 |
| With Scaling (k=5) | 0.9995 | 0.92 | 0.81 | 0.86 |

The scaled KNN achieved a fraud precision of 0.92, recall of 0.81, and F1-score of 0.86.

**Why is KNN sensitive to scaling?**  
KNN uses distances to find the nearest samples. Features with larger numeric ranges can dominate the distance calculation, so scaling puts features on comparable ranges.

**Why is Decision Tree less sensitive to scaling?**  
A Decision Tree splits data using thresholds on individual features. Scaling changes the threshold values but usually preserves the order of samples, so the resulting splits are generally similar.

---

# Experiment 2 :

## Hyperparameter Analysis: KNN

| K | Fraud Precision | Fraud Recall | Fraud F1 | Train F1 |
|---:|---:|---:|---:|
| 1 | 0.8696 | 0.8163 | 0.8421 | 1.0000 |
| 5 | 0.9186 | 0.8061 | 0.8587 | 0.8667 |
| 20 | 0.8452 | 0.7245 | 0.7802 | 0.8169 |

**Did overfitting occur?**  
Yes, K=1 shows signs of overfitting: its training F1 is 1.0000, while its test F1 is 0.8421. The model performs perfectly on the training data but worse on unseen data. K=5 has a smaller train–test gap, suggesting better generalization.

**Which value provides the best balance?**  
K=5 provides the best balance. It has the highest test F1 (0.8587) and precision (0.9186), while its recall (0.8061) is close to K=1’s highest recall (0.8163).

---

# Experiment 3 :

## impact of classification threshhold

- **What happens to Recall when the threshold decreases?**  
  Recall generally increases because the model labels more transactions as fraud. For example, KNN recall rises from 0.7245 at threshold 0.7 to 0.8469 at 0.3. Decision Tree shows no change in these results.

- **What happens to Precision?**  
  Precision generally decreases as the threshold decreases, since more legitimate transactions may be flagged as fraud. For KNN, precision falls from 0.9595 at 0.7 to 0.8646 at 0.3.

- **Which threshold would you recommend for a fraud detection system?**  
  I recommend a threshold of **0.3 for KNN** if catching more fraud is the priority. It gives the highest recall (0.8469) and the highest F1-score (0.8557) among the tested KNN thresholds.

- **What trade-off does your chosen threshold create?**  
  At threshold 0.3, KNN catches more fraudulent transactions, but precision drops to 0.8646. This means more legitimate transactions may be incorrectly flagged, creating additional false positives for review.

--- Logistic Regression ---
| Threshold | Precision | Recall | F1 |             
|----------:|----------:|-------:|---:|
| 0.3 | 0.7312 | 0.6939 | 0.7120 |
| 0.5 | 0.8267 | 0.6327 | 0.7168 |
| 0.7 | 0.8310 | 0.6020 | 0.6982 |

--- KNN (k=5) ---
| Threshold | Precision | Recall | F1 |
|----------:|----------:|-------:|---:|
| 0.3 | 0.8646 | 0.8469 | 0.8557 |
| 0.5 | 0.9186 | 0.8061 | 0.8587 |
| 0.7 | 0.9595 | 0.7245 | 0.8256 |

--- Decision Tree ---
| Threshold | Precision | Recall | F1 |
|----------:|----------:|-------:|---:|
| 0.3 | 0.7526 | 0.7449 | 0.7487 |
| 0.5 | 0.7526 | 0.7449 | 0.7487 |
| 0.7 | 0.7526 | 0.7449 | 0.7487 |
---

## Final Model Selection

I selected **KNN with k=5** and a classification threshold of **0.3**.

KNN achieved the strongest cross-validation results, with mean precision **0.9374**, mean recall **0.7744**, and mean F1-score **0.8479**. It also performed best in the hyperparameter experiment: at k=5, its test precision was **0.9186**, recall was **0.8061**, and F1-score was **0.8587**. The gap between its training F1 (**0.8667**) and test F1 (**0.8587**) was small, suggesting good generalization.

I chose threshold **0.3** because fraud detection prioritizes catching fraudulent transactions. At this threshold, KNN recall increased to **0.8469** and F1 was **0.8557**. Precision decreased to **0.8646**, so more legitimate transactions may be flagged for review. At threshold 0.5, precision was higher (**0.9186**), but recall was lower (**0.8061**).

The dataset is highly imbalanced: legitimate transactions greatly outnumber fraud cases. Therefore, accuracy alone can be misleading; fraud-class precision, recall, F1, and the confusion matrix are more informative. The reported confusion matrix for KNN at threshold 0.5 was **[[56857, 7], [19, 79]]**, meaning 7 false positives and 19 false negatives. The threshold 0.3 results show the expected trade-off: fewer missed fraud cases (higher recall) at the cost of more false positives (lower precision).

Overall, KNN with k=5 and threshold 0.3 is appropriate when missing fraud is more costly than reviewing additional false alarms. If reducing false positives is the higher priority, threshold 0.5 may be preferable.


