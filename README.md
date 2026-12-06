Predicts which employees are likely to leave, using the IBM HR Analytics Employee Attrition dataset (1,470 employees, ~16% attrition).

Approach: engineered features (income per year worked, tenure-to-age ratio, combined satisfaction score), percentile capping of outliers, one-hot encoding, SMOTE applied to the training split only, and a soft-voting ensemble of Logistic Regression, Random Forest and Gradient Boosting. Models are compared on an untouched, imbalanced test set.

Results (test set): recall [x], precision [x], PR-AUC [x], ROC-AUC [x] on the attrition class. Baseline (always predict "stays"): [x] accuracy.

Explainability: SHAP values show the drivers behind each prediction. Top features: [fill from the corrected run, likely overtime, income, age, satisfaction].
