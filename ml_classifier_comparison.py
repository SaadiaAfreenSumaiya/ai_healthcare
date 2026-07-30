# -*- coding: utf-8 -*-
"""ML_Classifier_Comparison.ipynb


# Commented out IPython magic to ensure Python compatibility.
# Imports
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    confusion_matrix, roc_curve, auc
)

sns.set_style("whitegrid")
# %matplotlib inline

# Load the dataset (returned as a scikit-learn Bunch object)
data = load_breast_cancer()

# Convert the Bunch object into a Pandas DataFrame with correct feature names
df = pd.DataFrame(data.data, columns=data.feature_names)
df['target'] = data.target  # 0 = malignant, 1 = benign

print("Dataset shape:", df.shape)
print("Target classes:", dict(zip(data.target_names, range(len(data.target_names)))))
df.head()

# Preprocessing: check for missing values
# (This dataset is clean, but the check must be performed and shown explicitly)
missing_counts = df.isnull().sum()
print("Missing values per column:")
print(missing_counts)
print("\nTotal missing values in the dataset:", missing_counts.sum())

# Separate features (X) and target (y)
X = df.drop(columns=['target'])
y = df['target']

# Feature Scaling using StandardScaler (zero mean, unit variance)
scaler = StandardScaler()
X_scaled_array = scaler.fit_transform(X)
X_scaled = pd.DataFrame(X_scaled_array, columns=X.columns)

print("Before scaling (sample):")
print(X.iloc[:2, :3])
print("\nAfter scaling (sample):")
print(X_scaled.iloc[:2, :3])

"""## Model Training and Evaluation"""

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# Initialize models
log_reg_clf = LogisticRegression(random_state=42)
rf_clf = RandomForestClassifier(random_state=42)
svm_clf = SVC(probability=True, random_state=42)

# Train models
log_reg_clf.fit(X_train, y_train)
rf_clf.fit(X_train, y_train)
svm_clf.fit(X_train, y_train)

# Make predictions
y_pred_log = log_reg_clf.predict(X_test)
y_pred_rf = rf_clf.predict(X_test)
y_pred_svm = svm_clf.predict(X_test)

# Calculate evaluation metrics

# Logistic Regression
acc_log = accuracy_score(y_test, y_pred_log)
prec_log = precision_score(y_test, y_pred_log)
rec_log = recall_score(y_test, y_pred_log)

# Random Forest
acc_rf = accuracy_score(y_test, y_pred_rf)
prec_rf = precision_score(y_test, y_pred_rf)
rec_rf = recall_score(y_test, y_pred_rf)

# SVM
acc_svm = accuracy_score(y_test, y_pred_svm)
prec_svm = precision_score(y_test, y_pred_svm)
rec_svm = recall_score(y_test, y_pred_svm)

# Store results in a DataFrame
results = pd.DataFrame({
    'Model': ['Logistic Regression', 'Random Forest', 'SVM'],
    'Accuracy': [acc_log, acc_rf, acc_svm],
    'Precision': [prec_log, prec_rf, prec_svm],
    'Recall': [rec_log, rec_rf, rec_svm]
})

print("Model Evaluation Results:")
display(results)

# Correlation Matrix: find the top 5 features most correlated with the target
corr_matrix = df.corr()
top_5_corr = corr_matrix['target'].abs().sort_values(ascending=False)[1:6]

print("Top 5 features most correlated with the target variable:")
print(top_5_corr)

plt.figure(figsize=(8, 6))
sns.heatmap(
    df[top_5_corr.index.tolist() + ['target']].corr(),
    annot=True, cmap='coolwarm', fmt=".2f"
)
plt.title("Correlation Heatmap - Top 5 Features vs Target")
plt.tight_layout()
plt.show()

# Model Comparison: bar chart of Accuracy, Precision, and Recall
results_melted = results.melt(id_vars='Model', var_name='Metric', value_name='Score')

plt.figure(figsize=(9, 6))
sns.barplot(data=results_melted, x='Model', y='Score', hue='Metric')
plt.title("Model Comparison: Accuracy, Precision, Recall")
plt.ylim(0, 1)
plt.ylabel("Score")
plt.legend(title='Metric', loc='lower right')
plt.tight_layout()
plt.show()

# Confusion Matrix heatmap for the best-performing model
best_idx = results['Accuracy'].idxmax()
best_model_name = results.loc[best_idx, 'Model']
print("Best performing model (by Accuracy):", best_model_name)

preds_map = {
    "Logistic Regression": y_pred_log,
    "Random Forest": y_pred_rf,
    "SVM": y_pred_svm
}
best_preds = preds_map[best_model_name]

cm = confusion_matrix(y_test, best_preds)
plt.figure(figsize=(6, 5))
sns.heatmap(
    cm, annot=True, fmt='d', cmap='Blues',
    xticklabels=['Malignant', 'Benign'],
    yticklabels=['Malignant', 'Benign']
)
plt.title(f"Confusion Matrix - {best_model_name}")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()

# ROC Curve for the Random Forest model
y_prob_rf = rf_clf.predict_proba(X_test)[:, 1]
fpr, tpr, thresholds = roc_curve(y_test, y_prob_rf)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(7, 6))
plt.plot(fpr, tpr, color='darkorange', label=f"Random Forest (AUC = {roc_auc:.3f})")
plt.plot([0, 1], [0, 1], linestyle='--', color='gray', label="Random Guess")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend(loc='lower right')
plt.tight_layout()
plt.show()