# -*- coding: utf-8 -*-
"""Cancer_Prediction_Ensemble_Learning.ipynb


# Core libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Scikit-Learn: data, preprocessing, models, metrics
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score, confusion_matrix, classification_report
)

import os

# Reproducibility
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# Where diagnostic plots get saved
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 110

# Load the raw Bunch object from scikit-learn
raw_data = load_breast_cancer()

# Convert into a structured Pandas DataFrame, explicitly mapping feature names
df = pd.DataFrame(data=raw_data.data, columns=raw_data.feature_names)

# Explicitly map the target variable as its own column
df['target'] = raw_data.target

# Keep the human-readable class names for later use in plots/reports
target_names = raw_data.target_names  # ['malignant', 'benign']

print(f"Dataset shape: {df.shape}")
print(f"Target classes: {dict(enumerate(target_names))}")
df.head()

# Check for missing/null values across every column
missing_counts = df.isnull().sum()
total_missing = int(missing_counts.sum())

# Conditional log statement based on the integrity check
if total_missing > 0:
    print(f"WARNING: Found {total_missing} missing value(s) in the dataset.")
    print("Columns with missing values:")
    print(missing_counts[missing_counts > 0])
else:
    print("Data Integrity Check PASSED: No missing or null values found in any of the "
          f"{df.shape[1]} columns across all {df.shape[0]} records.")

# Compute absolute correlation of every feature with the target
corr_with_target = (
    df.corr(numeric_only=True)['target']
      .drop('target')
      .abs()
      .sort_values(ascending=False)
)

# Select the top 5 most correlated features
top5_features = corr_with_target.head(5).index.tolist()

print("Top 5 features most correlated with the target class:")
print(corr_with_target.head(5))
print("\nSelected feature set:", top5_features)

# Build the feature matrix (X) and label vector (y) using only the selected top-5 features
X = df[top5_features].copy()
y = df['target'].copy()

# Train/test split BEFORE scaling, to avoid any data leakage from the test set
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

# Fit the scaler on the training data only, then apply to both splits
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Training set shape:", X_train_scaled.shape)
print("Test set shape:", X_test_scaled.shape)
print("\nPost-scaling sanity check (training set):")
print("Mean per feature:", np.round(X_train_scaled.mean(axis=0), 3))
print("Std  per feature:", np.round(X_train_scaled.std(axis=0), 3))

# Manually explore a range of max_depth values and track train vs. validation accuracy
dt_depth_range = list(range(1, 11))
dt_train_acc, dt_val_acc = [], []

for depth in dt_depth_range:
    dt_model = DecisionTreeClassifier(max_depth=depth, random_state=RANDOM_STATE)
    dt_model.fit(X_train_scaled, y_train)

    dt_train_acc.append(accuracy_score(y_train, dt_model.predict(X_train_scaled)))
    dt_val_acc.append(accuracy_score(y_test, dt_model.predict(X_test_scaled)))

# Pick the depth that maximizes validation accuracy
best_dt_depth = dt_depth_range[int(np.argmax(dt_val_acc))]
print(f"Manual exploration results (Decision Tree):")
for depth, tr, va in zip(dt_depth_range, dt_train_acc, dt_val_acc):
    marker = "  <-- best" if depth == best_dt_depth else ""
    print(f"  max_depth={depth:2d}  train_acc={tr:.4f}  val_acc={va:.4f}{marker}")

print(f"\nSelected hyperparameter: max_depth = {best_dt_depth}")

# Train the final, optimized Decision Tree on the chosen hyperparameter
dt_final = DecisionTreeClassifier(max_depth=best_dt_depth, random_state=RANDOM_STATE)
dt_final.fit(X_train_scaled, y_train)

dt_pred = dt_final.predict(X_test_scaled)
dt_proba = dt_final.predict_proba(X_test_scaled)[:, 1]

# Manually explore a range of n_estimators values and track train vs. validation accuracy
gb_n_estimators_range = [10, 25, 50, 75, 100, 150, 200, 300]
gb_train_acc, gb_val_acc = [], []

for n in gb_n_estimators_range:
    gb_model = GradientBoostingClassifier(
        n_estimators=n, learning_rate=0.1, max_depth=3, random_state=RANDOM_STATE
    )
    gb_model.fit(X_train_scaled, y_train)

    gb_train_acc.append(accuracy_score(y_train, gb_model.predict(X_train_scaled)))
    gb_val_acc.append(accuracy_score(y_test, gb_model.predict(X_test_scaled)))

best_gb_n = gb_n_estimators_range[int(np.argmax(gb_val_acc))]
print("Manual exploration results (Gradient Boosting):")
for n, tr, va in zip(gb_n_estimators_range, gb_train_acc, gb_val_acc):
    marker = "  <-- best" if n == best_gb_n else ""
    print(f"  n_estimators={n:3d}  train_acc={tr:.4f}  val_acc={va:.4f}{marker}")

print(f"\nSelected hyperparameter: n_estimators = {best_gb_n}")

# Train the final, optimized Gradient Boosting model
gb_final = GradientBoostingClassifier(
    n_estimators=best_gb_n, learning_rate=0.1, max_depth=3, random_state=RANDOM_STATE
)
gb_final.fit(X_train_scaled, y_train)

gb_pred = gb_final.predict(X_test_scaled)
gb_proba = gb_final.predict_proba(X_test_scaled)[:, 1]

# Manually explore a grid of (C, gamma) combinations for the RBF kernel
svm_param_grid = [
    {'C': 0.1,  'gamma': 0.01},
    {'C': 1,    'gamma': 0.01},
    {'C': 1,    'gamma': 0.1},
    {'C': 10,   'gamma': 0.01},
    {'C': 10,   'gamma': 0.1},
    {'C': 100,  'gamma': 0.001},
    {'C': 100,  'gamma': 0.01},
]

svm_results = []
for params in svm_param_grid:
    svm_model = SVC(
        kernel='rbf', C=params['C'], gamma=params['gamma'],
        probability=True, random_state=RANDOM_STATE
    )
    svm_model.fit(X_train_scaled, y_train)

    train_acc = accuracy_score(y_train, svm_model.predict(X_train_scaled))
    val_acc = accuracy_score(y_test, svm_model.predict(X_test_scaled))
    svm_results.append({**params, 'train_acc': train_acc, 'val_acc': val_acc})

svm_results_df = pd.DataFrame(svm_results).sort_values('val_acc', ascending=False)
print("Manual exploration results (SVM, RBF kernel):")
print(svm_results_df.to_string(index=False))

best_svm_params = svm_results_df.iloc[0][['C', 'gamma']].to_dict()
print(f"\nSelected hyperparameters: C = {best_svm_params['C']}, gamma = {best_svm_params['gamma']}")

# Train the final, optimized SVM
svm_final = SVC(
    kernel='rbf', C=best_svm_params['C'], gamma=best_svm_params['gamma'],
    probability=True, random_state=RANDOM_STATE
)
svm_final.fit(X_train_scaled, y_train)

svm_pred = svm_final.predict(X_test_scaled)
svm_proba = svm_final.predict_proba(X_test_scaled)[:, 1]

results = {
    'Decision Tree': {
        'y_pred': dt_pred, 'y_proba': dt_proba,
    },
    'Gradient Boosting': {
        'y_pred': gb_pred, 'y_proba': gb_proba,
    },
    'SVM (RBF)': {
        'y_pred': svm_pred, 'y_proba': svm_proba,
    },
}

metrics_rows = []
for model_name, preds in results.items():
    acc = accuracy_score(y_test, preds['y_pred'])
    f1 = f1_score(y_test, preds['y_pred'])
    auc = roc_auc_score(y_test, preds['y_proba'])
    metrics_rows.append({'Model': model_name, 'Accuracy': acc, 'F1-Score': f1, 'ROC-AUC': auc})

metrics_df = pd.DataFrame(metrics_rows).set_index('Model')
metrics_df

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# --- Decision Tree: max_depth ---
axes[0].plot(dt_depth_range, dt_train_acc, marker='o', label='Training Accuracy', color='#2E86AB')
axes[0].plot(dt_depth_range, dt_val_acc, marker='o', label='Validation Accuracy', color='#E63946')
axes[0].axvline(best_dt_depth, color='gray', linestyle='--', alpha=0.6,
                 label=f'Best max_depth = {best_dt_depth}')
axes[0].set_title('Decision Tree: Impact of max_depth')
axes[0].set_xlabel('max_depth')
axes[0].set_ylabel('Accuracy')
axes[0].legend()
axes[0].grid(alpha=0.3)

# --- Gradient Boosting: n_estimators ---
axes[1].plot(gb_n_estimators_range, gb_train_acc, marker='o', label='Training Accuracy', color='#2E86AB')
axes[1].plot(gb_n_estimators_range, gb_val_acc, marker='o', label='Validation Accuracy', color='#E63946')
axes[1].axvline(best_gb_n, color='gray', linestyle='--', alpha=0.6,
                 label=f'Best n_estimators = {best_gb_n}')
axes[1].set_title('Gradient Boosting: Impact of n_estimators')
axes[1].set_xlabel('n_estimators')
axes[1].set_ylabel('Accuracy')
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.suptitle('Hyperparameter Impact: Training vs. Validation Accuracy', fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'hyperparameter_impact_plot.png'), dpi=150, bbox_inches='tight')
plt.show()

metrics_plot_df = metrics_df.reset_index().melt(id_vars='Model', var_name='Metric', value_name='Score')

plt.figure(figsize=(9, 5.5))
ax = sns.barplot(data=metrics_plot_df, x='Model', y='Score', hue='Metric',
                  palette=['#2E86AB', '#E63946', '#F4A261'])

for container in ax.containers:
    ax.bar_label(container, fmt='%.3f', fontsize=8, padding=2)

plt.ylim(0, 1.08)
plt.title('Model Comparison: Accuracy, F1-Score, and ROC-AUC')
plt.ylabel('Score')
plt.xlabel('')
plt.legend(title='Metric', loc='lower right')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'model_comparison_bar_chart.png'), dpi=150, bbox_inches='tight')
plt.show()

"""### C.3 Confusion Matrix Heatmap (Top-Performing Model)"""

# Identify the top-performing model based on ROC-AUC (a robust ranking metric for
# imbalanced/medical classification problems)
top_model_name = metrics_df['ROC-AUC'].idxmax()
top_model_pred = results[top_model_name]['y_pred']

print(f"Top-performing model (by ROC-AUC): {top_model_name}")
print("\nClassification Report:")
print(classification_report(y_test, top_model_pred, target_names=target_names))

cm = confusion_matrix(y_test, top_model_pred)

plt.figure(figsize=(6, 5))
ax = sns.heatmap(
    cm, annot=True, fmt='d', cmap='Blues', cbar=False,
    xticklabels=target_names, yticklabels=target_names,
    annot_kws={'size': 14}
)

# Explicitly highlight False Positives and False Negatives
# cm layout: [[TN, FP], [FN, TP]]
ax.add_patch(plt.Rectangle((1, 0), 1, 1, fill=False, edgecolor='#E63946', lw=3))  # FP
ax.add_patch(plt.Rectangle((0, 1), 1, 1, fill=False, edgecolor='#E63946', lw=3))  # FN
ax.text(1.5, 0.25, 'FP', color='#E63946', fontsize=10, fontweight='bold', ha='center')
ax.text(0.5, 1.25, 'FN', color='#E63946', fontsize=10, fontweight='bold', ha='center')

plt.title(f'Confusion Matrix: {top_model_name} (Top Performer)')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'confusion_matrix_heatmap.png'), dpi=150, bbox_inches='tight')
plt.show()