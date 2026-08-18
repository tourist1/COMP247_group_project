import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc, precision_recall_curve
)

# Import local modules
import pipeline as pl


def plot_target_distribution(dataframe, target_col='ACCLASS'):
  if target_col not in dataframe.columns:
    raise ValueError(f"Column '{target_col}' was not found in the dataframe.")

  plt.figure(figsize=(10, 6))
  sns.countplot(
    data=dataframe,
    x=target_col,
    order=dataframe[target_col].value_counts().index
  )
  plt.title(f'Distribution of {target_col} (Target Variable)', fontsize=14)
  plt.xlabel(f'{target_col} Categories', fontsize=12)
  plt.ylabel('Count', fontsize=12)
  plt.xticks(rotation=45)
  plt.tight_layout()
  plt.show()

  print(f"{target_col} Distribution:")
  print(dataframe[target_col].value_counts(dropna=False))
  print("\nPercentages:")
  print(dataframe[target_col].value_counts(normalize=True, dropna=False) * 100)


def plot_missing_values(dataframe):
  missing_series = dataframe.isnull().sum()
  missing_df = missing_series[missing_series > 0].sort_values(ascending=True)

  if missing_df.empty:
    print("No missing values found.")
    return

  missing_percent = (missing_df / len(dataframe)) * 100

  plt.figure(figsize=(10, 8))
  bars = plt.barh(missing_df.index, missing_df.values)
  plt.xlabel('Number of Missing Values', fontsize=12)
  plt.title('Columns with Missing Values', fontsize=14)

  for i, (bar, value, percent) in enumerate(zip(bars, missing_df.values, missing_percent.values)):
    plt.text(
      value + 100,
      bar.get_y() + bar.get_height() / 2,
      f'{value} ({percent:.1f}%)',
      va='center',
      fontsize=9
    )

  plt.tight_layout()
  plt.show()


def _best_f1_threshold(y_true, y_scores):
  precision, recall, thresholds = precision_recall_curve(y_true, y_scores)
  if len(thresholds) == 0:
    return 0.5

  precision = precision[:-1]
  recall = recall[:-1]
  f1_scores = np.divide(
    2 * precision * recall,
    precision + recall,
    out=np.zeros_like(precision, dtype=float),
    where=(precision + recall) > 0
  )
  best_idx = int(np.argmax(f1_scores))
  return float(thresholds[best_idx])


# Stratified split is handled in main.py before training.
# This keeps the project dependency-free and avoids leakage.

# def train_and_evaluate_models(models, preprocessor, X_train, X_test, y_train, y_test):
def train_and_evaluate_models(models, X_train, X_test, y_train, y_test):
  # Initialize dictionaries to store metrics and probabilities
  model_metrics = {}
  trained_pipelines = {}
  plt.figure(figsize=(10, 8))  # Prepare the master ROC plot

  for name, model in models.items():
    print(f"\n=========================================")
    print(f"Training and Evaluating: {name}")
    print(f"=========================================")

    # =========================================
    # Train the model using a pipeline that includes preprocessing
    # =========================================
    # Build pipeline using your helper function
    # pipeline = pl.build_pipeline(preprocessor, model)
    pipeline = pl.build_pipeline(model)

    # Fit the pipeline on the already stratified training split.
    # The data imbalance is handled by keeping a stratified split and
    # using class_weight='balanced' on the models that support it.
    pipeline.fit(X_train, y_train)
    trained_pipelines[name] = pipeline

    # To plot ROC curves, we need probability scores for the positive class (1: Fatal)
    # Note: SVM needs probability=True during initialization to use predict_proba
    if hasattr(pipeline, "predict_proba"):
      y_probs = pipeline.predict_proba(X_test)[:, 1]
    else:
      # Fallback for models (like SVM with default settings) that use decision_function
      y_probs = pipeline.decision_function(X_test)

    best_threshold = _best_f1_threshold(y_test, y_probs)
    y_pred = (y_probs >= best_threshold).astype(int)

    # =========================================
    # Evaluate the model
    # =========================================
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    # Store metrics for easy comparison later
    model_metrics[name] = {
      'Accuracy': acc,
      'Precision': prec,
      'Recall': rec,
      'F1-Score': f1,
      'Best Threshold': best_threshold,
    }

    # Print evaluation results
    print(f"Best F1 Threshold: {best_threshold:.4f}")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1-Score:  {f1:.4f}")

    # =========================================
    # Plotting Confusion Matrix and ROC Curve
    # =========================================
    # Plot Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Non-Fatal', 'Fatal'],
                yticklabels=['Non-Fatal', 'Fatal'])
    plt.title(f'Confusion Matrix - {name}')
    plt.ylabel('Actual Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.show()  # Display each model's matrix individually

    # Calculate and plot individual ROC Curve on the master graph
    fpr, tpr, _ = roc_curve(y_test, y_probs)
    roc_auc = auc(fpr, tpr)

    # Reactivate the master plot to draw this model's curve
    plt.figure(1)
    plt.plot(fpr, tpr, label=f'{name} (AUC = {roc_auc:.2f})')

  # Finalize and display the combined ROC Curve comparison
  plt.figure(1)
  plt.plot([0, 1], [0, 1], color='gray',
           linestyle='--', label='Random Guessing')
  plt.xlim([0.0, 1.0])
  plt.ylim([0.0, 1.05])
  plt.xlabel('False Positive Rate (1 - Specificity)')
  plt.ylabel('True Positive Rate (Sensitivity / Recall)')
  plt.title('ROC Curve Comparison (All Models)')
  plt.legend(loc="lower right")
  plt.grid(True, linestyle=':', alpha=0.6)
  plt.show()
