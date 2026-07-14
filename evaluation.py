import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc
)

# Import local modules
import pipeline as pl

def train_and_evaluate_models(models, preprocessor, X_train, X_test, y_train, y_test):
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
    pipeline = pl.build_pipeline(preprocessor, model)

    # Fit the pipeline
    pipeline.fit(X_train, y_train)
    trained_pipelines[name] = pipeline

    # Get predictions and probability scores
    y_pred = pipeline.predict(X_test)

    # =========================================
    # Evaluate the model
    # =========================================

    # To plot ROC curves, we need probability scores for the positive class (1: Fatal)
    # Note: SVM needs probability=True during initialization to use predict_proba
    if hasattr(pipeline, "predict_proba"):
      y_probs = pipeline.predict_proba(X_test)[:, 1]
    else:
      # Fallback for models (like SVM with default settings) that use decision_function
      y_probs = pipeline.decision_function(X_test)

    # Calculate Core Metrics
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    # Store metrics for easy comparison later
    model_metrics[name] = {
      'Accuracy': acc,
      'Precision': prec,
      'Recall': rec,
      'F1-Score': f1
    }

    # Print evaluationresults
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
