"""
Test script with actual fatal accident patterns from the training data
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
import load_data as ld

print("="*70)
print("TESTING MODEL PREDICTIONS WITH FATAL ACCIDENT PATTERNS")
print("="*70)

# Load and prepare data
print("\n1. Loading data...")
dataframe = ld.load_data()

# Check class distribution
print("\n   Class Distribution:")
print(f"   Non-Fatal: {(dataframe['ACCLASS'] != 'Fatal').sum()}")
print(f"   Fatal: {(dataframe['ACCLASS'] == 'Fatal').sum()}")

# Drop columns with > 94% missing values
missing_percent = dataframe.isnull().mean() * 100
high_missing_cols = missing_percent[missing_percent > 94].index.tolist()
dataframe = dataframe.drop(columns=high_missing_cols)

# Drop unnecessary columns
dataframe = dataframe.drop(
    columns=['OBJECTID', 'INDEX', 'ACCNUM', 'x', 'y', 'HOOD_140', 
             'NEIGHBOURHOOD_140', 'NEIGHBOURHOOD_158', 'OFFSET', 'STREET1', 'STREET2'])

# Extract target variable
most_frequent_target = dataframe['ACCLASS'].mode()[0]
y = dataframe['ACCLASS'].fillna(most_frequent_target).apply(
    lambda x: 1 if str(x).strip() == 'Fatal' else 0
)

# Create feature set
X = dataframe.drop(columns=['ACCLASS'])
date_series = pd.to_datetime(X["DATE"])
X["year"] = date_series.dt.year
X["month"] = date_series.dt.month
X["day"] = date_series.dt.day
X["hour"] = date_series.dt.hour
X = X.drop(columns=['DATE'])

# Identify column types
ordinal_cols = ["INVAGE"] if "INVAGE" in X.columns else []
categorical_cols = X.select_dtypes(include=['object', 'string']).columns.tolist()
categorical_cols = [col for col in categorical_cols if col not in ordinal_cols]
numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()

# Build preprocessor
imputer = ColumnTransformer(
    transformers=[
        ('num_imputer', SimpleImputer(strategy='mean'), numerical_cols),
        ('categorical_processor', Pipeline([
            ('cat_imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ]), categorical_cols),
        ('ordinal_processor', Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('ordinal', OrdinalEncoder(
                categories=[['{} to {}'.format(i, i + 4) for i in range(0, 90, 5)] + ['Over 95', 'unknown']],
                handle_unknown='use_encoded_value',
                unknown_value=-1
            ))
        ]), ordinal_cols) if ordinal_cols else ('passthrough', 'passthrough', []),
    ],
    remainder='passthrough').set_output(transform='pandas')

X_processed = imputer.fit_transform(X)

# Split data
X_train, X_test, y_train, y_test = train_test_split(X_processed, y, test_size=0.2, random_state=42)

# Train models
print("\n2. Training models...")
models = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=2000, class_weight='balanced'),
    'Random Forest': RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1, class_weight='balanced'),
    'SVM': SVC(kernel='rbf', probability=True, random_state=42, class_weight='balanced')
}

trained_pipelines = {}
for name, model in models.items():
    pipeline = Pipeline(steps=[('classifier', model)])
    pipeline.fit(X_train, y_train)
    trained_pipelines[name] = pipeline
    score = pipeline.score(X_test, y_test)
    print(f"   - {name}: {score:.3f} accuracy")

# Find actual fatal and non-fatal examples from the test set
print("\n3. Analyzing actual fatal vs non-fatal patterns...")
fatal_indices = y_test[y_test == 1].index
non_fatal_indices = y_test[y_test == 0].index

print(f"   Fatal cases in test set: {len(fatal_indices)}")
print(f"   Non-fatal cases in test set: {len(non_fatal_indices)}")

print("\n" + "="*70)

# Test with actual fatal case
if len(fatal_indices) > 0:
    print("\nTEST 1: Actual FATAL accident case from dataset")
    print("-" * 70)
    fatal_example = X_test.iloc[fatal_indices[0]].to_frame().T
    print("Predictions:")
    for name, pipeline in trained_pipelines.items():
        pred = pipeline.predict(fatal_example)[0]
        proba = pipeline.predict_proba(fatal_example)[0]
        result = "FATAL ❌" if pred == 1 else "NON-FATAL ✓"
        print(f"  {name:25}: {result:15} (confidence: {max(proba)*100:5.1f}%)")

# Test with actual non-fatal case
if len(non_fatal_indices) > 0:
    print("\nTEST 2: Actual NON-FATAL accident case from dataset")
    print("-" * 70)
    non_fatal_example = X_test.iloc[non_fatal_indices[0]].to_frame().T
    print("Predictions:")
    for name, pipeline in trained_pipelines.items():
        pred = pipeline.predict(non_fatal_example)[0]
        proba = pipeline.predict_proba(non_fatal_example)[0]
        result = "FATAL ❌" if pred == 1 else "NON-FATAL ✓"
        print(f"  {name:25}: {result:15} (confidence: {max(proba)*100:5.1f}%)")

# Test multiple fatal cases
print("\nTEST 3: Multiple actual FATAL cases (first 3)")
print("-" * 70)
for i in range(min(3, len(fatal_indices))):
    fatal_ex = X_test.iloc[fatal_indices[i]].to_frame().T
    print(f"\nFatal case #{i+1}:")
    predictions = []
    for name, pipeline in trained_pipelines.items():
        pred = pipeline.predict(fatal_ex)[0]
        proba = pipeline.predict_proba(fatal_ex)[0]
        result = "FATAL ❌" if pred == 1 else "NON-FATAL ✓"
        predictions.append(pred)
        print(f"  {name:25}: {result:15} (confidence: {max(proba)*100:5.1f}%)")
    print(f"  Correct predictions: {sum(predictions)}/3 models")

print("\n" + "="*70)
print("✅ Model testing complete!")
print("="*70)

# Additional statistics
print("\nMODEL PERFORMANCE SUMMARY:")
print("-" * 70)
for name, pipeline in trained_pipelines.items():
    y_pred = pipeline.predict(X_test)
    accuracy = (y_pred == y_test.values).mean()
    fatal_correct = ((y_pred == 1) & (y_test.values == 1)).sum()
    total_fatal = (y_test.values == 1).sum()
    print(f"{name:25}: {accuracy*100:5.1f}% accuracy | Fatal detection: {fatal_correct}/{total_fatal}")
