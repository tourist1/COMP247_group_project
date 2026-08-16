"""
Test script to verify that models actually predict different outcomes
based on different input parameters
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
print("TESTING MODEL PREDICTIONS")
print("="*70)

# Load and prepare data
print("\n1. Loading data...")
dataframe = ld.load_data()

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

print(f"   - Numerical columns ({len(numerical_cols)}): {numerical_cols[:5]}...")
print(f"   - Categorical columns ({len(categorical_cols)}): {categorical_cols[:5]}...")
print(f"   - Ordinal columns: {ordinal_cols}")

# Build preprocessor
print("\n2. Building preprocessor pipeline...")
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
print(f"   - Processed features shape: {X_processed.shape}")

# Split data
X_train, X_test, y_train, y_test = train_test_split(X_processed, y, test_size=0.2, random_state=42)

# Train simple models for testing
print("\n3. Training models...")
models = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
    'Random Forest': RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1),
    'SVM': SVC(kernel='rbf', probability=True, random_state=42)
}

trained_pipelines = {}
for name, model in models.items():
    pipeline = Pipeline(steps=[('classifier', model)])
    pipeline.fit(X_train, y_train)
    trained_pipelines[name] = pipeline
    score = pipeline.score(X_test, y_test)
    print(f"   - {name}: {score:.3f} accuracy")

# Create test cases with different features
print("\n4. Testing with different parameter combinations...")
print("\n" + "="*70)

# Test case 1: Using mean values (baseline)
print("\nTEST 1: Using average/typical values from training data")
print("-" * 70)
test_case_1 = pd.DataFrame({col: [X[col].mean()] if col in numerical_cols else [X[col].mode()[0]] 
                           for col in X.columns})
test_case_1_processed = imputer.transform(test_case_1)
print("\nPredictions for average collision:")
for name, pipeline in trained_pipelines.items():
    pred = pipeline.predict(test_case_1_processed)[0]
    proba = pipeline.predict_proba(test_case_1_processed)[0]
    result = "FATAL ❌" if pred == 1 else "NON-FATAL ✓"
    print(f"  {name:25}: {result:15} (confidence: {max(proba)*100:5.1f}%)")

# Test case 2: High-risk scenario (night time, specific risk factors)
print("\nTEST 2: High-risk scenario (night time accident)")
print("-" * 70)
test_case_2 = pd.DataFrame({col: [X[col].mean()] if col in numerical_cols else [X[col].mode()[0]] 
                           for col in X.columns})
test_case_2['hour'] = [22]  # 10 PM - high risk time
if 'SPEEDING' in test_case_2.columns:
    test_case_2['SPEEDING'] = [1]  # Speeding involved
if 'ALCOHOL' in test_case_2.columns:
    test_case_2['ALCOHOL'] = [1]  # Alcohol involved
test_case_2_processed = imputer.transform(test_case_2)
print(f"  Parameters: Hour=22 (night), Speeding=Yes, Alcohol=Yes")
print("\nPredictions for high-risk scenario:")
for name, pipeline in trained_pipelines.items():
    pred = pipeline.predict(test_case_2_processed)[0]
    proba = pipeline.predict_proba(test_case_2_processed)[0]
    result = "FATAL ❌" if pred == 1 else "NON-FATAL ✓"
    print(f"  {name:25}: {result:15} (confidence: {max(proba)*100:5.1f}%)")

# Test case 3: Low-risk scenario (day time, safe conditions)
print("\nTEST 3: Low-risk scenario (daytime, safe conditions)")
print("-" * 70)
test_case_3 = pd.DataFrame({col: [X[col].mean()] if col in numerical_cols else [X[col].mode()[0]] 
                           for col in X.columns})
test_case_3['hour'] = [14]  # 2 PM - safe time
if 'SPEEDING' in test_case_3.columns:
    test_case_3['SPEEDING'] = [0]  # No speeding
if 'ALCOHOL' in test_case_3.columns:
    test_case_3['ALCOHOL'] = [0]  # No alcohol
test_case_3_processed = imputer.transform(test_case_3)
print(f"  Parameters: Hour=14 (daytime), Speeding=No, Alcohol=No")
print("\nPredictions for low-risk scenario:")
for name, pipeline in trained_pipelines.items():
    pred = pipeline.predict(test_case_3_processed)[0]
    proba = pipeline.predict_proba(test_case_3_processed)[0]
    result = "FATAL ❌" if pred == 1 else "NON-FATAL ✓"
    print(f"  {name:25}: {result:15} (confidence: {max(proba)*100:5.1f}%)")

# Test case 4: Early morning (commute time)
print("\nTEST 4: Early morning rush hour")
print("-" * 70)
test_case_4 = pd.DataFrame({col: [X[col].mean()] if col in numerical_cols else [X[col].mode()[0]] 
                           for col in X.columns})
test_case_4['hour'] = [8]  # 8 AM
test_case_4_processed = imputer.transform(test_case_4)
print(f"  Parameters: Hour=08 (morning commute)")
print("\nPredictions for morning commute:")
for name, pipeline in trained_pipelines.items():
    pred = pipeline.predict(test_case_4_processed)[0]
    proba = pipeline.predict_proba(test_case_4_processed)[0]
    result = "FATAL ❌" if pred == 1 else "NON-FATAL ✓"
    print(f"  {name:25}: {result:15} (confidence: {max(proba)*100:5.1f}%)")

print("\n" + "="*70)
print("✅ Model testing complete!")
print("="*70)
print("\nNOTE: If all predictions are identical across different scenarios,")
print("      the model may need better tuning or more relevant features.")
print("      If predictions vary, the model is working correctly.")
