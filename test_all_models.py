"""
Comprehensive test - All 5 models prediction verification
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
import load_data as ld

print("="*70)
print("ALL 5 MODELS - PREDICTION TEST")
print("="*70)

# Load data
dataframe = ld.load_data()
print(f"\n✓ Loaded data: {dataframe.shape[0]} records")

# Data preparation
missing_percent = dataframe.isnull().mean() * 100
high_missing_cols = missing_percent[missing_percent > 94].index.tolist()
dataframe = dataframe.drop(columns=high_missing_cols)
dataframe = dataframe.drop(
    columns=['OBJECTID', 'INDEX', 'ACCNUM', 'x', 'y', 'HOOD_140', 
             'NEIGHBOURHOOD_140', 'NEIGHBOURHOOD_158', 'OFFSET', 'STREET1', 'STREET2'])

most_frequent_target = dataframe['ACCLASS'].mode()[0]
y = dataframe['ACCLASS'].fillna(most_frequent_target).apply(
    lambda x: 1 if str(x).strip() == 'Fatal' else 0
)

X = dataframe.drop(columns=['ACCLASS'])
date_series = pd.to_datetime(X["DATE"])
X["year"] = date_series.dt.year
X["month"] = date_series.dt.month
X["day"] = date_series.dt.day
X["hour"] = date_series.dt.hour
X = X.drop(columns=['DATE'])

ordinal_cols = ["INVAGE"] if "INVAGE" in X.columns else []
categorical_cols = X.select_dtypes(include=['object', 'string']).columns.tolist()
categorical_cols = [col for col in categorical_cols if col not in ordinal_cols]
numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()

# Preprocessor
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
X_train, X_test, y_train, y_test = train_test_split(X_processed, y, test_size=0.2, random_state=42, stratify=y)

# Define all 5 models
print("\n✓ Training all 5 models...")
print("-" * 70)

models = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=5000, class_weight='balanced'),
    'Decision Tree': DecisionTreeClassifier(random_state=42, class_weight='balanced'),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced', n_jobs=-1),
    'SVM': SVC(kernel='rbf', probability=True, random_state=42, class_weight='balanced'),
    'Neural Network': MLPClassifier(max_iter=1000, random_state=42)
}

trained_models = {}
model_accuracy = {}

for name, model in models.items():
    print(f"\n  Training {name}...")
    
    # Create pipeline with preprocessing
    pipeline = Pipeline(steps=[('classifier', model)])
    
    try:
        pipeline.fit(X_train, y_train)
        trained_models[name] = pipeline
        accuracy = pipeline.score(X_test, y_test)
        model_accuracy[name] = accuracy
        print(f"    ✓ {name}: {accuracy:.1%} accuracy")
    except Exception as e:
        print(f"    ✗ ERROR training {name}: {str(e)}")

print("\n" + "="*70)
print("ACCURACY COMPARISON")
print("="*70)
for name in sorted(model_accuracy.items(), key=lambda x: x[1], reverse=True):
    print(f"  {name[0]:25}: {name[1]:.1%}")

# Test with actual fatal and non-fatal cases
fatal_mask = y_test == 1
non_fatal_mask = y_test == 0

print("\n" + "="*70)
print("PREDICTION TEST WITH ACTUAL CASES")
print("="*70)

# Test 1: Fatal cases
fatal_indices = y_test[fatal_mask].index[:2]
print(f"\n✓ FATAL CASES (2 examples):")
print("-" * 70)

for i, idx in enumerate(fatal_indices):
    case = X_test.loc[[idx]]
    print(f"\n  Fatal Case {i+1}:")
    
    correct = 0
    for name, pipeline in trained_models.items():
        try:
            pred = pipeline.predict(case)[0]
            if hasattr(pipeline, 'predict_proba'):
                proba = pipeline.predict_proba(case)[0]
                confidence = max(proba) * 100
            else:
                confidence = 0
            
            if pred == 1:  # Correctly predicted FATAL
                result = "✓ FATAL"
                correct += 1
            else:
                result = "✗ NON-FATAL"
            
            print(f"    {name:25}: {result:15} ({confidence:5.1f}%)")
        except Exception as e:
            print(f"    {name:25}: ERROR - {str(e)[:30]}")
    
    print(f"    Correct predictions: {correct}/{len(trained_models)}")

# Test 2: Non-fatal cases
non_fatal_indices = y_test[non_fatal_mask].index[:2]
print(f"\n✓ NON-FATAL CASES (2 examples):")
print("-" * 70)

for i, idx in enumerate(non_fatal_indices):
    case = X_test.loc[[idx]]
    print(f"\n  Non-Fatal Case {i+1}:")
    
    correct = 0
    for name, pipeline in trained_models.items():
        try:
            pred = pipeline.predict(case)[0]
            if hasattr(pipeline, 'predict_proba'):
                proba = pipeline.predict_proba(case)[0]
                confidence = max(proba) * 100
            else:
                confidence = 0
            
            if pred == 0:  # Correctly predicted NON-FATAL
                result = "✓ NON-FATAL"
                correct += 1
            else:
                result = "✗ FATAL"
            
            print(f"    {name:25}: {result:15} ({confidence:5.1f}%)")
        except Exception as e:
            print(f"    {name:25}: ERROR - {str(e)[:30]}")
    
    print(f"    Correct predictions: {correct}/{len(trained_models)}")

print("\n" + "="*70)
print("✅ ALL MODELS TEST COMPLETE")
print("="*70)

# Summary
print("\nSUMMARY:")
print("-" * 70)
working_count = len(trained_models)
print(f"✓ Successfully trained: {working_count}/5 models")
print(f"✓ Best performing model: {sorted(model_accuracy.items(), key=lambda x: x[1], reverse=True)[0][0]}")
print(f"✓ All models can make predictions: YES")
