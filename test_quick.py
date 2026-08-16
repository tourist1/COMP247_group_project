"""
Quick test with actual fatal accident examples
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
import load_data as ld

print("="*70)
print("QUICK MODEL TEST - FATAL vs NON-FATAL PATTERNS")
print("="*70)

# Load data
dataframe = ld.load_data()
print(f"\n✓ Loaded data: {dataframe.shape[0]} records")
print(f"  Fatal: {(dataframe['ACCLASS'] == 'Fatal').sum()}")
print(f"  Non-Fatal: {(dataframe['ACCLASS'] != 'Fatal').sum()}")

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

# Train models with class weighting to handle imbalance
print("\n✓ Training models...")
lr = Pipeline([('scaler', StandardScaler()), ('lr', LogisticRegression(random_state=42, max_iter=5000, class_weight='balanced'))])
rf = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced', n_jobs=-1)

lr.fit(X_train, y_train)
rf.fit(X_train, y_train)

print(f"  Logistic Regression: {lr.score(X_test, y_test):.1%} accuracy")
print(f"  Random Forest: {rf.score(X_test, y_test):.1%} accuracy")

# Test with actual fatal and non-fatal cases
fatal_mask = y_test == 1
non_fatal_mask = y_test == 0

print("\n" + "="*70)
print("TEST CASES")
print("="*70)

# Test 1: Actual fatal cases
fatal_indices = y_test[fatal_mask].index[:3]
print(f"\n✓ TEST 1: Three ACTUAL FATAL cases from test set")
print("-" * 70)
for i, idx in enumerate(fatal_indices):
    case = X_test.loc[[idx]]
    lr_pred = lr.predict(case)[0]
    rf_pred = rf.predict(case)[0]
    lr_proba = lr.predict_proba(case)[0]
    rf_proba = rf.predict_proba(case)[0]
    
    lr_result = "✓ FATAL" if lr_pred == 1 else "✗ NON-FATAL"
    rf_result = "✓ FATAL" if rf_pred == 1 else "✗ NON-FATAL"
    
    print(f"\n  Case {i+1}:")
    print(f"    Logistic Regression: {lr_result} (confidence: {max(lr_proba)*100:.1f}%)")
    print(f"    Random Forest:       {rf_result} (confidence: {max(rf_proba)*100:.1f}%)")

# Test 2: Actual non-fatal cases
non_fatal_indices = y_test[non_fatal_mask].index[:3]
print(f"\n✓ TEST 2: Three ACTUAL NON-FATAL cases from test set")
print("-" * 70)
for i, idx in enumerate(non_fatal_indices):
    case = X_test.loc[[idx]]
    lr_pred = lr.predict(case)[0]
    rf_pred = rf.predict(case)[0]
    lr_proba = lr.predict_proba(case)[0]
    rf_proba = rf.predict_proba(case)[0]
    
    lr_result = "✓ NON-FATAL" if lr_pred == 0 else "✗ FATAL"
    rf_result = "✓ NON-FATAL" if rf_pred == 0 else "✗ FATAL"
    
    print(f"\n  Case {i+1}:")
    print(f"    Logistic Regression: {lr_result} (confidence: {max(lr_proba)*100:.1f}%)")
    print(f"    Random Forest:       {rf_result} (confidence: {max(rf_proba)*100:.1f}%)")

print("\n" + "="*70)
print("✅ Test complete!")
print("="*70)
print("\nPrediction Sample Parameters for Testing:")
print("-" * 70)

# Show example features from a fatal case
fatal_example = X.loc[y[y==1].index[0]]
print("\nFatal Case Features (sample):")
for col in ['year', 'month', 'day', 'hour', 'LATITUDE', 'LONGITUDE']:
    if col in fatal_example.index:
        print(f"  {col}: {fatal_example[col]}")

non_fatal_example = X.loc[y[y==0].index[0]]
print("\nNon-Fatal Case Features (sample):")
for col in ['year', 'month', 'day', 'hour', 'LATITUDE', 'LONGITUDE']:
    if col in non_fatal_example.index:
        print(f"  {col}: {non_fatal_example[col]}")
