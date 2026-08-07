from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder, StandardScaler
import numpy as np

# Create a preprocessor for the data with pipelines for low and high missing value columns
def load_preprocessor(low_cols, high_cols, ord_cols):
  preprocessor = ColumnTransformer(transformers=[
    ('low_missing_processor', Pipeline([
      ('imputer', SimpleImputer(strategy='most_frequent')),
      ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ]), low_cols),
    ('high_missing_processor', Pipeline([
      ('imputer', SimpleImputer(strategy='constant', fill_value='Unknown')),
      ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ]), high_cols),
    # This is a category that needs to be ordinally encoded
    ('ordinal_processor', Pipeline([
      ('imputer', SimpleImputer(strategy='most_frequent')),
      ('ordinal', OrdinalEncoder(
        # Categories for 'INVAGE'
        categories=[['{} to {}'.format(i, i + 4)
                     for i in range(0, 90, 5)] + ['Over 95', 'unknown']],
        # Tells it how to handle unexpected text
        handle_unknown='use_encoded_value',
        # If a brand new category pops up, mark it as -1
        unknown_value=-1
      ))
    ]), ord_cols),
    (
        'numeric_processor',
        Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('normalization_scaler', MinMaxScaler()),
        ]),
        # Automatically selects all numeric columns in X without needing an extra parameter
        make_column_selector(dtype_include=np.number),
    ),
  ], remainder='passthrough')
  return preprocessor

# Apply the preprocessor to the training and testing data
# def build_pipeline(preprocessor, classifier_model):
def build_pipeline(classifier_model):
  return Pipeline(steps=[
      # Uses your global preprocessor ColumnTransformer
      # ('preprocessor', preprocessor),
      ('classifier', classifier_model)
  ])
