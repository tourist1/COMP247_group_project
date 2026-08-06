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
def build_pipeline(preprocessor, classifier_model):
  return Pipeline(steps=[
      # Uses your global preprocessor ColumnTransformer
      ('preprocessor', preprocessor),
      ('classifier', classifier_model)
  ])

"""Preprocessing and model-pipeline utilities for the collision project."""

# import numpy as np
# from sklearn.compose import ColumnTransformer, make_column_selector
# from sklearn.impute import SimpleImputer
# from sklearn.pipeline import Pipeline
# from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder


# # Ordered age categories used by the INVAGE column.
# # range(0, 95, 5) includes 90, so "90 to 94" is generated.
# AGE_CATEGORIES = [
#     f"{start_age} to {start_age + 4}"
#     for start_age in range(0, 95, 5)
# ] + ["Over 95"]


# def load_preprocessor(low_cols, high_cols, ord_cols):
#   """Create the preprocessing transformer used by all classifiers.

#   Parameters
#   ----------
#   low_cols : list[str]
#       Categorical columns with relatively few missing values.
#   high_cols : list[str]
#       Categorical columns with many missing values.
#   ord_cols : list[str]
#       Ordered categorical columns. In this project, this is INVAGE.

#   Returns
#   -------
#   ColumnTransformer
#       A preprocessing object that can be placed inside a
#       scikit-learn Pipeline.
#   """

#   low_missing_pipeline = Pipeline(steps=[
#       (
#           "imputer",
#           SimpleImputer(strategy="most_frequent")
#       ),
#       (
#           "onehot",
#           OneHotEncoder(handle_unknown="ignore")
#       ),
#   ])

#   high_missing_pipeline = Pipeline(steps=[
#       (
#           "imputer",
#           SimpleImputer(
#               strategy="constant",
#               fill_value="Unknown"
#           ),
#       ),
#       (
#           "onehot",
#           OneHotEncoder(handle_unknown="ignore")
#       ),
#   ])

#   age_pipeline = Pipeline(steps=[
#       (
#           "ordinal",
#           OrdinalEncoder(
#               categories=[AGE_CATEGORIES],
#               handle_unknown="use_encoded_value",
#               unknown_value=-1,
#               encoded_missing_value=-1,
#               dtype=np.float64,
#           ),
#       ),
#   ])

#   numeric_pipeline = Pipeline(steps=[
#       (
#           "imputer",
#           SimpleImputer(strategy="median")
#       ),
#       (
#           "normalization_scaler",
#           MinMaxScaler()
#       ),
#   ])

#   preprocessor = ColumnTransformer(
#       transformers=[
#           (
#               "low_missing_processor",
#               low_missing_pipeline,
#               low_cols
#           ),
#           (
#               "high_missing_processor",
#               high_missing_pipeline,
#               high_cols
#           ),
#           (
#               "ordinal_processor",
#               age_pipeline,
#               ord_cols
#           ),
#           (
#               "numeric_processor",
#               numeric_pipeline,
#               make_column_selector(dtype_include=np.number),
#           ),
#       ],
#       remainder="passthrough",
#   )

#   return preprocessor


# def build_pipeline(preprocessor, classifier_model):
#   """Combine preprocessing and a classifier into one ML pipeline."""

#   return Pipeline(steps=[
#       ("preprocessor", preprocessor),
#       ("classifier", classifier_model),
#   ])
