import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder

# Machine learning models
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier

# Import local modules
from evaluation import train_and_evaluate_models, plot_target_distribution, plot_missing_values
import load_data as ld

if __name__ == '__main__':
  # =========================================
  # 1. Load Data
  # =========================================
  dataframe = ld.load_data()

  # Drop columns with > 94% missing values
  missing_percent = dataframe.isnull().mean() * 100
  high_missing_cols = missing_percent[missing_percent > 94].index.tolist()
  dataframe = dataframe.drop(columns=high_missing_cols)

  # =========================================
  # 2. Extract Target Variable FIRST (Before dropping it)
  # =========================================
  most_frequent_target = dataframe['ACCLASS'].mode()[0]
  y = dataframe['ACCLASS'].fillna(most_frequent_target).apply(
      lambda x: 1 if str(x).strip() == 'Fatal' else 0
  )

  # Now drop target 'ACCLASS' to form feature set X
  X = dataframe.drop(columns=['ACCLASS'])

  # =========================================
  # 3. Identify Feature Column Types
  # =========================================
  ordinal_cols = ["INVAGE"]

  # Categorical columns (excluding ordinal_cols)
  categorical_cols = X.select_dtypes(
    include=['object', 'string']).columns.tolist()
  categorical_cols = [
    col for col in categorical_cols if col not in ordinal_cols]

  # Numerical columns
  numerical_cols = X.select_dtypes(
    include=['int64', 'float64']).columns.tolist()

  print(f"Numerical columns: {numerical_cols}")
  print(f"Categorical columns: {categorical_cols}")
  print(f"Ordinal columns: {ordinal_cols}")

  # =========================================
  # 4. Build Preprocessor Pipeline
  # =========================================
  preprocessor = ColumnTransformer(
      transformers=[
          ('categorical_processor', Pipeline([
              ('imputer', SimpleImputer(strategy='most_frequent')),
              ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
          ]), categorical_cols),

          ('ordinal_processor', Pipeline([
              ('imputer', SimpleImputer(strategy='most_frequent')),
              ('ordinal', OrdinalEncoder(
                  categories=[['{} to {}'.format(
                    i, i + 4) for i in range(0, 90, 5)] + ['Over 95', 'unknown']],
                  handle_unknown='use_encoded_value',
                  unknown_value=-1
              ))
          ]), ordinal_cols),

          ('numeric_processor', Pipeline([
              ('imputer', SimpleImputer(strategy='median')),
              ('normalization_scaler', MinMaxScaler()),
          ]), make_column_selector(dtype_include=np.number)),
      ],
      remainder='passthrough'
  )

  # Configure preprocessor to output DataFrame
  preprocessor.set_output(transform="pandas")

  # =========================================
  # 5. Train / Test Split (Prevents Data Leakage)
  # =========================================
  X_train, X_test, y_train, y_test = train_test_split(
      X, y, test_size=0.2, random_state=42, stratify=y
  )

  # =========================================
  # 6. Evaluate Models
  # =========================================
  models = {
      "Logistic Regression": LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42),
      "Decision Tree": DecisionTreeClassifier(class_weight='balanced', random_state=42),
      "Random Forest": RandomForestClassifier(class_weight='balanced', random_state=42),
      "SVM": SVC(class_weight='balanced', random_state=42),
      "Neural Network": MLPClassifier(max_iter=500, random_state=42)
  }

  # Pass raw X_train, X_test to evaluation function (it handles preprocessor.fit_transform internally)
  train_and_evaluate_models(
      models, preprocessor, X_train, X_test, y_train, y_test
  )

# # For splitting the data into training and testing sets
# from sklearn.model_selection import train_test_split

# # For machine learning models
# from sklearn.linear_model import LogisticRegression
# from sklearn.svm import SVC
# from sklearn.ensemble import RandomForestClassifier
# from sklearn.tree import DecisionTreeClassifier
# from sklearn.neural_network import MLPClassifier

# # Import local modules
# from evaluation import train_and_evaluate_models, plot_target_distribution, plot_missing_values
# import load_data as ld
# import pipeline as pl

# from sklearn.compose import ColumnTransformer, make_column_selector
# from sklearn.impute import SimpleImputer
# from sklearn.pipeline import Pipeline
# from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder, StandardScaler
# import numpy as np

# if __name__ == '__main__':
#   # =========================================
#   # Load the data, preprocess it, and split into training and testing sets
#   # =========================================
#   # load the data
#   dataframe = ld.load_data()

#   missing_percent = dataframe.isnull().mean() * 100
#   print(missing_percent)

#   high_missing_cols = missing_percent[missing_percent > 94].index.tolist()
#   print(high_missing_cols)

#   dataframe = dataframe.drop(high_missing_cols, axis=1)

#   # Separate the numerical and categorical columns for preprocessing
#   numerical_cols = dataframe.select_dtypes(
#     include=['int64', 'float64']).columns.tolist()
#   categorical_cols = dataframe.select_dtypes(
#     include=['object']).columns.tolist()

#   # Define the features and target variable
#   dataframe = dataframe.drop('ACCLASS', axis=1)

#   # Define the target class and fill in missing values with the most frequent value
#   most_frequent_value = dataframe['ACCLASS'].mode()[0]
#   y = dataframe['ACCLASS'].fillna(most_frequent_value).apply(
#       lambda x: 1 if str(x).strip() == 'Fatal' else 0)

#   ordinal_cols = ["INVAGE"]

#   # Remove the ordinal column from the categorical columns list
#   categorical_cols = [
#     col for col in categorical_cols if col not in ordinal_cols]

#   print(f"Numerical columns: {numerical_cols}")
#   print(f"Categorical columns: {categorical_cols}")
#   print(f"Ordinal columns: {ordinal_cols}")

#   preprocessor = ColumnTransformer(transformers=[
#       ('categorical_processor', Pipeline([
#         ('imputer', SimpleImputer(strategy='most_frequent')),
#         ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
#       ]), categorical_cols),
#       # This is a category that needs to be ordinally encoded
#       ('ordinal_processor', Pipeline([
#         ('imputer', SimpleImputer(strategy='most_frequent')),
#         ('ordinal', OrdinalEncoder(
#           # Categories for 'INVAGE'
#           categories=[['{} to {}'.format(i, i + 4)
#                        for i in range(0, 90, 5)] + ['Over 95', 'unknown']],
#           # Tells it how to handle unexpected text
#           handle_unknown='use_encoded_value',
#           # If a brand new category pops up, mark it as -1
#           unknown_value=-1
#         ))
#       ]), ordinal_cols),
#       (
#           'numeric_processor',
#           Pipeline([
#               ('imputer', SimpleImputer(strategy='median')),
#               ('normalization_scaler', MinMaxScaler()),
#           ]),
#           # Automatically selects all numeric columns in X without needing an extra parameter
#           make_column_selector(dtype_include=np.number),
#       ),
#     ], remainder='passthrough')

#   preprocessor.set_output(transform="pandas")
#   dataframe = preprocessor.fit_transform(dataframe)

#   print(dataframe.info())
#   print(dataframe.isnull().sum())

#   # Visualize missing values and target distribution before training the models
#   plot_missing_values(dataframe)
#   plot_target_distribution(dataframe)

#   # Shuffle the dataframe
#   dataframe = dataframe.sample(
#       frac=1, random_state=42).reset_index(drop=True)

#   # Define the features and target variable
#   X = dataframe

#   # Define the target class and fill in missing values with the most frequent value
#   most_frequent_value = dataframe['ACCLASS'].mode()[0]
#   y = dataframe['ACCLASS'].fillna(most_frequent_value).apply(
#       lambda x: 1 if str(x).strip() == 'Fatal' else 0)
#   print(y.head(3))  # Split the data into training and testing sets
#   X_train, X_test, y_train, y_test = train_test_split(
#       X, y, test_size=0.2, random_state=42)
#   print(dataframe.isnull().sum())
#   # =========================================
#   # Define the models to be evaluated, train them, and evaluate their performance
#   # =========================================
#   models = {
#       "Logistic Regression": LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42),
#       "Decision Tree": DecisionTreeClassifier(class_weight='balanced', random_state=42),
#       "Random Forest": RandomForestClassifier(class_weight='balanced', random_state=42),
#       "SVM": SVC(class_weight='balanced', random_state=42),
#       "Neural Network": MLPClassifier(max_iter=500, random_state=42)
#   }

#   # Evaluate the models using the evaluation function
#   train_and_evaluate_models(
#       models, preprocessor, X_train, X_test, y_train, y_test)


def y():
  import matplotlib.pyplot as plt
  import seaborn as sns
  import numpy as np

  # 1. Calculate the correlation matrix
  corr_matrix = dataframe.corr()

  # 2. Get the 10 features most strongly correlated with the target variable
  # (Change 'target_column_name' to your actual target column name)
  k = 10
  cols = corr_matrix.nlargest(k, 'target_column_name')[
      'target_column_name'].index

  # 3. Create the heatmap for these specific features only
  plt.figure(figsize=(10, 8))
  sns.heatmap(dataframe[cols].corr(),
              annot=True,            # Show numbers in boxes
              cmap='coolwarm',       # Color scheme (Red/Blue)
              fmt='.2f',             # Number formatting
              square=True,           # Force square cells
              cbar=True)             # Show color bar

  plt.title(f'Top {k} Features Correlated with Target')
  plt.show()


def x():

  # Correlational analysis revealed that the following columns are highly correlated with each other, so we will drop them to avoid multicollinearity issues in our models
  correlation_matrix = dataframe.corr()

  # Display the matrix rounded to 2 decimal places
  print(correlation_matrix.round(2))

  dataframe = dataframe.drop(
      [
        # These columns are dropped because they are either redundant, not useful for analysis, or contain sensitive information
        'OBJECTID', 'INDEX', 'ACCNUM', 'FATAL_NO',
        'INJURY', 'STREET1', 'STREET2', 'OFFSET', 'DATE', 'x', 'y',
        'HOOD_158', 'NEIGHBOURHOOD_158', 'HOOD_140', 'NEIGHBOURHOOD_140', 'DIVISION',
        # ACCLOC is dropped because it is hyper-specific and sparsely populated, making it less useful for analysis
        'ACCLOC', 'SPEEDING', 'ALCOHOL', 'REDLIGHT', 'AG_DRIV', 'DISTRICT', 'INITDIR', 'LATITUDE', 'LONGITUDE', 'MOTORCYCLE', 'TRUCK',
        'PEDESTRIAN', 'CYCLIST', 'PASSENGER', 'TRSN_CITY_VEH', 'EMERG_VEH', 'DISABILITY', 'PEDTYPE',
        'PEDACT', 'PEDCOND', 'CYCLISTYPE', 'CYCACT', 'CYCCOND'

      ], axis=1)

  # Load the preprocessor
  preprocessor = pl.load_preprocessor(
    ld.low_missing_cols,
    ld.high_missing_cols,
    ld.ordinal_cols)

  # Inspect data to see what the dataframe looks like
  print(dataframe.info())

  # Inspect data to see if theres any missing values
  print(dataframe.isnull().sum())

  # Visualize missing values and target distribution before training the models
  plot_missing_values(dataframe)
  plot_target_distribution(dataframe)

  # Shuffle the dataframe
  dataframe = dataframe.sample(frac=1, random_state=42).reset_index(drop=True)

  # Define the features and target variable
  X = dataframe.drop('ACCLASS', axis=1)

  # Define the target class and fill in missing values with the most frequent value
  most_frequent_value = dataframe['ACCLASS'].mode()[0]
  y = dataframe['ACCLASS'].fillna(most_frequent_value).apply(
    lambda x: 1 if str(x).strip() == 'Fatal' else 0)
  print(y.head(3))  # Split the data into training and testing sets
  X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)
  print(dataframe.isnull().sum())
  # =========================================
  # Define the models to be evaluated, train them, and evaluate their performance
  # =========================================
  models = {
    "Logistic Regression": LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42),
    "Decision Tree": DecisionTreeClassifier(class_weight='balanced', random_state=42),
    "Random Forest": RandomForestClassifier(class_weight='balanced', random_state=42),
    "SVM": SVC(class_weight='balanced', random_state=42),
    "Neural Network": MLPClassifier(max_iter=500, random_state=42)
      }

  # Evaluate the models using the evaluation function
  train_and_evaluate_models(
    models, preprocessor, X_train, X_test, y_train, y_test)
