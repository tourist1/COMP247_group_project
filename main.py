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

  plot_missing_values(dataframe)
  plot_target_distribution(dataframe, target_col='ACCLASS')

  # Drop columns with > 94% missing values
  missing_percent = dataframe.isnull().mean() * 100
  high_missing_cols = missing_percent[missing_percent > 94].index.tolist()
  dataframe = dataframe.drop(columns=high_missing_cols)

  dataframe = dataframe.drop(
    columns=['OBJECTID', 'INDEX', 'ACCNUM', 'x', 'y', 'HOOD_140', 'NEIGHBOURHOOD_140', 'NEIGHBOURHOOD_158', 'OFFSET', 'STREET1', 'STREET2'])

  # =========================================
  # 2. Extract Target Variable FIRST (Before dropping it)
  # =========================================
  most_frequent_target = dataframe['ACCLASS'].mode()[0]
  y = dataframe['ACCLASS'].fillna(most_frequent_target).apply(
      lambda x: 1 if str(x).strip() == 'Fatal' else 0
  )

  # Now drop target 'ACCLASS' to form feature set X
  X = dataframe.drop(columns=['ACCLASS'])
  print(X.dtypes)
  date_series = pd.to_datetime(X["DATE"])
  X["year"] = date_series.dt.year
  X["month"] = date_series.dt.month
  X["day"] = date_series.dt.day
  X["hour"] = date_series.dt.hour
  # Drop the original 'DATE' column after extracting features
  X = X.drop(columns=['DATE'])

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
  imputer = ColumnTransformer(
    transformers=[
      (
        'num_imputer',
        SimpleImputer(strategy='median'),
        numerical_cols,
      ),
      ('categorical_processor', Pipeline([
        ('cat_imputer', SimpleImputer(strategy='most_frequent')),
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
    ],
    remainder='passthrough').set_output(transform='pandas')

  # Apply imputation
  X = imputer.fit_transform(X)

  print(X.isnull().sum())  # Should now be all zeros
  print(X.info())
  print(X.isnull().sum())

  print(X.shape)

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
    "Logistic Regression": LogisticRegression(class_weight='balanced', max_iter=15000, random_state=42),
    "Decision Tree": DecisionTreeClassifier(class_weight='balanced', random_state=42),
    "Random Forest": RandomForestClassifier(class_weight='balanced', random_state=42),
    "SVM": SVC(class_weight='balanced', kernel='linear', random_state=42),
    "Neural Network": MLPClassifier(max_iter=500, random_state=42)
  }

  # Pass raw X_train, X_test to evaluation function (it handles preprocessor.fit_transform internally)
  # train_and_evaluate_models(
  #     models, preprocessor, X_train, X_test, y_train, y_test
  #   )
  train_and_evaluate_models(models, X_train, X_test, y_train, y_test)
