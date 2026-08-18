import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

# Machine learning models
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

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
        SimpleImputer(strategy='mean'),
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
  # 4.5. correlational analysis
  # =========================================

  # 1. Compute the correlation matrix between features
  correlation_matrix = X.corr()

  import matplotlib.pyplot as plt
  import seaborn as sns

  # 1. Setup a clean, square canvas
  plt.figure(figsize=(14, 14))

  # 2. Draw the heatmap without text annotations
  sns.heatmap(
    X.corr(),
    annot=False,  # Turning this off prevents the text crash
    cmap="coolwarm",
    vmin=-1,
    vmax=1,
    xticklabels=False,  # Hides 405 overlapping text labels on X axis
    yticklabels=False,  # Hides 405 overlapping text labels on Y axis
    cbar=True,  # Keeps the color scale bar on the side
  )

  plt.title("Feature Correlation Matrix", fontsize=16)
  plt.tight_layout()
  plt.show()

  # Find the upper triangle of the correlation matrix, with k=1 to exclude the diagonal
  upper_triangle = correlation_matrix.where(
      np.triu(np.ones(correlation_matrix.shape), k=1).astype(bool))

  to_drop = set()

  # Iterate over pairs
  for col in upper_triangle.columns:
    # Find features correlated with `col` above threshold
    high_corr_features = upper_triangle.index[upper_triangle[col] > 0.95].tolist(
    )
    corr_col_y = abs(X[col].corr(y))
    for feature in high_corr_features:
      # Compare both features' correlation with target y
      corr_feat_y = abs(X[feature].corr(y))

      # Keep the feature with higher correlation to target, drop the lower one
      if corr_col_y < corr_feat_y:
        to_drop.add(col)
      else:
        to_drop.add(feature)
  X = X.drop(columns=list(to_drop))

  # 2. Compute the correlation matrix between features and target and drop those with low correlation to target (e.g., < 0.1)
  feature_target_corr = X.corrwith(y).abs()
  to_drop = feature_target_corr[feature_target_corr < 0.1].index
  X = X.drop(columns=list(to_drop))

  # =========================================
  # 5. Shuffle, Train / Test Split (Prevents Data Leakage) and stratification to maintain class distribution
  # =========================================

  from sklearn.utils import shuffle

  # Shuffles X and y while keeping their row matching intact
  X, y = shuffle(X, y, random_state=42)

  # Reset indices if needed
  X = X.reset_index(drop=True)
  y = y.reset_index(drop=True)

  print(X.shape, y.shape)
  print(X.dtypes)

  X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
  )

  # This is the sklearn-native way to handle imbalance: keep the
  # original class ratio in both train and test splits.
  # It avoids data leakage and gives a realistic evaluation set.

  # =========================================
  # 5.5 Simplified baseline model set
  # =========================================
  models = {
    "Logistic Regression": Pipeline([
      ("scaler", StandardScaler()),
      ("model", LogisticRegression(class_weight='balanced', max_iter=15000, random_state=42))
    ]),
    "Decision Tree": DecisionTreeClassifier(class_weight='balanced', random_state=42),
    "Random Forest": RandomForestClassifier(class_weight='balanced', random_state=42),
    "SVM": Pipeline([
      ("scaler", StandardScaler()),
      ("model", SVC(class_weight='balanced', kernel='linear', probability=True, random_state=42))
    ]),
    "Neural Network": Pipeline([
      ("scaler", StandardScaler()),
      ("model", MLPClassifier(max_iter=500, random_state=42))
    ])
  }

  # =========================================
  # 6. Evaluate Models
  # =========================================
  train_and_evaluate_models(models, X_train, X_test, y_train, y_test)
