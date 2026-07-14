# For splitting the data into training and testing sets
from sklearn.model_selection import train_test_split

# For machine learning models
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier

# For evaluation metrics
from sklearn.metrics import classification_report, confusion_matrix, recall_score, precision_score, f1_score, accuracy_score

# Import local modules
import load_data as ld
import pipeline as pl

if __name__ == '__main__':
  # load the data
  dataframe = ld.load_data()

  # Load the preprocessor
  preprocessor = pl.load_preprocessor(
    ld.low_missing_cols,
    ld.high_missing_cols,
    ld.ordinal_cols)

  # Inspect data to see what the dataframe looks like
  print(dataframe.info())

  # Inspect data to see if theres any missing values
  print(dataframe.isnull().sum())

  # Shuffle the dataframe
  dataframe = dataframe.sample(frac=1, random_state=42).reset_index(drop=True)

  # Define the features and target variable
  X = dataframe.drop('ACCLASS', axis=1)

  # Define the target class and fill in missing values with the most frequent value
  most_frequent_value = dataframe['ACCLASS'].mode()[0]
  y = dataframe['ACCLASS'].fillna(most_frequent_value).apply(
    lambda x: 1 if str(x).strip() == 'Fatal' else 0)

  # Split the data into training and testing sets
  X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

  models = {
    "Logistic Regression": LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42),
    "Decision Tree": DecisionTreeClassifier(class_weight='balanced', random_state=42),
    "Random Forest": RandomForestClassifier(class_weight='balanced', random_state=42),
    "SVM": SVC(class_weight='balanced', random_state=42),
    "Neural Network": MLPClassifier(max_iter=500, random_state=42)
      }

  # 2. Loop through, build the pipeline, train, and evaluate!
  trained_pipelines = {}

  for name, model in models.items():
    print(f"=== Training {name} ===")

    # Use your function to build the pipeline
    pipeline = pl.build_pipeline(preprocessor, model)

    # Fit the entire pipeline on RAW training data
    pipeline.fit(X_train, y_train)

    # Store the trained pipeline for later (e.g., GridSearch or Pickling)
    trained_pipelines[name] = pipeline

    # Evaluate
    predictions = pipeline.predict(X_test)
    print(classification_report(y_test, predictions))
    print("-" * 50)
