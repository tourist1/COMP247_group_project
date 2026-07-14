from sklearn.model_selection import train_test_split

# Import local modules
import load_data as ld
from pipeline import load_preprocessor

if __name__ == '__main__':
  # load the data
  dataframe = ld.load_data()

  # Load the preprocessor
  preprocessor = load_preprocessor(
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
  y = dataframe['ACCLASS']

  # Split the data into training and testing sets
  X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)
