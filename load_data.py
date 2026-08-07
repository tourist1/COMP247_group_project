import pandas as pd

def load_data():
  dataframe = pd.read_csv(
      './data/TOTAL_KSI_4115794401574937330.csv')
  # Drop columns that are not needed
  return dataframe
