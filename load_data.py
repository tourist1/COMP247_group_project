import pandas as pd

def load_data():
  dataframe = pd.read_csv(
      './data/TOTAL_KSI_4115794401574937330.csv')
  # Drop columns that are not needed
  return dataframe

# the column 'INVAGE' needs ordinal encoding
ordinal_cols = ['INVAGE']

# String columns missing less than 5% of their data
low_missing_cols = [
  'ROAD_CLASS',
  'TRAFFCTL',
  'VISIBILITY',
  'LIGHT',
  'RDSFCOND',
  # 'ACCLASS',
  'IMPACTYPE',
  'INVTYPE'
]

# String columns missing more than 5% of their data
high_missing_cols = [
  'VEHTYPE',
  'MANOEUVER',
  'DRIVACT',
  'DRIVCOND',
  'AUTOMOBILE'
]
