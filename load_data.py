import pandas as pd

def load_data():
  dataframe = pd.read_csv(
      './data/TOTAL_KSI_4115794401574937330.csv')

  # Drop columns that are not needed
  dataframe = dataframe.drop(
    [
      # These columns are dropped because they are either redundant, not useful for analysis, or contain sensitive information
      'OBJECTID', 'INDEX', 'ACCNUM', 'FATAL_NO',
      'INJURY', 'STREET1', 'STREET2', 'OFFSET', 'DATE', 'x', 'y',
      'HOOD_158', 'NEIGHBOURHOOD_158', 'HOOD_140', 'NEIGHBOURHOOD_140', 'DIVISION',
      # ACCLOC is dropped because it is hyper-specific and sparsely populated, making it less useful for analysis
      'ACCLOC'
    ], axis=1)
  return dataframe

# the column 'INVAGE' needs ordinal encoding
ordinal_cols = ['INVAGE']

# String columns missing less than 5% of their data
low_missing_cols = [
  'ROAD_CLASS',
  'DISTRICT',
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
  'INITDIR',
  'VEHTYPE',
  'MANOEUVER',
  'DRIVACT',
  'DRIVCOND',
  'PEDTYPE',
  'PEDACT',
  'PEDCOND',
  'CYCLISTYPE',
  'CYCACT',
  'CYCCOND',
  'PEDESTRIAN',
  'CYCLIST',
  'AUTOMOBILE',
  'MOTORCYCLE',
  'TRUCK',
  'TRSN_CITY_VEH',
  'EMERG_VEH',
  'PASSENGER',
  'SPEEDING',
  'AG_DRIV',
  'REDLIGHT',
  'ALCOHOL',
  'DISABILITY'
]
