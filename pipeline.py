from sklearn.pipeline import Pipeline

# Apply the preprocessor to the training and testing data
def build_pipeline(classifier_model):
  return Pipeline(steps=[
    # Uses your global preprocessor ColumnTransformer
    ('classifier', classifier_model)
  ])
