# Toronto Collision Severity Prediction Project

## Project Overview
This project builds a supervised learning pipeline to predict whether a Toronto collision record is likely to be "Fatal" or "Non-Fatal" based on roadway, environmental, vehicle, and participant-related features.

The goal is to compare several classification models and evaluate their performance using standard metrics such as accuracy, precision, recall, F1-score, confusion matrices, and ROC curves.

## What the project does
The workflow includes:
- Loading a traffic collision dataset from the data folder
- Cleaning and preparing the data for modeling
- Preprocessing categorical and ordinal features
- Splitting the data into training and testing sets
- Training multiple classifiers
- Evaluating each model and visualizing results

## Dataset
The project uses a Toronto collision dataset stored in:
- data/TOTAL_KSI_4115794401574937330.csv

Column descriptions are provided in:
- columns_meaning.txt

## Main project flow
1. Load the data
   - The dataset is read and irrelevant or sensitive columns are removed in load_data.py.

2. Prepare preprocessing pipelines
   - Categorical columns with different missing-data patterns are handled separately.
   - The INVAGE column is treated as ordinal data.
   - This is defined in pipeline.py.

3. Split the data
   - The dataset is shuffled and divided into training and testing sets in main.py.

4. Create the target variable
   - The ACCLASS column is converted into a binary label:
     - Fatal = 1
     - Non-Fatal = 0

5. Train and evaluate models
   - Several classifiers are trained and compared in evaluation.py.
   - The models include:
     - Logistic Regression
     - Decision Tree
     - Random Forest
     - Support Vector Machine (SVM)
     - Neural Network (MLP)

6. Visualize results
   - Confusion matrices are shown for each model.
   - A combined ROC curve comparison is also plotted.

## Project Files
- main.py
  - Entry point of the project
  - Loads data, sets up preprocessing, splits the data, and runs model evaluation

- load_data.py
  - Loads the dataset
  - Removes unnecessary columns
  - Defines which columns are treated as low-missing, high-missing, or ordinal

- pipeline.py
  - Defines the preprocessing pipeline
  - Uses imputation and encoding for categorical/ordinal columns

- evaluation.py
  - Trains each model
  - Calculates evaluation metrics
  - Produces plots for confusion matrices and ROC curves

## How to run
From the project folder, run:

```bash
python main.py
```

This will print model metrics and display evaluation plots.

## Dependencies
This project uses:
- pandas
- scikit-learn
- matplotlib
- seaborn

## Ballpark summary
In simple terms, this project is a classification exercise that tries to answer:
"Given information about a crash, can we predict whether it is likely to be fatal?"

It is a practical example of a machine learning workflow for tabular data, including data preparation, preprocessing, model comparison, and evaluation.
