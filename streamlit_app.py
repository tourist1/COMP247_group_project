import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

import load_data as ld

st.set_page_config(page_title="Toronto Collision Severity Predictor", layout="wide")


def load_and_prepare_data():
    status = st.status("Preparing collision dataset and models", expanded=True)
    progress_bar = st.progress(0)

    status.write("Step 1/7: loading the raw collision dataset...")
    dataframe = ld.load_data()
    progress_bar.progress(15)

    status.write("Step 2/7: removing empty or unusable columns...")
    missing_percent = dataframe.isnull().mean() * 100
    high_missing_cols = missing_percent[missing_percent > 94].index.tolist()
    dataframe = dataframe.drop(columns=high_missing_cols)
    dataframe = dataframe.drop(
        columns=[
            'OBJECTID', 'INDEX', 'ACCNUM', 'x', 'y', 'HOOD_140',
            'NEIGHBOURHOOD_140', 'NEIGHBOURHOOD_158', 'OFFSET', 'STREET1', 'STREET2'
        ]
    )
    progress_bar.progress(30)

    status.write("Step 3/7: creating the fatal/non-fatal target and date features...")
    most_frequent_target = dataframe['ACCLASS'].mode()[0]
    y = dataframe['ACCLASS'].fillna(most_frequent_target).apply(
        lambda x: 1 if str(x).strip() == 'Fatal' else 0
    )

    X = dataframe.drop(columns=['ACCLASS']).copy()
    date_series = pd.to_datetime(X['DATE'])
    X['year'] = date_series.dt.year
    X['month'] = date_series.dt.month
    X['day'] = date_series.dt.day
    X['hour'] = date_series.dt.hour
    X = X.drop(columns=['DATE'])
    progress_bar.progress(45)

    status.write("Step 4/7: identifying numeric, categorical and ordinal columns...")
    ordinal_cols = ['INVAGE']
    categorical_cols = X.select_dtypes(include=['object', 'string']).columns.tolist()
    categorical_cols = [col for col in categorical_cols if col not in ordinal_cols]
    numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ('num_imputer', SimpleImputer(strategy='mean'), numerical_cols),
            ('categorical_processor', Pipeline([
                ('cat_imputer', SimpleImputer(strategy='most_frequent')),
                ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
            ]), categorical_cols),
            ('ordinal_processor', Pipeline([
                ('imputer', SimpleImputer(strategy='most_frequent')),
                ('ordinal', OrdinalEncoder(
                    categories=[['0 to 4', '5 to 9', '10 to 14', '15 to 19', '20 to 24', '25 to 29', '30 to 34', '35 to 39', '40 to 44', '45 to 49', '50 to 54', '55 to 59', '60 to 64', '65 to 69', '70 to 74', '75 to 79', '80 to 84', '85 to 89', '90 to 94', '95 to 99', 'Over 95', 'unknown']],
                    handle_unknown='use_encoded_value',
                    unknown_value=-1
                ))
            ]), ordinal_cols),
        ],
        remainder='passthrough'
    ).set_output(transform='pandas')

    status.write("Step 5/7: fitting the feature preprocessing pipeline...")
    X_preprocessed = preprocessor.fit_transform(X)
    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)
    progress_bar.progress(60)

    status.write("Step 6/7: splitting into train and test sets using stratification...")
    X_train, X_test, y_train, y_test = train_test_split(
        X_preprocessed, y, test_size=0.2, random_state=42, stratify=y
    )
    progress_bar.progress(75)

    status.write("Step 7/7: training the models and evaluating performance...")
    models = {
        'Logistic Regression': Pipeline([
            ('scaler', StandardScaler()),
            ('model', LogisticRegression(class_weight='balanced', max_iter=15000, random_state=42))
        ]),
        'Decision Tree': DecisionTreeClassifier(class_weight='balanced', random_state=42),
        'Random Forest': RandomForestClassifier(class_weight='balanced', random_state=42),
        'SVM': Pipeline([
            ('scaler', StandardScaler()),
            ('model', SVC(class_weight='balanced', kernel='linear', probability=True, random_state=42))
        ]),
        'Neural Network': Pipeline([
            ('scaler', StandardScaler()),
            ('model', MLPClassifier(max_iter=500, random_state=42))
        ])
    }

    trained_models = {}
    metric_summary = {}
    total_models = len(models)

    for index, (name, model) in enumerate(models.items(), start=1):
        status.write(f"Training model {index}/{total_models}: {name}...")
        pipeline = Pipeline([('classifier', model)]) if not isinstance(model, Pipeline) else model
        pipeline.fit(X_train, y_train)
        trained_models[name] = pipeline

        y_prob = pipeline.predict_proba(X_test)[:, 1] if hasattr(pipeline, 'predict_proba') else pipeline.decision_function(X_test)
        y_pred = (y_prob >= 0.5).astype(int)

        metric_summary[name] = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1': f1_score(y_test, y_pred, zero_division=0),
            'confusion_matrix': confusion_matrix(y_test, y_pred)
        }

        progress_bar.progress(int(75 + (index / total_models) * 25))

    status.success("Data preparation and model training are complete.")
    progress_bar.progress(100)

    return {
        'raw_features': X,
        'preprocessor': preprocessor,
        'feature_columns': X.columns.tolist(),
        'categorical_cols': categorical_cols,
        'numerical_cols': numerical_cols,
        'ordinal_cols': ordinal_cols,
        'models': trained_models,
        'metrics': metric_summary,
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test,
    }


st.title('🚗 Toronto Collision Severity Predictor')
st.markdown('Predict whether a collision is likely to be **Fatal** or **Non-Fatal** using the same logic as the project pipeline.')

if 'app_data' not in st.session_state:
    st.session_state.app_data = load_and_prepare_data()

app_data = st.session_state.app_data
raw_features = app_data['raw_features']
preprocessor = app_data['preprocessor']
feature_columns = app_data['feature_columns']
categorical_cols = app_data['categorical_cols']
numerical_cols = app_data['numerical_cols']
ordinal_cols = app_data['ordinal_cols']
trained_models = app_data['models']
metrics = app_data['metrics']

prediction_tab, metrics_tab = st.tabs(['🔮 Predict Severity', '📊 Model Performance'])

with prediction_tab:
    st.subheader('Enter new collision information')
    user_input = {}

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        user_input['year'] = st.number_input('Year', min_value=2005, max_value=2025, value=2020)
    with col2:
        user_input['month'] = st.number_input('Month', min_value=1, max_value=12, value=6)
    with col3:
        user_input['day'] = st.number_input('Day', min_value=1, max_value=31, value=15)
    with col4:
        user_input['hour'] = st.number_input('Hour', min_value=0, max_value=23, value=12)

    col1, col2 = st.columns(2)
    with col1:
        user_input['LATITUDE'] = st.number_input('Latitude', value=float(raw_features['LATITUDE'].mean()), format='%.6f')
    with col2:
        user_input['LONGITUDE'] = st.number_input('Longitude', value=float(raw_features['LONGITUDE'].mean()), format='%.6f')

    user_input['TIME'] = st.number_input('Time (HHMM or numeric time)', min_value=0, max_value=2359, value=1200)

    if ordinal_cols:
        invage_choices = ['0 to 4', '5 to 9', '10 to 14', '15 to 19', '20 to 24', '25 to 29', '30 to 34', '35 to 39', '40 to 44', '45 to 49', '50 to 54', '55 to 59', '60 to 64', '65 to 69', '70 to 74', '75 to 79', '80 to 84', '85 to 89', '90 to 94', '95 to 99', 'Over 95', 'unknown']
        user_input['INVAGE'] = st.selectbox('INVAGE', options=invage_choices, index=len(invage_choices) - 1)

    for col in categorical_cols:
        choices = sorted(raw_features[col].dropna().unique().tolist())
        user_input[col] = st.selectbox(col, options=choices, index=0)

    for col in numerical_cols:
        if col not in ['LATITUDE', 'LONGITUDE', 'TIME', 'year', 'month', 'day', 'hour']:
            user_input[col] = st.number_input(f'{col}', value=float(raw_features[col].mean()))

    if st.button('Predict Severity'):
        input_df = pd.DataFrame([user_input])
        input_df = input_df.reindex(columns=feature_columns, fill_value=np.nan)

        processed_input = preprocessor.transform(input_df)

        st.subheader('Model predictions')
        model_predictions = {}
        for name, model in trained_models.items():
            pred = model.predict(processed_input)[0]
            proba = model.predict_proba(processed_input)[0] if hasattr(model, 'predict_proba') else np.array([0.5, 0.5])
            score = float(proba[1]) if len(proba) > 1 else float(proba[0])
            label = 'FATAL' if pred == 1 else 'NON-FATAL'
            model_predictions[name] = {'label': label, 'probability': score}
            st.write(f"**{name}**: {label} ({score * 100:.1f}% fatal probability)")

        votes = [1 if value['label'] == 'FATAL' else 0 for value in model_predictions.values()]
        ensemble = 1 if sum(votes) >= (len(votes) / 2) else 0
        ensemble_label = 'FATAL' if ensemble == 1 else 'NON-FATAL'
        st.success(f'### Final ensemble prediction: {ensemble_label}')

with metrics_tab:
    st.subheader('Model performance on held-out test set')
    summary = []
    for name, values in metrics.items():
        summary.append({
            'Model': name,
            'Accuracy': round(values['accuracy'], 4),
            'Precision': round(values['precision'], 4),
            'Recall': round(values['recall'], 4),
            'F1': round(values['f1'], 4),
        })

    st.dataframe(pd.DataFrame(summary))

    for name, values in metrics.items():
        st.markdown(f'### {name}')
        st.write(values['confusion_matrix'])

st.sidebar.markdown('---')
st.sidebar.info(
    '📌 This app predicts Toronto collision severity using machine learning models trained on historical collision data. '
    'The pipeline is trained in stages so you can track the preparation and evaluation process.'
)
