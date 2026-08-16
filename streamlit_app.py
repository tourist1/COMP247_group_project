import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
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
import matplotlib.pyplot as plt
import seaborn as sns

# Import local modules
import load_data as ld
from evaluation import train_and_evaluate_models

# Set page config
st.set_page_config(page_title="Toronto Collision Severity Predictor", layout="wide")

# Title
st.title("🚗 Toronto Collision Severity Predictor")
st.markdown("Predict whether a collision is likely to be **Fatal** or **Non-Fatal**")

# Initialize session state for caching models
if 'models' not in st.session_state:
    st.session_state.models = None
    st.session_state.preprocessor = None
    st.session_state.feature_names = None
    st.session_state.categorical_cols = None
    st.session_state.numerical_cols = None
    st.session_state.ordinal_cols = None

@st.cache_resource
def load_and_prepare_data():
    """Load and prepare data, train models"""
    dataframe = ld.load_data()
    
    # Drop columns with > 94% missing values
    missing_percent = dataframe.isnull().mean() * 100
    high_missing_cols = missing_percent[missing_percent > 94].index.tolist()
    dataframe = dataframe.drop(columns=high_missing_cols)
    
    # Drop unnecessary columns
    dataframe = dataframe.drop(
        columns=['OBJECTID', 'INDEX', 'ACCNUM', 'x', 'y', 'HOOD_140', 
                 'NEIGHBOURHOOD_140', 'NEIGHBOURHOOD_158', 'OFFSET', 'STREET1', 'STREET2'])
    
    # Extract target variable
    most_frequent_target = dataframe['ACCLASS'].mode()[0]
    y = dataframe['ACCLASS'].fillna(most_frequent_target).apply(
        lambda x: 1 if str(x).strip() == 'Fatal' else 0
    )
    
    # Create feature set
    X = dataframe.drop(columns=['ACCLASS'])
    date_series = pd.to_datetime(X["DATE"])
    X["year"] = date_series.dt.year
    X["month"] = date_series.dt.month
    X["day"] = date_series.dt.day
    X["hour"] = date_series.dt.hour
    X = X.drop(columns=['DATE'])
    
    # Identify column types
    ordinal_cols = ["INVAGE"] if "INVAGE" in X.columns else []
    categorical_cols = X.select_dtypes(include=['object', 'string']).columns.tolist()
    categorical_cols = [col for col in categorical_cols if col not in ordinal_cols]
    numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    
    st.write(f"DEBUG: numerical_cols = {numerical_cols}")
    st.write(f"DEBUG: categorical_cols = {categorical_cols}")
    st.write(f"DEBUG: ordinal_cols = {ordinal_cols}")
    
    # Build preprocessor
    imputer = ColumnTransformer(
        transformers=[
            ('num_imputer', SimpleImputer(strategy='mean'), numerical_cols),
            ('categorical_processor', Pipeline([
                ('cat_imputer', SimpleImputer(strategy='most_frequent')),
                ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
            ]), categorical_cols),
            ('ordinal_processor', Pipeline([
                ('imputer', SimpleImputer(strategy='most_frequent')),
                ('ordinal', OrdinalEncoder(
                    categories=[['{} to {}'.format(i, i + 4) for i in range(0, 90, 5)] + ['Over 95', 'unknown']],
                    handle_unknown='use_encoded_value',
                    unknown_value=-1
                ))
            ]), ordinal_cols) if ordinal_cols else ('ordinal_processor_empty', 'passthrough', []),
        ],
        remainder='passthrough').set_output(transform='pandas')
    
    X_processed = imputer.fit_transform(X)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X_processed, y, test_size=0.2, random_state=42)
    
    # Define models with class weight balancing to handle imbalanced dataset
    models = {
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=5000, class_weight='balanced'),
        'Decision Tree': DecisionTreeClassifier(random_state=42, class_weight='balanced'),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced', n_jobs=-1),
        'SVM': SVC(kernel='rbf', probability=True, random_state=42, class_weight='balanced'),
        'Neural Network': MLPClassifier(max_iter=1000, random_state=42, early_stopping=True)
    }
    
    # Train models
    model_results = {}
    trained_pipelines = {}
    
    for name, model in models.items():
        pipeline = Pipeline(steps=[('classifier', model)])
        pipeline.fit(X_train, y_train)
        trained_pipelines[name] = pipeline
        
        y_pred = pipeline.predict(X_test)
        model_results[name] = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1': f1_score(y_test, y_pred),
            'confusion_matrix': confusion_matrix(y_test, y_pred)
        }
    
    return trained_pipelines, model_results, X, imputer, categorical_cols, numerical_cols, ordinal_cols

# Load data and train models
with st.spinner('Loading data and training models...'):
    trained_pipelines, model_results, X_full, preprocessor, categorical_cols, numerical_cols, ordinal_cols = load_and_prepare_data()

st.session_state.models = trained_pipelines
st.session_state.preprocessor = preprocessor
st.session_state.model_results = model_results
st.session_state.X_full = X_full

# Create tabs for different sections
tab1, tab2, tab3 = st.tabs(["🔮 Make Prediction", "📊 Model Performance", "📈 Feature Information"])

with tab1:
    st.header("Make a Collision Severity Prediction")
    
    st.subheader("Enter Collision Details")
    
    # Create a dictionary to store user inputs
    user_input = {}
    
    # Display input fields in columns for better layout
    st.markdown("### Date & Time Information")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        user_input['year'] = st.number_input("Year", min_value=2005, max_value=2025, value=2020)
    with col2:
        user_input['month'] = st.number_input("Month", min_value=1, max_value=12, value=6)
    with col3:
        user_input['day'] = st.number_input("Day", min_value=1, max_value=31, value=15)
    with col4:
        user_input['hour'] = st.number_input("Hour of Day", min_value=0, max_value=23, value=12)
    
    # Location information
    st.markdown("### Location Information")
    col1, col2 = st.columns(2)
    
    with col1:
        user_input['LATITUDE'] = st.number_input("Latitude", value=float(st.session_state.X_full['LATITUDE'].mean()), 
                                                  format="%.6f")
    with col2:
        user_input['LONGITUDE'] = st.number_input("Longitude", value=float(st.session_state.X_full['LONGITUDE'].mean()), 
                                                   format="%.6f")
    
    # Time feature
    st.markdown("### Time Details")
    user_input['TIME'] = st.text_input("Time (HH:MM format)", value="12:00")
    
    # Involved person age
    st.markdown("### Participant Information")
    user_input['INVAGE'] = st.selectbox("Involved Person Age", 
                                        options=['0 to 4', '5 to 9', '10 to 14', '15 to 19', '20 to 24', 
                                               '25 to 29', '30 to 34', '35 to 39', '40 to 44', '45 to 49',
                                               '50 to 54', '55 to 59', '60 to 64', '65 to 69', '70 to 74',
                                               '75 to 79', '80 to 84', '85 to 89', 'Over 95', 'unknown'])
    
    # Add categorical features dynamically
    if categorical_cols:
        st.markdown("### Incident Details")
        for i, col in enumerate(categorical_cols[:3]):  # Show first 3 categorical columns
            unique_vals = sorted(st.session_state.X_full[col].dropna().unique().tolist())
            if unique_vals:
                user_input[col] = st.selectbox(f"{col}", options=unique_vals, key=f"cat_{col}")
    
    # Create input dataframe with all features
    if st.button("🔍 Predict Collision Severity", key="predict_btn"):
        try:
            # Prepare input data with all required columns from the training data
            input_dict = {}
            
            # Add the user inputs first
            for key in ['year', 'month', 'day', 'hour', 'INVAGE', 'LATITUDE', 'LONGITUDE', 'TIME']:
                if key in user_input:
                    input_dict[key] = [user_input[key]]
            
            # Add categorical features
            for col in categorical_cols:
                if col in user_input:
                    input_dict[col] = [user_input[col]]
                else:
                    # Use mode from training data if not provided
                    input_dict[col] = [st.session_state.X_full[col].mode()[0] if len(st.session_state.X_full[col].mode()) > 0 else st.session_state.X_full[col].dropna().iloc[0]]
            
            # Add numerical features with defaults from training data
            for col in numerical_cols:
                if col not in ['year', 'month', 'day', 'hour']:  # Skip already added
                    input_dict[col] = [st.session_state.X_full[col].mean()]
            
            input_df = pd.DataFrame(input_dict)
            
            # Preprocess input
            processed_input = preprocessor.transform(input_df)
            
            # Make predictions
            st.subheader("📋 Prediction Results")
            
            predictions_col1, predictions_col2 = st.columns(2)
            
            with predictions_col1:
                st.write("### Individual Model Predictions:")
                for model_name, pipeline in trained_pipelines.items():
                    pred = pipeline.predict(processed_input)[0]
                    if hasattr(pipeline, 'predict_proba'):
                        proba = pipeline.predict_proba(processed_input)[0]
                    else:
                        proba = [0.5, 0.5]  # Default for models without predict_proba
                    
                    severity = "🔴 **FATAL**" if pred == 1 else "🟢 **NON-FATAL**"
                    confidence = max(proba) * 100
                    
                    st.write(f"**{model_name}**: {severity}")
                    st.progress(confidence / 100)
                    st.caption(f"Confidence: {confidence:.1f}%")
            
            with predictions_col2:
                st.write("### Ensemble Prediction:")
                # Ensemble prediction (majority vote)
                all_predictions = [pipeline.predict(processed_input)[0] for pipeline in trained_pipelines.values()]
                ensemble_pred = 1 if sum(all_predictions) >= len(all_predictions) / 2 else 0
                ensemble_severity = "🔴 **FATAL**" if ensemble_pred == 1 else "🟢 **NON-FATAL**"
                
                st.metric("Ensemble Result", ensemble_severity)
                st.info(f"Voted as Fatal: {sum(all_predictions)}/{len(all_predictions)} models")
        
        except Exception as e:
            st.error(f"Error making prediction: {str(e)}")
            st.error(f"Debug info - Required columns: {[col for col in st.session_state.X_full.columns]}")

with tab2:
    st.header("Model Performance Comparison")
    
    if st.session_state.model_results:
        # Create performance metrics dataframe
        metrics_df = pd.DataFrame({
            'Model': list(st.session_state.model_results.keys()),
            'Accuracy': [v['accuracy'] for v in st.session_state.model_results.values()],
            'Precision': [v['precision'] for v in st.session_state.model_results.values()],
            'Recall': [v['recall'] for v in st.session_state.model_results.values()],
            'F1-Score': [v['f1'] for v in st.session_state.model_results.values()],
        })
        
        st.subheader("Performance Metrics")
        st.dataframe(metrics_df, use_container_width=True)
        
        # Visualize metrics
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Accuracy Comparison")
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.barh(metrics_df['Model'], metrics_df['Accuracy'], color='skyblue')
            ax.set_xlabel('Accuracy')
            ax.set_xlim(0, 1)
            st.pyplot(fig)
        
        with col2:
            st.subheader("F1-Score Comparison")
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.barh(metrics_df['Model'], metrics_df['F1-Score'], color='lightcoral')
            ax.set_xlabel('F1-Score')
            ax.set_xlim(0, 1)
            st.pyplot(fig)
        
        # Confusion matrices
        st.subheader("Confusion Matrices")
        cols = st.columns(2)
        for idx, (model_name, results) in enumerate(st.session_state.model_results.items()):
            if idx % 2 == 0:
                col = cols[0]
            else:
                col = cols[1]
            
            with col:
                cm = results['confusion_matrix']
                fig, ax = plt.subplots(figsize=(6, 4))
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax, 
                           xticklabels=['Non-Fatal', 'Fatal'], 
                           yticklabels=['Non-Fatal', 'Fatal'])
                ax.set_title(f"{model_name}\nConfusion Matrix")
                ax.set_ylabel('True Label')
                ax.set_xlabel('Predicted Label')
                st.pyplot(fig)

with tab3:
    st.header("Feature Information")
    
    st.subheader("Numerical Features")
    st.write(f"**Count**: {len(numerical_cols)}")
    st.write(f"**Features**: {', '.join(numerical_cols)}")
    
    # Show statistics
    if numerical_cols:
        st.dataframe(st.session_state.X_full[numerical_cols].describe())
    
    st.subheader("Categorical Features")
    st.write(f"**Count**: {len(categorical_cols)}")
    st.write(f"**Features**: {', '.join(categorical_cols)}")
    
    st.subheader("Ordinal Features")
    st.write(f"**Features**: {', '.join(ordinal_cols)}")

st.sidebar.markdown("---")
st.sidebar.info(
    "📌 This app predicts Toronto collision severity using machine learning models trained on historical collision data. "
    "Models are retrained with fresh data on each session."
)
