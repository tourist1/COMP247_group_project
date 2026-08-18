import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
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
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.utils import shuffle

import load_data as ld
import pipeline as pl

st.set_page_config(
    page_title="Toronto Collision Severity Predictor",
    layout="wide",
)

# -----------------------------------------------------------------------------
# IMPORTANT
# This app intentionally mirrors main.py:
# 1) same missing/manual column drops
# 2) same target creation and DATE engineering
# 3) same ColumnTransformer
# 4) same correlation feature selection: >0.95 between features, then <0.10 to y
# 5) same shuffle + stratified 80/20 split
# 6) same five model definitions
# 7) same F1-based threshold selection used by evaluation.py
#
# Streamlit-specific optimization:
# The expensive fitted preprocessors/models are cached with st.cache_resource,
# so changing widgets does NOT retrain the five models.
# -----------------------------------------------------------------------------

CACHE_VERSION = 2
BUNDLE_PATH = Path(__file__).resolve().parent / ".streamlit_cache" / f"model_bundle_v{CACHE_VERSION}.joblib"

MANUAL_DROP_COLUMNS = [
    "OBJECTID",
    "INDEX",
    "ACCNUM",
    "x",
    "y",
    "HOOD_140",
    "NEIGHBOURHOOD_140",
    "NEIGHBOURHOOD_158",
    "OFFSET",
    "STREET1",
    "STREET2",
]

INVAGE_CATEGORIES = [
    "0 to 4", "5 to 9", "10 to 14", "15 to 19", "20 to 24",
    "25 to 29", "30 to 34", "35 to 39", "40 to 44", "45 to 49",
    "50 to 54", "55 to 59", "60 to 64", "65 to 69", "70 to 74",
    "75 to 79", "80 to 84", "85 to 89",
    "Over 95", "unknown",
]


def _best_f1_threshold(y_true, y_scores):
    """Same threshold logic used in evaluation.py."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_scores)
    if len(thresholds) == 0:
        return 0.5

    precision = precision[:-1]
    recall = recall[:-1]
    f1_scores = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision, dtype=float),
        where=(precision + recall) > 0,
    )
    return float(thresholds[int(np.argmax(f1_scores))])


def _build_models():
    """Exact same model definitions as main.py."""
    return {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                class_weight="balanced",
                max_iter=15000,
                random_state=42,
            )),
        ]),
        "Decision Tree": DecisionTreeClassifier(
            class_weight="balanced",
            random_state=42,
        ),
        "Random Forest": RandomForestClassifier(
            class_weight="balanced",
            random_state=42,
        ),
        "SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("model", SVC(
                class_weight="balanced",
                kernel="linear",
                probability=True,
                random_state=42,
            )),
        ]),
        "Neural Network": Pipeline([
            ("scaler", StandardScaler()),
            ("model", MLPClassifier(
                max_iter=500,
                random_state=42,
            )),
        ]),
    }


def _select_correlated_features(X_encoded, y):
    """
    Mirrors main.py section 4.5 exactly.

    Rule 1: for feature pairs with correlation > 0.95, drop the member that has
            the weaker absolute correlation with the target.
    Rule 2: drop remaining features with absolute target correlation < 0.10.
    """
    correlation_matrix = X_encoded.corr()
    upper_triangle = correlation_matrix.where(
        np.triu(np.ones(correlation_matrix.shape), k=1).astype(bool)
    )

    high_corr_to_drop = set()

    for col in upper_triangle.columns:
        high_corr_features = upper_triangle.index[
            upper_triangle[col] > 0.95
        ].tolist()

        corr_col_y = abs(X_encoded[col].corr(y))

        for feature in high_corr_features:
            corr_feat_y = abs(X_encoded[feature].corr(y))

            if corr_col_y < corr_feat_y:
                high_corr_to_drop.add(col)
            else:
                high_corr_to_drop.add(feature)

    X_selected = X_encoded.drop(columns=list(high_corr_to_drop))

    feature_target_corr = X_selected.corrwith(y).abs()
    low_corr_to_drop = feature_target_corr[
        feature_target_corr < 0.10
    ].index.tolist()

    X_selected = X_selected.drop(columns=low_corr_to_drop)

    return X_selected, sorted(high_corr_to_drop), low_corr_to_drop


def _source_columns_for_selected_features(
    selected_feature_columns,
    categorical_cols,
    numerical_cols,
    ordinal_cols,
):
    """Map encoded final features back to their original input columns."""
    sources = []
    all_raw_cols = categorical_cols + numerical_cols + ordinal_cols

    for encoded_name in selected_feature_columns:
        short_name = encoded_name.split("__", 1)[-1]

        # Check longest names first so prefixes such as TRUCK / TRSN_CITY_VEH
        # are not accidentally confused.
        matched = None
        for raw_col in sorted(all_raw_cols, key=len, reverse=True):
            if short_name == raw_col or short_name.startswith(raw_col + "_"):
                matched = raw_col
                break

        if matched and matched not in sources:
            sources.append(matched)

    return sources


@st.cache_resource(show_spinner=False)
def load_and_prepare_data():
    """
    Load a fitted bundle from disk when available; otherwise train it once.

    Two cache layers are used:
    1) st.cache_resource: widget reruns do not retrain inside the same app process.
    2) joblib disk bundle: later Streamlit restarts can load fitted objects instead
       of training all five models again.
    """
    if BUNDLE_PATH.exists():
        try:
            cached_bundle = joblib.load(BUNDLE_PATH)
            if cached_bundle.get("cache_version") == CACHE_VERSION:
                cached_bundle["cache_source"] = "disk"
                return cached_bundle
        except Exception:
            # If the local bundle was created by an incompatible sklearn version
            # or is corrupted, rebuild it safely from the source data.
            pass

    # =========================================
    # 1. Load Data — same as main.py
    # =========================================
    dataframe = ld.load_data()

    missing_percent = dataframe.isnull().mean() * 100
    high_missing_cols = missing_percent[
        missing_percent > 94
    ].index.tolist()
    dataframe = dataframe.drop(columns=high_missing_cols)
    dataframe = dataframe.drop(columns=MANUAL_DROP_COLUMNS)

    # =========================================
    # 2. Target + DATE engineering — same as main.py
    # =========================================
    most_frequent_target = dataframe["ACCLASS"].mode()[0]
    y = dataframe["ACCLASS"].fillna(most_frequent_target).apply(
        lambda x: 1 if str(x).strip() == "Fatal" else 0
    )

    X_raw = dataframe.drop(columns=["ACCLASS"]).copy()
    date_series = pd.to_datetime(X_raw["DATE"])
    X_raw["year"] = date_series.dt.year
    X_raw["month"] = date_series.dt.month
    X_raw["day"] = date_series.dt.day
    X_raw["hour"] = date_series.dt.hour
    X_raw = X_raw.drop(columns=["DATE"])

    # =========================================
    # 3. Feature types — same as main.py
    # =========================================
    ordinal_cols = ["INVAGE"]

    categorical_cols = X_raw.select_dtypes(
        include=["object", "string"]
    ).columns.tolist()
    categorical_cols = [
        col for col in categorical_cols if col not in ordinal_cols
    ]

    numerical_cols = X_raw.select_dtypes(
        include=["int64", "float64"]
    ).columns.tolist()

    # =========================================
    # 4. Preprocessor — same as main.py
    # =========================================
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num_imputer",
                SimpleImputer(strategy="mean"),
                numerical_cols,
            ),
            (
                "categorical_processor",
                Pipeline([
                    ("cat_imputer", SimpleImputer(strategy="most_frequent")),
                    (
                        "onehot",
                        OneHotEncoder(
                            handle_unknown="ignore",
                            sparse_output=False,
                        ),
                    ),
                ]),
                categorical_cols,
            ),
            (
                "ordinal_processor",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    (
                        "ordinal",
                        OrdinalEncoder(
                            categories=[INVAGE_CATEGORIES],
                            handle_unknown="use_encoded_value",
                            unknown_value=-1,
                        ),
                    ),
                ]),
                ordinal_cols,
            ),
        ],
        remainder="passthrough",
    ).set_output(transform="pandas")

    X_encoded = preprocessor.fit_transform(X_raw)

    # =========================================
    # 4.5 Correlation analysis — MISSING IN OLD STREAMLIT APP
    # =========================================
    X_selected, high_corr_dropped, low_corr_dropped = (
        _select_correlated_features(X_encoded, y)
    )
    selected_feature_columns = X_selected.columns.tolist()

    # =========================================
    # 5. Shuffle + stratified split — same as main.py
    # =========================================
    X_selected, y = shuffle(X_selected, y, random_state=42)
    X_selected = X_selected.reset_index(drop=True)
    y = y.reset_index(drop=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X_selected,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    # =========================================
    # 5.5 Models — same as main.py
    # =========================================
    models = _build_models()

    # =========================================
    # 6. Train + evaluate — same threshold logic as evaluation.py
    # =========================================
    trained_models = {}
    metrics = {}
    thresholds = {}

    for name, model in models.items():
        # main.py -> evaluation.py -> pipeline.py does this for EVERY model,
        # including model objects that are already sklearn Pipelines.
        fitted_pipeline = pl.build_pipeline(model)
        fitted_pipeline.fit(X_train, y_train)
        trained_models[name] = fitted_pipeline

        if hasattr(fitted_pipeline, "predict_proba"):
            y_scores = fitted_pipeline.predict_proba(X_test)[:, 1]
        else:
            y_scores = fitted_pipeline.decision_function(X_test)

        best_threshold = _best_f1_threshold(y_test, y_scores)
        thresholds[name] = best_threshold
        y_pred = (y_scores >= best_threshold).astype(int)

        metrics[name] = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, zero_division=0),
            "recall": recall_score(y_test, y_pred, zero_division=0),
            "f1": f1_score(y_test, y_pred, zero_division=0),
            "roc_auc": roc_auc_score(y_test, y_scores),
            "threshold": best_threshold,
            "confusion_matrix": confusion_matrix(y_test, y_pred),
        }

    relevant_input_columns = _source_columns_for_selected_features(
        selected_feature_columns,
        categorical_cols,
        numerical_cols,
        ordinal_cols,
    )

    bundle = {
        "cache_version": CACHE_VERSION,
        "cache_source": "trained",
        "raw_features": X_raw,
        "raw_feature_columns": X_raw.columns.tolist(),
        "preprocessor": preprocessor,
        "encoded_feature_count": X_encoded.shape[1],
        "selected_feature_columns": selected_feature_columns,
        "selected_feature_count": X_selected.shape[1],
        "high_corr_dropped": high_corr_dropped,
        "low_corr_dropped": low_corr_dropped,
        "relevant_input_columns": relevant_input_columns,
        "categorical_cols": categorical_cols,
        "numerical_cols": numerical_cols,
        "ordinal_cols": ordinal_cols,
        "models": trained_models,
        "thresholds": thresholds,
        "metrics": metrics,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
    }

    BUNDLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    try:
        joblib.dump(bundle, BUNDLE_PATH)
    except Exception:
        # The app can still work with Streamlit's in-memory cache if disk writing
        # is unavailable (for example on a read-only deployment).
        pass

    return bundle


def _score_one_model(model, processed_input):
    if hasattr(model, "predict_proba"):
        return float(model.predict_proba(processed_input)[0, 1])
    return float(model.decision_function(processed_input)[0])


def _default_for_raw_column(raw_features, col):
    if col in raw_features.select_dtypes(include=["number"]).columns:
        value = raw_features[col].mean()
        return float(value) if pd.notna(value) else 0.0

    mode = raw_features[col].mode(dropna=True)
    return mode.iloc[0] if not mode.empty else "unknown"


st.title("🚗 Toronto Collision Severity Predictor")
st.markdown(
    "This Streamlit app now uses the **same feature-selection and model logic "
    "as `main.py`**, including correlation filtering and F1-based thresholds."
)

with st.spinner("Loading cached model workflow..."):
    app_data = load_and_prepare_data()

raw_features = app_data["raw_features"]
preprocessor = app_data["preprocessor"]
selected_feature_columns = app_data["selected_feature_columns"]
trained_models = app_data["models"]
thresholds = app_data["thresholds"]
metrics = app_data["metrics"]
relevant_input_columns = app_data["relevant_input_columns"]
categorical_cols = app_data["categorical_cols"]
ordinal_cols = app_data["ordinal_cols"]

cache_message = (
    "loaded from the local fitted bundle"
    if app_data.get("cache_source") == "disk"
    else "trained now and saved for later launches"
)

st.caption(
    f"main.py-equivalent feature path: "
    f"{app_data['encoded_feature_count']} encoded features → "
    f"{app_data['selected_feature_count']} selected features. "
    f"Model cache: {cache_message}."
)

prediction_tab, metrics_tab, logic_tab = st.tabs([
    "🔮 Predict Severity",
    "📊 Model Performance",
    "🧠 main.py Logic",
])

with prediction_tab:
    st.subheader("Enter collision information used by the final selected features")
    st.info(
        "The correlation filter leaves only a small subset of original variables. "
        "The app therefore asks only for inputs that can affect the 14 final features."
    )

    user_values = {}

    for col in relevant_input_columns:
        if col == "INVAGE":
            default_age = _default_for_raw_column(raw_features, col)
            default_index = (
                INVAGE_CATEGORIES.index(default_age)
                if default_age in INVAGE_CATEGORIES
                else len(INVAGE_CATEGORIES) - 1
            )
            user_values[col] = st.selectbox(
                col,
                options=INVAGE_CATEGORIES,
                index=default_index,
            )

        elif col in categorical_cols:
            choices = sorted(
                raw_features[col].dropna().astype(str).unique().tolist()
            )
            default_value = str(_default_for_raw_column(raw_features, col))
            default_index = choices.index(default_value) if default_value in choices else 0
            user_values[col] = st.selectbox(
                col,
                options=choices,
                index=default_index,
            )

        else:
            user_values[col] = st.number_input(
                col,
                value=float(_default_for_raw_column(raw_features, col)),
            )

    if st.button("Predict Severity", type="primary"):
        # Build the complete input row BEFORE creating the DataFrame.
        #
        # Why this matters:
        # Creating every column as np.nan first makes pandas infer float64 for all
        # columns. Assigning a later string such as "Pedestrian Collisions" to a
        # float64 column raises:
        #   TypeError: Invalid value ... for dtype 'float64'
        #
        # Starting from type-correct training defaults preserves categorical/object
        # columns and numerical columns, then we overwrite only the values selected
        # by the user. This also mirrors the schema used to fit the preprocessor.
        input_row = {}
        categorical_input_cols = set(categorical_cols + ordinal_cols)

        for col in app_data["raw_feature_columns"]:
            default_value = _default_for_raw_column(raw_features, col)

            if col in categorical_input_cols:
                input_row[col] = (
                    str(default_value) if pd.notna(default_value) else "unknown"
                )
            else:
                input_row[col] = (
                    float(default_value) if pd.notna(default_value) else 0.0
                )

        # Apply the user's choices before DataFrame dtype inference occurs.
        input_row.update(user_values)
        input_df = pd.DataFrame([input_row])

        # Explicitly preserve the same broad dtypes expected by the fitted
        # ColumnTransformer. This is especially helpful with pandas 2.x/3.x.
        for col in categorical_input_cols:
            if col in input_df.columns:
                input_df[col] = input_df[col].astype("object")

        for col in app_data["numerical_cols"]:
            if col in input_df.columns:
                input_df[col] = pd.to_numeric(input_df[col], errors="coerce")

        encoded_input = preprocessor.transform(input_df)

        # CRITICAL: apply the exact 14-column selection used by main.py.
        processed_input = encoded_input.reindex(
            columns=selected_feature_columns,
            fill_value=0.0,
        )

        st.subheader("Model predictions")
        model_predictions = {}

        for name, model in trained_models.items():
            score = _score_one_model(model, processed_input)
            threshold = thresholds[name]
            pred = int(score >= threshold)
            label = "FATAL" if pred == 1 else "NON-FATAL"

            model_predictions[name] = pred
            st.write(
                f"**{name}**: {label} — score `{score:.4f}`, "
                f"main.py F1 threshold `{threshold:.4f}`"
            )

        votes = list(model_predictions.values())
        ensemble = int(sum(votes) >= 3)
        ensemble_label = "FATAL" if ensemble == 1 else "NON-FATAL"
        st.success(f"### Final ensemble prediction: {ensemble_label}")

with metrics_tab:
    st.subheader("Held-out test performance")

    summary = []
    for name, values in metrics.items():
        summary.append({
            "Model": name,
            "Accuracy": round(values["accuracy"], 4),
            "Precision": round(values["precision"], 4),
            "Recall": round(values["recall"], 4),
            "F1": round(values["f1"], 4),
            "ROC-AUC": round(values["roc_auc"], 4),
            "Best threshold": round(values["threshold"], 4),
        })

    st.dataframe(pd.DataFrame(summary), use_container_width=True)

    for name, values in metrics.items():
        with st.expander(f"{name} confusion matrix"):
            cm = values["confusion_matrix"]
            cm_df = pd.DataFrame(
                cm,
                index=["Actual Non-Fatal", "Actual Fatal"],
                columns=["Predicted Non-Fatal", "Predicted Fatal"],
            )
            st.dataframe(cm_df, use_container_width=True)

with logic_tab:
    st.subheader("What changed from the old Streamlit app?")
    st.markdown(
        f"""
- **Same correlation analysis as `main.py`:** {app_data['encoded_feature_count']} encoded features are reduced to **{app_data['selected_feature_count']}**.
- **Same shuffle:** `shuffle(..., random_state=42)` before the split.
- **Same stratified 80/20 split.**
- **Same five model definitions.**
- **Same F1 threshold search as `evaluation.py`**, instead of a hard-coded 0.5 threshold.
- **Cached fitted resources:** Streamlit reruns no longer retrain all five models when you touch a widget.
        """
    )

    st.write("Final selected encoded features:")
    st.code("\n".join(selected_feature_columns))

    st.write(
        f"High-correlation features dropped (> 0.95): "
        f"{len(app_data['high_corr_dropped'])}"
    )
    st.write(
        f"Low target-correlation features dropped (< 0.10): "
        f"{len(app_data['low_corr_dropped'])}"
    )

st.sidebar.markdown("---")
st.sidebar.success(
    "✅ Fixed: Streamlit now mirrors main.py's 405 → 14 correlation feature "
    "selection and uses cached trained models."
)