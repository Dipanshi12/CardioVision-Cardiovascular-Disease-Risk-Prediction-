
from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

warnings.filterwarnings("ignore")

# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Cardio Vision | Risk Analysis",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# 2. FILE PATHS
# --------------------------------------------------

BASE_DIR = Path.cwd()

DATA_PATH = BASE_DIR / "cardiovascular_disease_cleaned.csv"
MODEL_PATH = BASE_DIR / "cardio_vision_model.joblib"
FEATURES_PATH = BASE_DIR / "cardio_vision_features.json"

# --------------------------------------------------
# 3. CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>
    .main-title {
        font-size: 38px;
        font-weight: 750;
        color: #D62839;
        margin-bottom: 0;
    }

    .subtitle {
        color: #667085;
        font-size: 16px;
        margin-bottom: 25px;
    }

    .section-title {
        color: #D62839;
        font-size: 23px;
        font-weight: 650;
    }

    div[data-testid="stMetric"] {
        background-color: rgba(214, 40, 57, 0.06);
        border: 1px solid rgba(214, 40, 57, 0.18);
        padding: 15px;
        border-radius: 12px;
    }

    .notice {
        background-color: rgba(214, 40, 57, 0.07);
        padding: 14px;
        border-radius: 10px;
        border-left: 4px solid #D62839;
    }
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# 4. LOAD DATA AND MODEL
# --------------------------------------------------

@st.cache_data
def load_dataset(path, modified_time):
    return pd.read_csv(path)


@st.cache_resource
def load_model(path, modified_time):
    return joblib.load(path)


@st.cache_data
def load_features(path, modified_time):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


if not DATA_PATH.exists():
    st.error(f"Dataset not found: {DATA_PATH}")
    st.info("Place cardiovascular_disease_cleaned.csv in the same folder as app.py.")
    st.stop()

df = load_dataset(str(DATA_PATH), DATA_PATH.stat().st_mtime)

TARGET = "Cardiovascular_Disease"

if TARGET not in df.columns:
    st.error(
        f"Target column '{TARGET}' was not found. "
        f"Available columns: {', '.join(df.columns)}"
    )
    st.stop()

# Model is optional for the analytics pages.
model = None
feature_names = []

if MODEL_PATH.exists() and FEATURES_PATH.exists():
    try:
        model = load_model(
            str(MODEL_PATH), MODEL_PATH.stat().st_mtime
        )
        feature_names = load_features(
            str(FEATURES_PATH), FEATURES_PATH.stat().st_mtime
        )
    except Exception as error:
        st.warning(f"Could not load the prediction model: {error}")
else:
    st.warning(
        "Model files were not found. Analytics pages are available, "
        "but prediction requires the saved model and feature JSON files."
    )

# --------------------------------------------------
# 5. HELPER FUNCTIONS
# --------------------------------------------------

def find_column(options):
    """Return the first matching column, ignoring case."""
    lookup = {str(col).lower(): col for col in df.columns}

    for option in options:
        if option.lower() in lookup:
            return lookup[option.lower()]

    return None


def display_label(value):
    if pd.isna(value):
        return "Missing"
    return str(value)


def get_disease_label(value):
    """Convert common binary target values into readable labels."""
    if pd.isna(value):
        return "Missing"

    text_value = str(value).strip().lower()

    if text_value in {"1", "1.0", "yes", "true", "present", "disease"}:
        return "Disease Present"

    if text_value in {"0", "0.0", "no", "false", "absent", "no disease"}:
        return "No Disease"

    return str(value)


age_col = find_column(["Age"])
gender_col = find_column(["Gender", "Sex"])
risk_col = find_column(["Risk_Score"])
bmi_col = find_column(["BMI"])
chol_col = find_column(["Cholesterol"])
bp_col = find_column([
    "Systolic_BP", "Systolic_Blood_Pressure", "Blood_Pressure"
])

# --------------------------------------------------
# 6. SIDEBAR NAVIGATION
# --------------------------------------------------

st.sidebar.title("❤️ Cardio Vision")
st.sidebar.caption("Cardiovascular Risk Analysis")

page = st.sidebar.radio(
    "Navigate",
    [
        "Project Overview",
        "Patient Analytics",
        "Risk Prediction",
        "About Project"
    ]
)

st.sidebar.divider()
st.sidebar.caption("Academic project | Educational use only")

# --------------------------------------------------
# 7. PROJECT OVERVIEW
# --------------------------------------------------

if page == "Project Overview":

    st.markdown(
        '<p class="main-title">Cardio Vision</p>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<p class="subtitle">'
        'Cardiovascular Disease Risk Prediction and Data Analysis'
        '</p>',
        unsafe_allow_html=True
    )

    st.markdown(
        "Explore the dataset, examine patterns, and use the trained "
        "machine-learning model for experimental predictions."
    )

    total_records = len(df)
    total_features = len(df.columns)
    missing_cells = int(df.isna().sum().sum())
    duplicate_rows = int(df.duplicated().sum())

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Patient Records", f"{total_records:,}")
    col2.metric("Dataset Columns", total_features)
    col3.metric("Missing Cells", f"{missing_cells:,}")
    col4.metric("Duplicate Rows", f"{duplicate_rows:,}")

    st.divider()

    left, right = st.columns(2)

    with left:
        st.subheader("Disease Class Distribution")

        target_values = (
            df[TARGET]
            .fillna("Missing")
            .astype(str)
            .map(get_disease_label)
        )

        target_counts = (
            target_values.value_counts()
            .rename_axis("Disease Status")
            .reset_index(name="Patient Count")
        )

        fig = px.pie(
            target_counts,
            names="Disease Status",
            values="Patient Count",
            hole=0.45,
            title="Distribution of Cardiovascular Disease Status",
            color_discrete_sequence=["#D62839", "#457B9D", "#A8DADC"]
        )
        fig.update_layout(legend_title_text="Status")
        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("Dataset Preview")
        st.dataframe(df.head(10), use_container_width=True)

    st.subheader("Descriptive Statistics")
    st.dataframe(
        df.describe(include="all").transpose(),
        use_container_width=True
    )

    st.download_button(
        "Download Dataset CSV",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="cardio_vision_dataset.csv",
        mime="text/csv"
    )

# --------------------------------------------------
# 8. PATIENT ANALYTICS
# --------------------------------------------------

elif page == "Patient Analytics":

    st.markdown(
        '<p class="main-title">Patient Analytics</p>',
        unsafe_allow_html=True
    )
    st.markdown(
        "Filter records and explore patterns in the available dataset."
    )

    filtered_df = df.copy()

    # Disease filter
    st.sidebar.subheader("Analytics Filters")

    disease_options = list(pd.unique(
        filtered_df[TARGET].dropna()
    ))

    selected_disease = st.sidebar.multiselect(
        "Cardiovascular Disease Status",
        options=disease_options,
        default=disease_options
    )

    filtered_df = filtered_df[
        filtered_df[TARGET].isin(selected_disease)
    ]

    # Age filter
    if age_col and pd.api.types.is_numeric_dtype(filtered_df[age_col]):
        min_age = int(filtered_df[age_col].min())
        max_age = int(filtered_df[age_col].max())

        if min_age < max_age:
            age_range = st.sidebar.slider(
                "Age Range",
                min_value=min_age,
                max_value=max_age,
                value=(min_age, max_age)
            )

            filtered_df = filtered_df[
                filtered_df[age_col].between(
                    age_range[0], age_range[1]
                )
            ]

    st.metric("Filtered Patient Records", f"{len(filtered_df):,}")

    if filtered_df.empty:
        st.warning("No records match the selected filters.")
        st.stop()

    col1, col2 = st.columns(2)

    with col1:
        if age_col and pd.api.types.is_numeric_dtype(filtered_df[age_col]):
            st.subheader("Age Distribution")

            fig = px.histogram(
                filtered_df,
                x=age_col,
                color=TARGET,
                nbins=25,
                barmode="overlay",
                opacity=0.75,
                title="Patient Age Distribution"
            )
            st.plotly_chart(fig, use_container_width=True)

        elif gender_col:
            st.subheader("Gender Distribution")

            gender_data = (
                filtered_df[gender_col]
                .fillna("Missing")
                .astype(str)
                .value_counts()
                .rename_axis("Gender")
                .reset_index(name="Count")
            )

            fig = px.bar(
                gender_data,
                x="Gender",
                y="Count",
                title="Patients by Gender"
            )
            st.plotly_chart(fig, use_container_width=True)

    with col2:
        if gender_col:
            st.subheader("Disease Status by Gender")

            gender_data = (
                filtered_df.groupby(
                    [gender_col, TARGET], dropna=False
                )
                .size()
                .reset_index(name="Patient Count")
            )

            fig = px.bar(
                gender_data,
                x=gender_col,
                y="Patient Count",
                color=TARGET,
                barmode="group",
                title="Disease Status Across Gender Groups"
            )
            st.plotly_chart(fig, use_container_width=True)

        elif chol_col and pd.api.types.is_numeric_dtype(filtered_df[chol_col]):
            st.subheader("Cholesterol by Disease Status")

            fig = px.box(
                filtered_df,
                x=TARGET,
                y=chol_col,
                title="Cholesterol Distribution by Target"
            )
            st.plotly_chart(fig, use_container_width=True)

    st.subheader("Numeric Feature Correlation")

    numeric_df = filtered_df.select_dtypes(include=np.number)

    if numeric_df.shape[1] >= 2:
        correlation = numeric_df.corr()

        fig = px.imshow(
            correlation,
            text_auto=".2f",
            aspect="auto",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            title="Correlation Heatmap"
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Not enough numeric columns for a correlation heatmap.")

    st.subheader("Filtered Patient Records")
    st.dataframe(filtered_df, use_container_width=True)

    st.download_button(
        "Download Filtered Records",
        data=filtered_df.to_csv(index=False).encode("utf-8"),
        file_name="cardio_vision_filtered_records.csv",
        mime="text/csv"
    )

# --------------------------------------------------
# 9. RISK PREDICTION
# --------------------------------------------------

elif page == "Risk Prediction":

    st.markdown(
        '<p class="main-title">Risk Prediction</p>',
        unsafe_allow_html=True
    )
    st.markdown(
        "Enter patient features to obtain a model prediction."
    )

    if model is None or not feature_names:
        st.error(
            "Prediction is unavailable. Ensure both "
            "cardio_vision_model.joblib and "
            "cardio_vision_features.json are present."
        )
        st.stop()

    if not isinstance(feature_names, list) or not feature_names:
        st.error("The feature JSON must contain a non-empty list of feature names.")
        st.stop()

    if not all(isinstance(name, str) for name in feature_names):
        st.error("Feature names in the JSON file must all be strings.")
        st.stop()

    st.info(
        "Use the same input columns that were used to train your model. "
        "The form below uses dataset medians and modes as starting values."
    )

    # Build one input row in the original model feature order.
    input_values = {}
    input_errors = []

    with st.form("prediction_form"):

        st.subheader("Patient Information")

        form_cols = st.columns(2)

        for index, feature in enumerate(feature_names):

            if feature not in df.columns:
                input_errors.append(feature)
                continue

            column = df[feature]
            widget_col = form_cols[index % 2]

            with widget_col:

                if pd.api.types.is_numeric_dtype(column):
                    numeric_values = pd.to_numeric(
                        column, errors="coerce"
                    ).dropna()

                    if numeric_values.empty:
                        default_value = 0.0
                    else:
                        default_value = float(numeric_values.median())

                    value = st.number_input(
                        feature.replace("_", " "),
                        value=default_value,
                        key=f"prediction_{feature}"
                    )

                else:
                    choices = (
                        column.dropna()
                        .astype(str)
                        .unique()
                        .tolist()
                    )

                    if not choices:
                        value = st.text_input(
                            feature.replace("_", " "),
                            key=f"prediction_{feature}"
                        )
                    else:
                        value = st.selectbox(
                            feature.replace("_", " "),
                            options=choices,
                            key=f"prediction_{feature}"
                        )

                input_values[feature] = value

        submitted = st.form_submit_button(
            "Predict Cardiovascular Disease Status",
            type="primary",
            use_container_width=True
        )

    if input_errors:
        st.error(
            "These model input features are missing from the dataset: "
            + ", ".join(input_errors)
        )
        st.info(
            "Check that the saved feature JSON and cleaned dataset "
            "come from the same model-training workflow."
        )

    elif submitted:

        try:
            input_df = pd.DataFrame(
                [input_values],
                columns=feature_names
            )

            prediction = model.predict(input_df)[0]

            st.divider()
            st.subheader("Prediction Result")

            st.write("**Predicted class:**", str(prediction))

            readable_prediction = get_disease_label(prediction)

            if readable_prediction == "Disease Present":
                st.error(
                    "The model classified this input as "
                    "Disease Present."
                )
            elif readable_prediction == "No Disease":
                st.success(
                    "The model classified this input as No Disease."
                )
            else:
                st.info(
                    f"The model returned class: {prediction}"
                )

            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(input_df)[0]
                classes = model.classes_

                probability_df = pd.DataFrame({
                    "Class": [str(c) for c in classes],
                    "Predicted Probability": probabilities
                })

                probability_df["Predicted Probability (%)"] = (
                    probability_df["Predicted Probability"] * 100
                ).round(2)

                st.subheader("Model Probability Estimates")

                fig = px.bar(
                    probability_df,
                    x="Class",
                    y="Predicted Probability (%)",
                    text="Predicted Probability (%)",
                    title="Estimated Probability by Model Class",
                    range_y=[0, 100]
                )
                st.plotly_chart(fig, use_container_width=True)

                st.dataframe(
                    probability_df[
                        ["Class", "Predicted Probability (%)"]
                    ],
                    use_container_width=True
                )

            st.warning(
                "Educational demonstration only. This model is not "
                "a medical diagnostic tool. Do not use its prediction "
                "or probabilities to make healthcare decisions. "
                "Consult a qualified healthcare professional."
            )

        except Exception as error:
            st.error(f"Prediction failed: {error}")
            st.info(
                "Confirm that the model, feature JSON, dataset, and "
                "input columns match the same training pipeline."
            )

# --------------------------------------------------
# 10. ABOUT PROJECT
# --------------------------------------------------

elif page == "About Project":

    st.markdown(
        '<p class="main-title">About Cardio Vision</p>',
        unsafe_allow_html=True
    )

    st.write("""
    **Cardio Vision** is an academic project combining exploratory
    data analysis, interactive visualization, and machine learning.

    ### Project objectives
    - Explore the cardiovascular disease dataset.
    - Understand distributions and relationships between variables.
    - Filter and visualize patient records.
    - Demonstrate a saved machine-learning classification pipeline.

    ### Technologies
    - Python
    - Pandas and NumPy
    - Plotly
    - Streamlit
    - Scikit-learn
    - Joblib

    ### Limitations
    Model performance depends on the quality and representativeness
    of the dataset. Predictions and estimated probabilities are not
    equivalent to clinical risk assessments or medical diagnoses.
    Independent validation and careful checks for data leakage are
    required before any real-world use.
    """)

    st.subheader("Dataset Information")
    st.write(f"Number of records: {len(df):,}")
    st.write(f"Number of columns: {len(df.columns)}")
    st.write(f"Target variable: {TARGET}")

# --------------------------------------------------
# 11. FOOTER
# --------------------------------------------------

st.divider()
st.caption(
    "Cardio Vision | Academic Data Analytics Project | "
    "For educational purposes only"
)
