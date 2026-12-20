from pathlib import Path

import joblib
import streamlit as st
import pandas as pd

from src.visualization import (
    get_column_types,
    get_available_charts,
    create_chart
)

from src.preprocessing import prepare_data


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "ckd_model.joblib"


@st.cache_resource
def load_model_artifact():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Saved model not found at {MODEL_PATH}. "
            "Run notebooks/02_visualization_preprocessing.ipynb and "
            "notebooks/03_modeling_evaluation.ipynb first."
        )
    return joblib.load(MODEL_PATH)


# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="CKD Prediction and Data Explorer",
    page_icon=":material/monitor_heart:",
    layout="wide"
)


# ---------------- CUSTOM UI ----------------

st.markdown("""
<style>
    .block-container {
        padding-top: 3rem;
        padding-bottom: 3rem;
    }

    .main-title {
        font-size: 3.2rem;
        font-weight: 750;
        color: #6C63FF;
        margin-bottom: 0;
    }

    .subtitle {
        color: #8A8FA3;
        font-size: 1.05rem;
        margin-top: 8px;
        margin-bottom: 25px;
    }

    .section-title {
        font-size: 1.4rem;
        font-weight: 650;
        margin-bottom: 10px;
    }

    div[data-testid="stMetric"] {
        background-color: rgba(120, 120, 150, 0.08);
        border: 1px solid rgba(120, 120, 150, 0.15);
        padding: 18px;
        border-radius: 14px;
    }

    div.stButton > button {
        border-radius: 10px;
        font-weight: 600;
        padding: 0.6rem 1.2rem;
    }

    div[data-testid="stFileUploader"] {
        border-radius: 12px;
    }
</style>
""", unsafe_allow_html=True)


# ---------------- HEADER ----------------

st.markdown(
    '<p class="main-title">CKD Prediction & Data Explorer</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtitle">'
    'Predict chronic kidney disease or explore and visualize your data.'
    '</p>',
    unsafe_allow_html=True
)

st.divider()


# ---------------- SIDEBAR ----------------

with st.sidebar:
    selected_page = st.radio(
        "Choose a page",
        ["CKD Prediction", "Data Explorer"],
        index=0,
    )

    st.markdown("---")

if selected_page == "CKD Prediction":
    st.subheader("Patient measurements")
    st.caption(
        "Enter the features selected during model training. "
        "This model is for educational use and is not a medical diagnosis."
    )

    try:
        artifact = load_model_artifact()
    except FileNotFoundError as error:
        st.error(str(error))
        st.stop()

    with st.sidebar:
        st.title("CKD model")
        st.write(f"**Selected algorithm:** {artifact['model_name']}")
        st.metric(
            "Cross-validation macro F1",
            f"{artifact['cv_results'].iloc[0]['cv_f1_macro_mean']:.3f}",
        )
        st.metric("Test accuracy", f"{artifact['test_metrics']['accuracy']:.3f}")
        st.metric("Test macro F1", f"{artifact['test_metrics']['f1_macro']:.3f}")
        if st.button("Reload saved model", icon=":material/refresh:"):
            load_model_artifact.clear()
            st.rerun()

    with st.form("ckd_prediction_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            sod = st.number_input(
                "Sodium (sod)", min_value=100.0, max_value=180.0, value=138.0
            )
            hemo = st.number_input(
                "Hemoglobin (hemo)", min_value=3.0, max_value=20.0, value=13.0
            )
            pcv = st.number_input(
                "Packed cell volume (pcv)", min_value=5.0, max_value=60.0, value=40.0
            )
        with col2:
            rbcc = st.number_input(
                "Red blood cell count (rbcc)", min_value=2.0, max_value=8.0, value=4.5
            )
            sg = st.selectbox(
                "Specific gravity (sg)", [1.005, 1.010, 1.015, 1.020, 1.025], index=3
            )
            al = st.selectbox("Albumin (al)", [0, 1, 2, 3, 4, 5], index=0)
        with col3:
            htn = st.selectbox("Hypertension (htn)", ["no", "yes"])
            dm = st.selectbox("Diabetes mellitus (dm)", ["no", "yes"])

        submitted = st.form_submit_button("Predict", type="primary")

    if submitted:
        input_data = pd.DataFrame(
            [{
                "age": 50.0,
                "bp": 80.0,
                "sg": sg,
                "al": al,
                "su": 0.0,
                "rbc": "normal",
                "pc": "normal",
                "pcc": "notpresent",
                "ba": "notpresent",
                "bgr": 120.0,
                "bu": 40.0,
                "sc": 1.2,
                "sod": sod,
                "pot": 4.5,
                "hemo": hemo,
                "pcv": pcv,
                "wbcc": 8000.0,
                "rbcc": rbcc,
                "htn": htn,
                "dm": dm,
                "cad": "no",
                "appet": "good",
                "pe": "no",
                "ane": "no",
            }],
            columns=artifact["input_columns"],
        )

        try:
            transformed = artifact["preprocessing_pipeline"].transform(input_data)
            if hasattr(transformed, "toarray"):
                transformed = transformed.toarray()
            prediction_input = pd.DataFrame(
                transformed,
                columns=artifact["selected_feature_names"],
            )
            model = artifact["model"]
            prediction = model.predict(prediction_input)[0]

            if str(prediction).strip().lower() == "ckd":
                st.error("Model prediction: **CKD**")
            elif str(prediction).strip().lower() == "notckd":
                st.success("Model prediction: **No CKD**")
            else:
                st.info(f"Predicted class: **{prediction}**")

            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(prediction_input)[0]
                class_index = list(model.classes_).index(prediction)
                st.metric(
                    "Model-estimated probability",
                    f"{probabilities[class_index]:.1%}",
                )
        except (KeyError, ValueError) as error:
            st.error(f"Unable to create a prediction: {error}")

    st.stop()

with st.sidebar:
    st.title("🧭 Data Explorer")
    st.caption("Explore and visualize your data")

    st.markdown("### 📁 Upload Dataset")

    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=["csv"],
        help="Upload a dataset to start exploring."
    )

    st.markdown("---")

    st.caption("Supported format: CSV")
    st.caption("Visualization • Data Exploration")


# ---------------- MAIN APP ----------------

if uploaded_file is None:

    st.info("👋 Welcome! Upload a CSV file from the sidebar to get started.")

    st.markdown("### What can you do?")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("### 📋")
        st.markdown("""
        <div style="font-size: 22px; font-weight: 700;">
            📋 Dataset Overview
        </div>
        """, unsafe_allow_html=True)
        st.caption("Explore rows, columns, data types and a preview.")

    with col2:
        st.markdown("### 📈")
        st.markdown("""
        <div style="font-size: 22px; font-weight: 700;">
            📊 Data Visualization
        </div>
        """, unsafe_allow_html=True)
        st.caption("Create charts and explore patterns in your data.")

    with col3:
        st.markdown("### 🔍")
        st.markdown("""
        <div style="font-size: 22px; font-weight: 700;">
            🔍 Data Exploration
        </div>
        """, unsafe_allow_html=True)
        st.caption("Understand numerical and categorical features.")

else:

    # ---------------- LOAD DATA ----------------

    try:
        df = pd.read_csv(uploaded_file)

    except Exception as error:
        st.error(f"Unable to read the CSV file: {error}")
        st.stop()

    if df.empty or len(df.columns) == 0:
        st.warning("The uploaded dataset is empty.")
        st.stop()

    numerical_columns, categorical_columns = get_column_types(df)

    # ---------------- DATASET HEADER ----------------

    st.markdown(f"### 📂 {uploaded_file.name}")

    st.caption("Your dataset is ready to explore.")

    # ---------------- METRICS ----------------

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Total Rows", f"{df.shape[0]:,}")

    with col2:
        st.metric("Total Columns", df.shape[1])

    with col3:
        st.metric("Numerical Features", len(numerical_columns))

    with col4:
        st.metric("Categorical Features", len(categorical_columns))

    st.divider()

    # ---------------- TABS ----------------

    overview_tab, visualization_tab, preprocessing_tab = st.tabs([
        "📋 Dataset Overview",
        "📊 Visualization",
        "⚙️ Preprocessing"
    ])

    # ---------------- OVERVIEW TAB ----------------

    with overview_tab:

        st.markdown("### Dataset Preview")

        st.dataframe(
            df.head(10),
            use_container_width=True
        )

        st.markdown("### Column Information")

        column_info = pd.DataFrame({
            "Column Name": df.columns,
            "Data Type": df.dtypes.astype(str).values,
            "Missing Values": df.isnull().sum().values,
            "Missing %": (
                df.isnull().mean().values * 100
            ).round(2)
        })

        st.dataframe(
            column_info,
            use_container_width=True,
            hide_index=True
        )

        st.markdown("### Statistical Summary")

        st.dataframe(
            df.describe(include="all").T,
            use_container_width=True
        )

    # ---------------- VISUALIZATION TAB ----------------

    with visualization_tab:

        st.markdown("### 📈 Create a Visualization")

        st.caption(
            "Choose a chart type and select the columns "
            "you want to visualize."
        )

        available_charts = get_available_charts(df)

        if not available_charts:
            st.warning(
                "No suitable charts are available for this dataset."
            )

        else:

            chart_type = st.selectbox(
                "Chart Type",
                available_charts,
                help="Choose the type of visualization."
            )

            x_column = None
            y_column = None
            hue_column = None

            # ---------- HISTOGRAM ----------

            if chart_type == "Histogram":

                if numerical_columns:
                    x_column = st.selectbox(
                        "Numerical Column",
                        numerical_columns
                    )
                else:
                    st.warning(
                        "Histogram requires a numerical column."
                    )

            # ---------- COUNT PLOT ----------

            elif chart_type == "Count Plot":

                if categorical_columns:
                    x_column = st.selectbox(
                        "Categorical Column",
                        categorical_columns
                    )
                else:
                    st.warning(
                        "Count Plot requires a categorical column."
                    )

            # ---------- BOX PLOT ----------

            elif chart_type == "Box Plot":

                if numerical_columns:
                    x_column = st.selectbox(
                        "Numerical Column",
                        numerical_columns
                    )
                else:
                    st.warning(
                        "Box Plot requires a numerical column."
                    )

            # ---------- SCATTER PLOT ----------

            elif chart_type == "Scatter Plot":

                if len(numerical_columns) >= 2:

                    col1, col2 = st.columns(2)

                    with col1:
                        x_column = st.selectbox(
                            "X Axis",
                            numerical_columns
                        )

                    with col2:
                        y_options = [
                            col for col in numerical_columns
                            if col != x_column
                        ]

                        y_column = st.selectbox(
                            "Y Axis",
                            y_options
                        )

                    if categorical_columns:

                        hue_column = st.selectbox(
                            "Color By Category (Optional)",
                            ["None"] + categorical_columns
                        )

                        if hue_column == "None":
                            hue_column = None

                else:
                    st.warning(
                        "Scatter Plot requires at least "
                        "two numerical columns."
                    )

            # ---------- CORRELATION HEATMAP ----------

            elif chart_type == "Correlation Heatmap":

                st.info(
                    "This chart displays the correlations "
                    "between numerical columns."
                )

            # ---------- BOX PLOT BY CATEGORY ----------

            elif chart_type == "Box Plot by Category":

                if numerical_columns and categorical_columns:

                    col1, col2 = st.columns(2)

                    with col1:
                        x_column = st.selectbox(
                            "Category (X Axis)",
                            categorical_columns
                        )

                    with col2:
                        y_column = st.selectbox(
                            "Numerical Feature (Y Axis)",
                            numerical_columns
                        )

                else:
                    st.warning(
                        "This chart requires both numerical "
                        "and categorical columns."
                    )

            # ---------- GENERATE CHART ----------

            st.markdown("---")

            if st.button(
                "✨ Generate Chart",
                type="primary",
                use_container_width=True
            ):

                try:

                    fig = create_chart(
                        df=df,
                        chart_type=chart_type,
                        x_column=x_column,
                        y_column=y_column,
                        hue_column=hue_column
                    )

                    st.markdown("### Visualization Result")

                    st.pyplot(
                        fig,
                        use_container_width=True
                    )

                    st.success(
                        "Visualization generated successfully!"
                    )

                except (ValueError, TypeError, KeyError) as error:

                    st.error(
                        f"Unable to generate chart: {error}"
                    )

                except Exception as error:

                    st.error(
                        f"An unexpected error occurred: {error}"
                    )

    # ---------------- PREPROCESSING TAB ----------------

    with preprocessing_tab:

        st.markdown("### ⚙️ Machine Learning Preprocessing")

        st.caption(
            "Prepare your dataset for machine learning "
            "by handling missing values, encoding categories, "
            "and scaling numerical features."
        )

        st.info(
            "Choose your target column and preprocessing options "
            "to generate training and testing datasets."
        )

        # Target column
        target_column = st.selectbox(
            "Select Target Column",
            df.columns.tolist(),
            help="The column you want your machine learning model to predict."
        )

        st.markdown("### Missing Values")

        col1, col2 = st.columns(2)

        with col1:
            numerical_imputation = st.selectbox(
                "Numerical Imputation",
                ["mean", "median", "most_frequent"],
                index=1
            )

        with col2:
            categorical_imputation = st.selectbox(
                "Categorical Imputation",
                ["most_frequent", "constant"]
            )

        st.markdown("### Feature Scaling")

        scaling = st.selectbox(
            "Scaling Method",
            ["standard", "minmax", "none"],
            format_func=lambda x: {
                "standard": "Standard Scaling",
                "minmax": "Min-Max Scaling",
                "none": "No Scaling"
            }[x]
        )

        st.markdown("### Train / Test Split")

        test_size = st.slider(
            "Test Data Percentage",
            min_value=10,
            max_value=40,
            value=20,
            step=5
        )

        st.markdown("### Feature Selection")

        feature_selection = st.checkbox(
            "Enable Feature Selection",
            help="Select the most important features using ANOVA F-test."
        )

        number_of_features = 10

        if feature_selection:

            number_of_features = st.number_input(
                "Number of Features to Select",
                min_value=1,
                max_value=max(1, df.shape[1] - 1),
                value=min(10, max(1, df.shape[1] - 1))
            )

            st.warning(
                "ANOVA F-test is intended for classification tasks. "
                "Use this option only when your target is categorical."
            )

        st.markdown("---")

        if st.button(
            "🚀 Prepare Dataset",
            type="primary",
            use_container_width=True
        ):

            try:

                if feature_selection and df[target_column].nunique() > 20:
                    st.warning(
                        "Your target has many unique values. "
                        "Make sure it is a classification target "
                        "before using ANOVA feature selection."
                    )

                (
                    X_train_processed,
                    X_test_processed,
                    y_train,
                    y_test,
                    preprocessing_pipeline,
                    selected_feature_names
                ) = prepare_data(
                    df=df,
                    target_column=target_column,
                    test_size=test_size / 100,
                    random_state=42,
                    numerical_imputation=numerical_imputation,
                    categorical_imputation=categorical_imputation,
                    scaling=scaling,
                    feature_selection=feature_selection,
                    number_of_features=int(number_of_features)
                )

                # Convert sparse matrices to dense arrays for display/export
                if hasattr(X_train_processed, "toarray"):
                    X_train_processed = X_train_processed.toarray()

                if hasattr(X_test_processed, "toarray"):
                    X_test_processed = X_test_processed.toarray()

                # Create DataFrames
                X_train_df = pd.DataFrame(
                    X_train_processed,
                    columns=selected_feature_names
                )

                X_test_df = pd.DataFrame(
                    X_test_processed,
                    columns=selected_feature_names
                )

                y_train_df = pd.Series(
                    y_train.reset_index(drop=True),
                    name=target_column
                )

                y_test_df = pd.Series(
                    y_test.reset_index(drop=True),
                    name=target_column
                )

                # Display results
                st.success("Dataset preprocessing completed successfully!")

                col1, col2, col3 = st.columns(3)

                col1.metric("Training Samples", len(X_train_df))
                col2.metric("Testing Samples", len(X_test_df))
                col3.metric("Selected Features", len(selected_feature_names))

                st.markdown("### Processed Training Data")

                train_preview = X_train_df.copy()
                train_preview[target_column] = y_train_df

                st.dataframe(
                    train_preview.head(10),
                    use_container_width=True
                )

                st.markdown("### Processed Testing Data")

                test_preview = X_test_df.copy()
                test_preview[target_column] = y_test_df

                st.dataframe(
                    test_preview.head(10),
                    use_container_width=True
                )

                st.markdown("### Download Processed Data")

                train_csv = train_preview.to_csv(index=False).encode("utf-8")
                test_csv = test_preview.to_csv(index=False).encode("utf-8")

                col1, col2 = st.columns(2)

                with col1:
                    st.download_button(
                        "⬇️ Download Training Data",
                        train_csv,
                        file_name="processed_train.csv",
                        mime="text/csv",
                        use_container_width=True
                    )

                with col2:
                    st.download_button(
                        "⬇️ Download Testing Data",
                        test_csv,
                        file_name="processed_test.csv",
                        mime="text/csv",
                        use_container_width=True
                    )

            except Exception as error:

                st.error(
                    f"Preprocessing failed: {error}"
                )


# ---------------- FOOTER ----------------

st.divider()

st.caption(
    "Data Explorer | Machine Learning Project | CKD Prediction"
)
