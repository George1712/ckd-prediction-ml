
"""
General-purpose preprocessing utilities for machine learning datasets.

Supports:
- Numerical and categorical features
- Missing value imputation
- Categorical encoding
- Numerical scaling
- Train/test splitting
- Optional feature selection

Important:
The preprocessing pipeline is fitted on training data only
to avoid data leakage.
"""

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncoder
from sklearn.feature_selection import SelectKBest, f_classif


def build_preprocessor(
    X,
    numerical_imputation="median",
    categorical_imputation="most_frequent",
    scaling="standard"
):
    """
    Build a preprocessing pipeline automatically based on column types.

    Parameters
    ----------
    X : pandas DataFrame
        Feature data without the target column.

    numerical_imputation : str
        Options: mean, median, most_frequent

    categorical_imputation : str
        Options: most_frequent, constant

    scaling : str
        Options: standard, minmax, none

    Returns
    -------
    preprocessor : ColumnTransformer
        Preprocessing transformer.
    """

    numerical_columns = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_columns = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    # Handle any remaining column types as categorical
    remaining_columns = [
        col for col in X.columns
        if col not in numerical_columns
        and col not in categorical_columns
    ]

    categorical_columns.extend(remaining_columns)

    # Numerical processing
    numerical_steps = [
        ("imputer", SimpleImputer(strategy=numerical_imputation))
    ]

    if scaling == "standard":
        numerical_steps.append(
            ("scaler", StandardScaler())
        )

    elif scaling == "minmax":
        numerical_steps.append(
            ("scaler", MinMaxScaler())
        )

    elif scaling != "none":
        raise ValueError(
            "Scaling must be standard, minmax, or none."
        )

    numerical_pipeline = Pipeline(
        steps=numerical_steps
    )

    # Categorical processing
    if categorical_imputation == "most_frequent":

        categorical_imputer = SimpleImputer(
            strategy="most_frequent"
        )

    elif categorical_imputation == "constant":

        categorical_imputer = SimpleImputer(
            strategy="constant",
            fill_value="Unknown"
        )

    else:
        raise ValueError(
            "Categorical imputation must be most_frequent or constant."
        )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", categorical_imputer),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore")
            )
        ]
    )

    # Combine numerical and categorical transformations
    transformers = []

    if numerical_columns:
        transformers.append(
            (
                "numerical",
                numerical_pipeline,
                numerical_columns
            )
        )

    if categorical_columns:
        transformers.append(
            (
                "categorical",
                categorical_pipeline,
                categorical_columns
            )
        )

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop"
    )

    return preprocessor


def prepare_data(
    df,
    target_column,
    test_size=0.2,
    random_state=42,
    numerical_imputation="median",
    categorical_imputation="most_frequent",
    scaling="standard",
    feature_selection=False,
    number_of_features=10
):
    """
    Prepare a dataset for machine learning.

    Steps:
    1. Separate features and target
    2. Remove rows with missing target values
    3. Split into training and testing data
    4. Build preprocessing pipeline
    5. Fit preprocessing on training data only
    6. Transform training and testing data
    7. Optionally apply feature selection

    Returns
    -------
    X_train_processed
    X_test_processed
    y_train
    y_test
    preprocessing_pipeline
    selected_feature_names
    """

    if target_column not in df.columns:
        raise ValueError("Target column does not exist.")

    if df.empty:
        raise ValueError("Dataset is empty.")

    # Remove rows where target is missing
    data = df.dropna(subset=[target_column]).copy()

    if data.empty:
        raise ValueError("No rows remain after removing missing target values.")

    # Separate features from target
    X = data.drop(columns=[target_column])
    y = data[target_column]

    if X.empty or X.shape[1] == 0:
        raise ValueError("No feature columns available.")

    # Split before fitting preprocessing to prevent data leakage
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state
    )

    # Build preprocessing pipeline
    preprocessor = build_preprocessor(
        X_train,
        numerical_imputation=numerical_imputation,
        categorical_imputation=categorical_imputation,
        scaling=scaling
    )

    # Fit on training data and transform both sets
    X_train_processed = preprocessor.fit_transform(X_train)

    X_test_processed = preprocessor.transform(X_test)

    # Get transformed feature names
    feature_names = preprocessor.get_feature_names_out()

    selected_feature_names = feature_names

    # Optional feature selection
    if feature_selection:

        if number_of_features < 1:
            raise ValueError("Number of selected features must be positive.")

        number_of_features = min(
            number_of_features,
            X_train_processed.shape[1]
        )

        selector = SelectKBest(
            score_func=f_classif,
            k=number_of_features
        )

        X_train_processed = selector.fit_transform(
            X_train_processed,
            y_train
        )

        X_test_processed = selector.transform(
            X_test_processed
        )

        selected_feature_names = feature_names[
            selector.get_support()
        ]

        # Save selector alongside the preprocessing transformer
        preprocessing_pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("feature_selector", selector)
            ]
        )

    else:

        preprocessing_pipeline = preprocessor

    return (
        X_train_processed,
        X_test_processed,
        y_train,
        y_test,
        preprocessing_pipeline,
        selected_feature_names
    )
