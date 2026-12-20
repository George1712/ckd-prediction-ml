"""Reusable model selection and evaluation utilities for classification."""

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import (
    RandomForestClassifier,
)
from sklearn.linear_model import (
    LogisticRegression,
)
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier


class LabelEncodedClassifier(ClassifierMixin, BaseEstimator):
    """Adapt classifiers that require integer target labels."""

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y):
        self.label_encoder_ = LabelEncoder()
        encoded_target = self.label_encoder_.fit_transform(y)
        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(X, encoded_target)
        self.classes_ = self.label_encoder_.classes_
        return self

    def predict(self, X):
        encoded_predictions = np.asarray(self.estimator_.predict(X))
        return self.label_encoder_.inverse_transform(
            encoded_predictions.reshape(-1).astype(int)
        )

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)


def split_data(
    df,
    target_column="class",
    test_size=0.2,
    random_state=42,
):
    """Split features and target while preserving class proportions."""
    if df is None or df.empty:
        raise ValueError("The dataset is empty.")
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' does not exist.")

    data = df.dropna(subset=[target_column]).copy()
    if data.empty:
        raise ValueError("No rows remain after removing missing target values.")

    X = data.drop(columns=[target_column])
    y = data[target_column]
    if X.shape[1] == 0:
        raise ValueError("No feature columns are available.")
    if y.nunique() < 2:
        raise ValueError("At least two target classes are required.")

    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )


def build_classifiers(random_state=42):
    """Create diverse classifiers for already-preprocessed feature data."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=random_state,
        ),
        "Linear SVM": LinearSVC(
            class_weight="balanced",
            random_state=random_state,
        ),
        "K-Nearest Neighbors": KNeighborsClassifier(weights="distance"),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=1,
        ),
        "XGBoost": LabelEncodedClassifier(
            XGBClassifier(
                n_estimators=300,
                max_depth=3,
                learning_rate=0.05,
                subsample=0.9,
                colsample_bytree=0.9,
                objective="binary:logistic",
                eval_metric="logloss",
                random_state=random_state,
                n_jobs=1,
                verbosity=0,
            )
        ),
    }


def compare_models(models, X_train, y_train, cv=5, random_state=42, n_jobs=-1):
    """Compare classifiers with stratified cross-validation on training data."""
    if not models:
        raise ValueError("At least one model is required.")
    if X_train is None or len(X_train) == 0:
        raise ValueError("Training features are empty.")
    if y_train is None or len(y_train) == 0:
        raise ValueError("Training target is empty.")
    if cv < 2:
        raise ValueError("Cross-validation requires at least two folds.")
    if len(X_train) != len(y_train):
        raise ValueError("Training features and target have different lengths.")
    if y_train.value_counts().min() < cv:
        raise ValueError("Each class must contain at least one sample per fold.")

    cross_validator = StratifiedKFold(
        n_splits=cv,
        shuffle=True,
        random_state=random_state,
    )
    scoring = {
        "accuracy": "accuracy",
        "balanced_accuracy": "balanced_accuracy",
        "precision_macro": "precision_macro",
        "recall_macro": "recall_macro",
        "f1_macro": "f1_macro",
    }
    results = []

    for name, model in models.items():
        scores = cross_validate(
            model,
            X_train,
            y_train,
            cv=cross_validator,
            scoring=scoring,
            n_jobs=n_jobs,
            error_score="raise",
        )
        row = {"model": name}
        for metric in scoring:
            row[f"cv_{metric}_mean"] = scores[f"test_{metric}"].mean()
            row[f"cv_{metric}_std"] = scores[f"test_{metric}"].std()
        results.append(row)

    return pd.DataFrame(results).sort_values(
        "cv_f1_macro_mean",
        ascending=False,
        ignore_index=True,
    )


def evaluate_model(model, X_train, y_train, X_test, y_test):
    """Fit a fresh model and return holdout metrics, report, and confusion matrix."""
    if X_train is None or len(X_train) == 0:
        raise ValueError("Training features are empty.")
    if y_train is None or len(y_train) == 0:
        raise ValueError("Training target is empty.")
    if len(X_train) != len(y_train):
        raise ValueError("Training features and target have different lengths.")
    if len(X_test) != len(y_test):
        raise ValueError("Test features and target have different lengths.")
    if len(X_test) == 0:
        raise ValueError("Test data is empty.")

    fitted_model = clone(model)
    fitted_model.fit(X_train, y_train)
    predictions = fitted_model.predict(X_test)
    labels = fitted_model.classes_
    label_names = [str(label) for label in labels]

    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "balanced_accuracy": balanced_accuracy_score(y_test, predictions),
        "precision_macro": precision_score(
            y_test, predictions, average="macro", zero_division=0
        ),
        "recall_macro": recall_score(
            y_test, predictions, average="macro", zero_division=0
        ),
        "f1_macro": f1_score(
            y_test, predictions, average="macro", zero_division=0
        ),
    }
    report = pd.DataFrame(
        classification_report(
            y_test,
            predictions,
            labels=labels,
            target_names=label_names,
            output_dict=True,
            zero_division=0,
        )
    ).transpose()
    matrix = pd.DataFrame(
        confusion_matrix(y_test, predictions, labels=labels),
        index=pd.Index(label_names, name="Actual"),
        columns=pd.Index(label_names, name="Predicted"),
    )

    return fitted_model, metrics, report, matrix
