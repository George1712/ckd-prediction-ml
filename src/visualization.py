
"""
General-purpose visualization utilities.

These functions work with different datasets and do not depend
on CKD-specific column names.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def get_column_types(df):
    """
    Identify numerical and categorical columns automatically.

    Returns:
        numerical_columns: list of numerical column names
        categorical_columns: list of categorical column names
    """

    numerical_columns = df.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_columns = df.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    # Include other columns such as datetime as categorical for now
    remaining_columns = [
        col for col in df.columns
        if col not in numerical_columns
        and col not in categorical_columns
    ]

    categorical_columns.extend(remaining_columns)

    return numerical_columns, categorical_columns


def get_available_charts(df):
    """
    Return chart types supported by the current dataset.
    """

    numerical_columns, categorical_columns = get_column_types(df)

    charts = []

    if numerical_columns:
        charts.extend([
            "Histogram",
            "Box Plot"
        ])

    if categorical_columns:
        charts.append("Count Plot")

    if len(numerical_columns) >= 2:
        charts.extend([
            "Scatter Plot",
            "Correlation Heatmap"
        ])

    if numerical_columns and categorical_columns:
        charts.append("Box Plot by Category")

    return charts


def create_chart(
    df,
    chart_type,
    x_column=None,
    y_column=None,
    hue_column=None
):
    """
    Create a visualization based on the selected chart type
    and columns.

    Args:
        df: Input pandas DataFrame
        chart_type: Selected chart type
        x_column: Column for the X axis
        y_column: Column for the Y axis
        hue_column: Optional category column for grouping

    Returns:
        Matplotlib Figure object
    """

    if df is None or df.empty:
        raise ValueError("The dataset is empty.")

    # Work on a copy to avoid modifying the original dataset
    data = df.copy()

    # Remove rows that are completely empty
    data.dropna(how="all", inplace=True)

    if data.empty:
        raise ValueError("No data available for visualization.")

    sns.set_theme(style="whitegrid")

    fig, ax = plt.subplots(figsize=(10, 6))

    try:

        if chart_type == "Histogram":

            if x_column not in data.columns:
                raise ValueError("Please select a valid column.")

            data[x_column] = pd.to_numeric(
                data[x_column], errors="coerce"
            )

            data = data.dropna(subset=[x_column])

            if data.empty:
                raise ValueError(
                    "The selected column contains no numerical values."
                )

            sns.histplot(
                data=data,
                x=x_column,
                bins=20,
                kde=True,
                ax=ax
            )

            ax.set_title(f"Distribution of {x_column}")
            ax.set_xlabel(x_column)
            ax.set_ylabel("Frequency")

        elif chart_type == "Count Plot":

            if x_column not in data.columns:
                raise ValueError("Please select a valid column.")

            sns.countplot(
                data=data,
                x=x_column,
                order=data[x_column].value_counts().index,
                ax=ax
            )

            ax.set_title(f"Count of Categories in {x_column}")
            ax.set_xlabel(x_column)
            ax.set_ylabel("Count")

            ax.tick_params(axis="x", rotation=45)

        elif chart_type == "Box Plot":

            if x_column not in data.columns:
                raise ValueError("Please select a valid column.")

            data[x_column] = pd.to_numeric(
                data[x_column], errors="coerce"
            )

            data = data.dropna(subset=[x_column])

            if data.empty:
                raise ValueError(
                    "The selected column contains no numerical values."
                )

            sns.boxplot(
                data=data,
                y=x_column,
                ax=ax
            )

            ax.set_title(f"Box Plot of {x_column}")
            ax.set_ylabel(x_column)

        elif chart_type == "Scatter Plot":

            if x_column not in data.columns or y_column not in data.columns:
                raise ValueError("Please select two valid columns.")

            data[x_column] = pd.to_numeric(
                data[x_column], errors="coerce"
            )

            data[y_column] = pd.to_numeric(
                data[y_column], errors="coerce"
            )

            data = data.dropna(subset=[x_column, y_column])

            if data.empty:
                raise ValueError(
                    "The selected columns contain no valid numerical pairs."
                )

            sns.scatterplot(
                data=data,
                x=x_column,
                y=y_column,
                hue=hue_column if hue_column in data.columns else None,
                ax=ax
            )

            ax.set_title(f"{x_column} vs {y_column}")

        elif chart_type == "Correlation Heatmap":

            numerical_columns, _ = get_column_types(data)

            if len(numerical_columns) < 2:
                raise ValueError(
                    "At least two numerical columns are required."
                )

            correlation = data[numerical_columns].corr()

            sns.heatmap(
                correlation,
                annot=True,
                cmap="coolwarm",
                fmt=".2f",
                ax=ax
            )

            ax.set_title("Correlation Heatmap")

        elif chart_type == "Box Plot by Category":

            if x_column not in data.columns or y_column not in data.columns:
                raise ValueError("Please select valid columns.")

            data[y_column] = pd.to_numeric(
                data[y_column], errors="coerce"
            )

            data = data.dropna(subset=[x_column, y_column])

            if data.empty:
                raise ValueError(
                    "No valid data available for the selected columns."
                )

            sns.boxplot(
                data=data,
                x=x_column,
                y=y_column,
                ax=ax
            )

            ax.set_title(f"{y_column} by {x_column}")
            ax.tick_params(axis="x", rotation=45)

        else:
            raise ValueError(f"Unsupported chart type: {chart_type}")

        fig.tight_layout()

        return fig

    except Exception:
        plt.close(fig)
        raise
