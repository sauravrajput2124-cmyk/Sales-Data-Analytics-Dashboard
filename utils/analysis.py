
import pandas as pd


def get_numeric_columns(df):
    """Get all numeric columns."""
    return df.select_dtypes(include="number").columns.tolist()


def get_categorical_columns(df):
    """Get non-numeric and non-date columns."""
    return [
        col for col in df.columns
        if not pd.api.types.is_numeric_dtype(df[col])
        and not pd.api.types.is_datetime64_any_dtype(df[col])
    ]


def get_numeric_summary(df):
    """Return descriptive statistics for numeric columns."""
    numeric_cols = get_numeric_columns(df)

    if not numeric_cols:
        return pd.DataFrame()

    return df[numeric_cols].describe().T


def get_correlation(df):
    """Calculate correlations between numeric columns."""
    numeric_cols = get_numeric_columns(df)

    if len(numeric_cols) < 2:
        return pd.DataFrame()

    return df[numeric_cols].corr()


def get_top_categories(df, column, limit=10):
    """Return the most frequent values."""
    return df[column].value_counts(dropna=False).head(limit)


def get_grouped_average(df, category, numeric_column):
    """Calculate average numeric value by category."""
    return (
        df.groupby(category, dropna=False)[numeric_column]
        .mean()
        .sort_values(ascending=False)
    )
