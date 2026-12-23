
import pandas as pd


def clean_column_names(df):
    """Remove extra spaces from column names."""
    df = df.copy()
    df.columns = [str(col).strip() for col in df.columns]
    return df


def get_missing_values(df):
    """Return missing value count and percentage."""
    result = pd.DataFrame({
        "Missing Values": df.isna().sum(),
        "Missing Percentage": (
            df.isna().sum() / max(len(df), 1) * 100
        ).round(2)
    })

    return result.sort_values(
        by="Missing Values",
        ascending=False
    )


def get_duplicate_count(df):
    """Count duplicate rows."""
    return int(df.duplicated().sum())


def get_column_information(df):
    """Return information about each column."""
    return pd.DataFrame({
        "Column": df.columns,
        "Data Type": [str(df[col].dtype) for col in df.columns],
        "Non-Null Values": [
            int(df[col].notna().sum()) for col in df.columns
        ],
        "Unique Values": [
            int(df[col].nunique(dropna=True)) for col in df.columns
        ],
        "Missing Values": [
            int(df[col].isna().sum()) for col in df.columns
        ]
    })
