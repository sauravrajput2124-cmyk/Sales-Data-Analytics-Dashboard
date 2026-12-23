
import json
from io import BytesIO, StringIO
from pathlib import Path

import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from utils.cleaning import (
    clean_column_names,
    get_missing_values,
    get_duplicate_count,
    get_column_information
)

from utils.analysis import (
    get_numeric_columns,
    get_categorical_columns,
    get_numeric_summary,
    get_correlation,
    get_top_categories,
    get_grouped_average
)


# =====================================
# PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="Data Analytics Dashboard",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Data Analytics Dashboard")
st.write(
    "Upload CSV, Excel or JSON files to explore and analyze your data."
)


# =====================================
# FILE LOADER
# =====================================

@st.cache_data(show_spinner=False)
def load_data(file_bytes, filename):
    extension = filename.rsplit(".", 1)[-1].lower()

    if extension == "csv":
        try:
            return pd.read_csv(
                BytesIO(file_bytes),
                sep=None,
                engine="python"
            )
        except UnicodeDecodeError:
            return pd.read_csv(
                BytesIO(file_bytes),
                sep=None,
                engine="python",
                encoding="latin-1"
            )

    elif extension in ["xlsx", "xls"]:
        return pd.read_excel(BytesIO(file_bytes))

    elif extension == "json":
        content = file_bytes.decode("utf-8-sig")

        try:
            return pd.read_json(StringIO(content))

        except ValueError:
            data = json.loads(content)

            if isinstance(data, list):
                return pd.json_normalize(data)

            if isinstance(data, dict):
                for key in ["data", "records", "results", "items"]:
                    if isinstance(data.get(key), list):
                        return pd.json_normalize(data[key])

                return pd.json_normalize(data)

            raise ValueError(
                "JSON must contain tabular records."
            )

    raise ValueError(
        "Unsupported file format."
    )


# =====================================
# UPLOAD DATASET
# =====================================

uploaded_file = st.file_uploader(
    "📂 Upload Your Dataset",
    type=["csv", "xlsx", "xls", "json"],
    help="Supported formats: CSV, Excel and JSON"
)

df = None
dataset_name = None

if uploaded_file is not None:
    try:
        df = load_data(
            uploaded_file.getvalue(),
            uploaded_file.name
        )
        dataset_name = uploaded_file.name

    except Exception as error:
        st.error(f"Unable to read file: {error}")
        st.stop()

else:
    # Sample dataset is optional.
    sample_path = (
        Path(__file__).parent / "data" / "sales_data.csv"
    )

    if sample_path.exists():
        try:
            df = pd.read_csv(sample_path)
            dataset_name = "Sample Sales Dataset"

            st.info(
                "No file uploaded. Showing the sample dataset. "
                "Upload your own file to analyze another dataset."
            )

        except Exception as error:
            st.warning(
                f"Sample dataset could not be loaded: {error}"
            )

    if df is None:
        st.info(
            "👆 Upload a CSV, Excel or JSON file to get started."
        )
        st.stop()


# =====================================
# VALIDATE DATA
# =====================================

if df is None or df.empty:
    st.warning(
        "The selected dataset is empty. Please upload another file."
    )
    st.stop()

df = clean_column_names(df)

if len(df.columns) == 0:
    st.error("No columns were found in this dataset.")
    st.stop()


# =====================================
# SIDEBAR FILTERS
# =====================================

st.sidebar.title("🔎 Data Filters")

filtered_df = df.copy()

filter_columns = [
    col for col in df.columns
    if 1 < df[col].nunique(dropna=True) <= 100
]

selected_filters = st.sidebar.multiselect(
    "Select columns to filter",
    filter_columns
)

for col in selected_filters:
    values = df[col].dropna().unique().tolist()

    selected_values = st.sidebar.multiselect(
        f"Filter {col}",
        options=values,
        default=values,
        key=f"filter_{col}"
    )

    filtered_df = filtered_df[
        filtered_df[col].isin(selected_values)
    ]


# =====================================
# KPI CARDS
# =====================================

st.subheader(f"📁 Dataset: {dataset_name}")

total_rows, total_columns = filtered_df.shape

numeric_columns = get_numeric_columns(filtered_df)

k1, k2, k3, k4 = st.columns(4)

k1.metric("Total Rows", f"{total_rows:,}")
k2.metric("Total Columns", f"{total_columns:,}")
k3.metric("Numeric Columns", len(numeric_columns))
k4.metric(
    "Missing Cells",
    f"{int(filtered_df.isna().sum().sum()):,}"
)

st.caption(
    f"Showing {len(filtered_df):,} of {len(df):,} rows after filtering."
)


# =====================================
# DASHBOARD TABS
# =====================================

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📋 Data Preview",
    "🧹 Data Quality",
    "📊 Charts",
    "📈 Statistics",
    "⬇️ Download"
])


# =====================================
# TAB 1: DATA PREVIEW
# =====================================

with tab1:
    st.subheader("Dataset Preview")

    st.dataframe(
        filtered_df.head(500),
        use_container_width=True
    )

    st.subheader("Column Information")

    column_info = get_column_information(df)

    st.dataframe(
        column_info,
        use_container_width=True
    )


# =====================================
# TAB 2: DATA QUALITY
# =====================================

with tab2:
    st.subheader("Missing Values")

    missing = get_missing_values(filtered_df)
    missing = missing[
        missing["Missing Values"] > 0
    ]

    if missing.empty:
        st.success("No missing values found.")
    else:
        st.dataframe(
            missing,
            use_container_width=True
        )

        st.bar_chart(
            missing["Missing Values"]
        )

    st.subheader("Duplicate Rows")

    duplicates = get_duplicate_count(filtered_df)

    if duplicates > 0:
        st.warning(
            f"Found {duplicates:,} duplicate rows."
        )

        if st.checkbox("Show duplicate rows"):
            st.dataframe(
                filtered_df[
                    filtered_df.duplicated(keep=False)
                ],
                use_container_width=True
            )
    else:
        st.success("No duplicate rows found.")

    st.subheader("Empty and Constant Columns")

    empty_columns = [
        col for col in df.columns
        if df[col].isna().all()
    ]

    constant_columns = [
        col for col in df.columns
        if df[col].nunique(dropna=False) <= 1
    ]

    if empty_columns:
        st.write(
            "Entirely empty columns:",
            ", ".join(empty_columns)
        )

    if constant_columns:
        st.write(
            "Columns with one distinct value or fewer:",
            ", ".join(constant_columns)
        )

    if not empty_columns and not constant_columns:
        st.success(
            "No entirely empty or constant columns detected."
        )


# =====================================
# TAB 3: AUTOMATIC CHARTS
# =====================================

with tab3:
    st.subheader("Automatic Data Visualization")

    numeric_columns = get_numeric_columns(filtered_df)
    categorical_columns = get_categorical_columns(filtered_df)

    # Numeric distribution
    if numeric_columns:
        selected_numeric = st.selectbox(
            "Select Numeric Column",
            numeric_columns
        )

        fig, ax = plt.subplots()

        sns.histplot(
            filtered_df[selected_numeric].dropna(),
            kde=True,
            ax=ax
        )

        ax.set_title(
            f"Distribution of {selected_numeric}"
        )

        st.pyplot(fig)
        plt.close(fig)

    else:
        st.info(
            "No numeric columns available for numeric charts."
        )

    # Categorical frequency chart
    if categorical_columns:
        selected_category = st.selectbox(
            "Select Category Column",
            categorical_columns
        )

        top_n = st.slider(
            "Number of categories",
            min_value=3,
            max_value=20,
            value=10
        )

        category_counts = get_top_categories(
            filtered_df,
            selected_category,
            top_n
        )

        st.subheader("Most Frequent Values")
        st.bar_chart(category_counts)

    else:
        st.info(
            "No categorical columns available for category charts."
        )

    # Numeric value grouped by category
    if numeric_columns and categorical_columns:
        st.subheader("Compare Numeric Values by Category")

        category_col = st.selectbox(
            "Choose Category",
            categorical_columns,
            key="group_category"
        )

        numeric_col = st.selectbox(
            "Choose Numeric Measure",
            numeric_columns,
            key="group_numeric"
        )

        grouped_data = get_grouped_average(
            filtered_df,
            category_col,
            numeric_col
        ).head(20)

        st.bar_chart(grouped_data)

    # Correlation heatmap
    if len(numeric_columns) >= 2:
        st.subheader("Correlation Heatmap")

        correlation = get_correlation(filtered_df)

        fig, ax = plt.subplots(
            figsize=(
                max(6, min(len(numeric_columns), 15)),
                5
            )
        )

        sns.heatmap(
            correlation,
            annot=len(numeric_columns) <= 10,
            cmap="coolwarm",
            center=0,
            ax=ax
        )

        st.pyplot(fig)
        plt.close(fig)


# =====================================
# TAB 4: STATISTICS
# =====================================

with tab4:
    st.subheader("Descriptive Statistics")

    summary = get_numeric_summary(filtered_df)

    if not summary.empty:
        st.dataframe(
            summary,
            use_container_width=True
        )
    else:
        st.info(
            "No numeric columns available for statistics."
        )

    st.subheader("Correlation Analysis")

    correlation = get_correlation(filtered_df)

    if not correlation.empty:
        st.dataframe(
            correlation,
            use_container_width=True
        )
    else:
        st.info(
            "At least two numeric columns are required for correlation."
        )

    categorical_columns = get_categorical_columns(filtered_df)

    if categorical_columns:
        st.subheader("Most Frequent Values")

        frequency_column = st.selectbox(
            "Choose a column",
            categorical_columns,
            key="frequency_column"
        )

        frequency_table = (
            filtered_df[frequency_column]
            .astype("string")
            .value_counts(dropna=False)
            .head(20)
            .rename_axis("Value")
            .reset_index(name="Count")
        )

        st.dataframe(
            frequency_table,
            use_container_width=True
        )


# =====================================
# TAB 5: DOWNLOAD
# =====================================

with tab5:
    st.subheader("Download Analysis Results")

    csv_data = filtered_df.to_csv(
        index=False
    ).encode("utf-8-sig")

    st.download_button(
        label="⬇️ Download Filtered Dataset",
        data=csv_data,
        file_name="analyzed_data.csv",
        mime="text/csv"
    )

    quality_summary = pd.DataFrame({
        "Metric": [
            "Rows",
            "Columns",
            "Duplicate Rows",
            "Missing Cells"
        ],
        "Value": [
            len(filtered_df),
            len(filtered_df.columns),
            get_duplicate_count(filtered_df),
            int(filtered_df.isna().sum().sum())
        ]
    })

    st.download_button(
        label="⬇️ Download Data Quality Summary",
        data=quality_summary.to_csv(
            index=False
        ).encode("utf-8-sig"),
        file_name="data_quality_summary.csv",
        mime="text/csv"
    )


# =====================================
# FOOTER
# =====================================

st.divider()

st.caption(
    "Data Analytics Dashboard | Built with Python, Pandas and Streamlit"
)
