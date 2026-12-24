
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# -------------------------------------------------
# 1. STREAMLIT PAGE CONFIGURATION
# -------------------------------------------------

st.set_page_config(
    page_title="Salary Prediction Dashboard",
    page_icon="💰",
    layout="wide"
)

st.title("💰 Salary Data Analysis & Prediction")
st.write("Data Cleaning, Exploratory Data Analysis and Machine Learning")

sns.set_theme(style="whitegrid")

# -------------------------------------------------
# 2. UPLOAD DATASET
# -------------------------------------------------

st.sidebar.header("Upload Your Dataset")

uploaded_file = st.sidebar.file_uploader(
    "Upload Salary Dataset",
    type=["csv", "xlsx"]
)

if uploaded_file is None:
    st.info("Please upload your Salary Data.csv or Salary Data.xlsx file.")
    st.stop()

try:
    if uploaded_file.name.endswith(".csv"):
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_excel(uploaded_file)
except Exception as e:
    st.error(f"Unable to read the file: {e}")
    st.stop()

# -------------------------------------------------
# 3. DATA CLEANING
# -------------------------------------------------

df.columns = [
    str(c).replace("ï»¿", "").replace("\ufeff", "").strip()
    for c in df.columns
]

required_columns = [
    "Age",
    "Gender",
    "Education Level",
    "Job Title",
    "Years of Experience",
    "Salary"
]

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    st.error(f"Missing required columns: {missing_columns}")
    st.write("Available columns:", df.columns.tolist())
    st.stop()

for col in df.select_dtypes(include=["object", "string"]).columns:
    df[col] = df[col].astype("string").str.strip()

df["Education Level"] = df["Education Level"].replace({
    "Bachelor's Degree": "Bachelor's",
    "Master's Degree": "Master's"
})

numeric_cols = ["Age", "Years of Experience", "Salary"]

for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

original_rows = len(df)
duplicates = df.duplicated().sum()
missing_before = df.isna().sum()

df = df.drop_duplicates()
df = df.dropna(subset=["Salary"])

df = df[
    (df["Salary"] > 0) &
    (df["Age"].between(18, 100)) &
    (df["Years of Experience"].between(0, 60))
].copy()

if len(df) < 5:
    st.error("Not enough valid records to train the models.")
    st.stop()

# -------------------------------------------------
# 4. SIDEBAR NAVIGATION
# -------------------------------------------------

st.sidebar.header("Navigation")

page = st.sidebar.radio(
    "Select a section",
    [
        "Dashboard",
        "Data Cleaning",
        "EDA Analysis",
        "Model Evaluation",
        "Salary Prediction"
    ]
)

# -------------------------------------------------
# 5. MACHINE LEARNING MODELS
# -------------------------------------------------

features = [
    "Age",
    "Gender",
    "Education Level",
    "Job Title",
    "Years of Experience"
]

X = df[features]
y = df["Salary"]

numeric_features = ["Age", "Years of Experience"]

categorical_features = [
    "Gender",
    "Education Level",
    "Job Title"
]

numeric_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipe, numeric_features),
    ("cat", categorical_pipe, categorical_features)
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42
)

models = {
    "Linear Regression": LinearRegression(),

    "Random Forest": RandomForestRegressor(
        n_estimators=300,
        random_state=42,
        min_samples_leaf=2
    )
}

trained_models = {}
results = []

for name, estimator in models.items():

    pipe = Pipeline([
        ("preprocess", preprocessor),
        ("model", estimator)
    ])

    pipe.fit(X_train, y_train)

    predictions = pipe.predict(X_test)

    results.append({
        "Model": name,
        "MAE": mean_absolute_error(y_test, predictions),
        "RMSE": np.sqrt(
            mean_squared_error(y_test, predictions)
        ),
        "R2": r2_score(y_test, predictions)
    })

    trained_models[name] = pipe

metrics = pd.DataFrame(results).sort_values("RMSE")

best_model_name = metrics.iloc[0]["Model"]
best_model = trained_models[best_model_name]

pred = best_model.predict(X_test)
residuals = y_test - pred

# -------------------------------------------------
# 6. DASHBOARD PAGE
# -------------------------------------------------

if page == "Dashboard":

    st.header("📊 Salary Analysis Dashboard")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Records", len(df))

    col2.metric(
        "Average Salary",
        f"{df['Salary'].mean():,.0f}"
    )

    col3.metric(
        "Maximum Salary",
        f"{df['Salary'].max():,.0f}"
    )

    col4.metric(
        "Minimum Salary",
        f"{df['Salary'].min():,.0f}"
    )

    st.subheader("Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)

    st.subheader("Salary Distribution")

    fig, ax = plt.subplots(figsize=(9, 4))
    sns.histplot(df["Salary"], kde=True, ax=ax)
    ax.set_title("Salary Distribution")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Salary vs Years of Experience")

    fig, ax = plt.subplots(figsize=(9, 4))
    sns.scatterplot(
        data=df,
        x="Years of Experience",
        y="Salary",
        hue="Education Level",
        ax=ax
    )
    st.pyplot(fig)
    plt.close(fig)

# -------------------------------------------------
# 7. DATA CLEANING PAGE
# -------------------------------------------------

elif page == "Data Cleaning":

    st.header("🧹 Data Cleaning")

    col1, col2, col3 = st.columns(3)

    col1.metric("Original Rows", original_rows)
    col2.metric("Duplicates Found", int(duplicates))
    col3.metric("Cleaned Rows", len(df))

    st.subheader("Missing Values Before Cleaning")
    st.dataframe(
        missing_before.rename("Missing Values").to_frame()
    )

    st.subheader("Missing Values After Cleaning")
    st.dataframe(
        df.isna().sum().rename("Missing Values").to_frame()
    )

    st.subheader("Cleaned Dataset")
    st.dataframe(df, use_container_width=True)

    csv = df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Cleaned CSV",
        data=csv,
        file_name="Cleaned_Salary_Data.csv",
        mime="text/csv"
    )

# -------------------------------------------------
# 8. EDA ANALYSIS PAGE
# -------------------------------------------------

elif page == "EDA Analysis":

    st.header("📈 Exploratory Data Analysis")

    st.subheader("Summary Statistics")

    st.dataframe(
        df.describe(include="all").T,
        use_container_width=True
    )

    st.subheader("Average Salary by Education")

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(
        data=df,
        x="Education Level",
        y="Salary",
        errorbar=None,
        ax=ax
    )
    ax.tick_params(axis="x", rotation=20)
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Salary by Gender")

    fig, ax = plt.subplots(figsize=(8, 4))
    sns.boxplot(
        data=df,
        x="Gender",
        y="Salary",
        ax=ax
    )
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Top 15 Job Titles by Average Salary")

    job_summary = df.groupby("Job Title")["Salary"].agg(
        ["mean", "count"]
    )

    job_summary = job_summary[
        job_summary["count"] >= 3
    ].sort_values("mean", ascending=False).head(15)

    st.dataframe(job_summary)

    if not job_summary.empty:
        fig, ax = plt.subplots(figsize=(9, 6))
        job_summary["mean"].sort_values().plot(
            kind="barh",
            ax=ax
        )
        ax.set_xlabel("Average Salary")
        st.pyplot(fig)
        plt.close(fig)

# -------------------------------------------------
# 9. MODEL EVALUATION PAGE
# -------------------------------------------------

elif page == "Model Evaluation":

    st.header("🤖 Machine Learning Model Evaluation")

    st.subheader("Regression Model Comparison")

    st.dataframe(
        metrics.style.format({
            "MAE": "{:,.2f}",
            "RMSE": "{:,.2f}",
            "R2": "{:.3f}"
        }),
        use_container_width=True
    )

    st.success(f"Best Model based on RMSE: {best_model_name}")

    st.subheader("Actual vs Predicted Salary")

    fig, ax = plt.subplots(figsize=(7, 5))

    sns.scatterplot(
        x=y_test,
        y=pred,
        ax=ax
    )

    limits = [
        min(y_test.min(), pred.min()),
        max(y_test.max(), pred.max())
    ]

    ax.plot(limits, limits, "r--")
    ax.set_xlabel("Actual Salary")
    ax.set_ylabel("Predicted Salary")

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Residual Analysis")

    fig, ax = plt.subplots(figsize=(8, 4))

    sns.scatterplot(
        x=pred,
        y=residuals,
        ax=ax
    )

    ax.axhline(0, color="red", linestyle="--")
    ax.set_xlabel("Predicted Salary")
    ax.set_ylabel("Residual")

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Residual Distribution")

    fig, ax = plt.subplots(figsize=(8, 4))
    sns.histplot(residuals, kde=True, ax=ax)
    st.pyplot(fig)
    plt.close(fig)

# -------------------------------------------------
# 10. SALARY PREDICTION PAGE
# -------------------------------------------------

elif page == "Salary Prediction":

    st.header("💰 Predict Employee Salary")

    st.write("Enter employee details below.")

    with st.form("salary_prediction_form"):

        age = st.number_input(
            "Age",
            min_value=18,
            max_value=100,
            value=30
        )

        gender_options = sorted(
            df["Gender"].dropna().unique().tolist()
        )

        education_options = sorted(
            df["Education Level"].dropna().unique().tolist()
        )

        job_options = sorted(
            df["Job Title"].dropna().unique().tolist()
        )

        gender = st.selectbox(
            "Gender",
            gender_options
        )

        education = st.selectbox(
            "Education Level",
            education_options
        )

        job = st.selectbox(
            "Job Title",
            job_options
        )

        experience = st.number_input(
            "Years of Experience",
            min_value=0.0,
            max_value=60.0,
            value=5.0,
            step=0.5
        )

        submitted = st.form_submit_button(
            "Predict Salary"
        )

    if submitted:

        new_employee = pd.DataFrame([{
            "Age": age,
            "Gender": gender,
            "Education Level": education,
            "Job Title": job,
            "Years of Experience": experience
        }])

        estimated_salary = best_model.predict(
            new_employee
        )[0]

        st.success("Salary Prediction Completed!")

        st.metric(
            "Estimated Salary",
            f"{estimated_salary:,.2f}"
        )

        st.caption(
            f"Prediction generated using {best_model_name}."
        )

# -------------------------------------------------
# 11. FOOTER
# -------------------------------------------------

st.sidebar.markdown("---")
st.sidebar.info(
    "Salary Prediction Project | Python + Streamlit + Machine Learning"
)

st.caption(
    "Educational estimates only. Predictions are not guaranteed "
    "salary offers or suitable as the sole basis for employment decisions."
)
