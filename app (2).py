import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(page_title="Salary Prediction Dashboard", page_icon="💼", layout="wide")
sns.set_theme(style="whitegrid")

st.title("💼 Salary Data Analysis & Prediction")
st.write("Explore salary patterns, compare regression models, and estimate a salary.")
st.caption("The dataset is loaded automatically from the same GitHub repository as this app.")

# ---------------------------------------------------------
# 1. Automatically locate and load the dataset
# ---------------------------------------------------------
@st.cache_data
def load_dataset():
    # Put your dataset in the GitHub repository beside app.py.
    possible_files = [
        "Salary Data.xlsx",
        "Salary_Data.xlsx",
        "Salary Data.csv",
        "Salary_Data.csv",
    ]

    for filename in possible_files:
        file_path = Path(__file__).parent / filename
        if file_path.exists():
            if file_path.suffix.lower() == ".xlsx":
                return pd.read_excel(file_path), filename
            return pd.read_csv(file_path), filename

    # Also accept another CSV/XLSX filename in the project folder.
    folder = Path(__file__).parent
    candidates = sorted(
        list(folder.glob("*.csv")) + list(folder.glob("*.xlsx")) + list(folder.glob("*.xls"))
    )
    candidates = [p for p in candidates if p.name.lower() not in {"cleaned_salary_data.csv"}]
    if candidates:
        file_path = candidates[0]
        if file_path.suffix.lower() in {".xlsx", ".xls"}:
            return pd.read_excel(file_path), file_path.name
        return pd.read_csv(file_path), file_path.name

    raise FileNotFoundError(
        "No dataset found. Upload your Salary Data.xlsx or Salary Data.csv "
        "to the same GitHub repository folder as app.py."
    )

try:
    raw_df, dataset_name = load_dataset()
except Exception as exc:
    st.error(f"Could not load the dataset automatically: {exc}")
    st.info(
        "Open your GitHub repository and upload the salary dataset file "
        "(CSV or Excel) into the same folder as app.py. Then reboot the Streamlit app."
    )
    st.stop()

st.success(f"Dataset loaded automatically: {dataset_name}")

# ---------------------------------------------------------
# 2. Data cleaning (based on the notebook)
# ---------------------------------------------------------
df = raw_df.copy()
df.columns = [
    str(c).replace("ï»¿", "").replace("\ufeff", "").strip()
    for c in df.columns
]

required_columns = [
    "Age", "Gender", "Education Level", "Job Title",
    "Years of Experience", "Salary"
]
missing_columns = [c for c in required_columns if c not in df.columns]
if missing_columns:
    st.error(
        "The dataset is missing required columns: "
        + ", ".join(missing_columns)
        + ". Please check the column names in your CSV/Excel file."
    )
    st.stop()

text_cols = df.select_dtypes(include=["object", "string"]).columns
for col in text_cols:
    df[col] = df[col].astype("string").str.strip()

df["Education Level"] = df["Education Level"].replace({
    "Bachelor's Degree": "Bachelor's",
    "Master's Degree": "Master's",
    "PhD": "PhD"
})

for col in ["Age", "Years of Experience", "Salary"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

missing_before = df.isna().sum()
duplicates_before = int(df.duplicated().sum())

df = df.drop_duplicates()
df = df.dropna(subset=["Salary"])
df = df[
    (df["Salary"] > 0)
    & (df["Age"].between(18, 100))
    & (df["Years of Experience"].between(0, 60))
].copy()

if len(df) < 10:
    st.error("Not enough valid rows remain after cleaning to train and test the models.")
    st.stop()

# Remove rows with missing categorical values only if still unusable; model pipeline
# imputes missing predictor values.
df = df.reset_index(drop=True)

# ---------------------------------------------------------
# 3. Sidebar and overview
# ---------------------------------------------------------
st.sidebar.header("Dashboard navigation")
section = st.sidebar.radio(
    "Choose a section",
    ["Overview & Cleaning", "Exploratory Data Analysis", "Model Performance", "Predict Salary"]
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Original rows", f"{len(raw_df):,}")
c2.metric("Cleaned rows", f"{len(df):,}")
c3.metric("Duplicates removed", f"{duplicates_before:,}")
c4.metric("Average salary", f"{df['Salary'].mean():,.0f}")

if section == "Overview & Cleaning":
    st.header("1. Dataset preview")
    st.dataframe(df.head(20), use_container_width=True)
    st.subheader("Data cleaning summary")
    clean_summary = pd.DataFrame({
        "Missing values before cleaning": missing_before,
        "Missing values after cleaning": df.isna().sum()
    })
    st.dataframe(clean_summary, use_container_width=True)
    st.write(f"Rows and columns after cleaning: **{df.shape[0]} rows × {df.shape[1]} columns**")
    st.subheader("Descriptive statistics")
    st.dataframe(df.describe(include="all").T, use_container_width=True)

elif section == "Exploratory Data Analysis":
    st.header("2. Exploratory Data Analysis")
    left, right = st.columns(2)

    with left:
        st.subheader("Salary distribution")
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.histplot(df["Salary"], kde=True, ax=ax)
        ax.set_xlabel("Salary")
        st.pyplot(fig)
        plt.close(fig)

    with right:
        st.subheader("Salary vs years of experience")
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.scatterplot(data=df, x="Years of Experience", y="Salary",
                        hue="Education Level", ax=ax)
        st.pyplot(fig)
        plt.close(fig)

    left, right = st.columns(2)
    with left:
        st.subheader("Average salary by education")
        education_order = df.groupby("Education Level")["Salary"].mean().sort_values(ascending=False).index
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.barplot(data=df, x="Education Level", y="Salary",
                    order=education_order, errorbar=None, ax=ax)
        ax.tick_params(axis="x", rotation=25)
        st.pyplot(fig)
        plt.close(fig)

    with right:
        st.subheader("Salary distribution by gender")
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.boxplot(data=df, x="Gender", y="Salary", ax=ax)
        ax.tick_params(axis="x", rotation=20)
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Top job titles by average salary (at least 3 records)")
    job_summary = df.groupby("Job Title")["Salary"].agg(["mean", "count"])
    job_summary = job_summary[job_summary["count"] >= 3].sort_values("mean", ascending=False).head(15)
    if not job_summary.empty:
        st.dataframe(job_summary.rename(columns={"mean": "Average Salary", "count": "Records"}))
        fig, ax = plt.subplots(figsize=(9, 5))
        job_summary["mean"].sort_values().plot(kind="barh", ax=ax)
        ax.set_xlabel("Mean salary")
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.info("There are no job titles with at least 3 records.")

else:
    # ---------------------------------------------------------
    # 4. Train models using the notebook's feature selection
    # ---------------------------------------------------------
    st.header("3. Regression model comparison")
    features = ["Age", "Gender", "Education Level", "Job Title", "Years of Experience"]
    X = df[features]
    y = df["Salary"]

    numeric_features = ["Age", "Years of Experience"]
    categorical_features = ["Gender", "Education Level", "Job Title"]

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
        X, y, test_size=0.20, random_state=42
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=300, random_state=42, min_samples_leaf=2
        )
    }

    @st.cache_resource
    def train_models(X_train, y_train):
        trained = {}
        rows = []
        for model_name, estimator in models.items():
            pipe = Pipeline([
                ("preprocess", preprocessor),
                ("model", estimator)
            ])
            pipe.fit(X_train, y_train)
            trained[model_name] = pipe
        return trained

    trained_models = train_models(X_train, y_train)
    results = []
    predictions_by_model = {}
    for model_name, model in trained_models.items():
        predictions = model.predict(X_test)
        predictions_by_model[model_name] = predictions
        results.append({
            "Model": model_name,
            "MAE": mean_absolute_error(y_test, predictions),
            "RMSE": np.sqrt(mean_squared_error(y_test, predictions)),
            "R2": r2_score(y_test, predictions)
        })

    metrics = pd.DataFrame(results).sort_values("RMSE").reset_index(drop=True)
    best_model_name = metrics.iloc[0]["Model"]
    best_model = trained_models[best_model_name]
    best_predictions = predictions_by_model[best_model_name]

    if section == "Model Performance":
        st.dataframe(metrics.style.format({
            "MAE": "{:,.2f}", "RMSE": "{:,.2f}", "R2": "{:.3f}"
        }), use_container_width=True)
        st.success(f"Best model based on test RMSE: {best_model_name}")

        st.subheader("Actual vs predicted salary")
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.scatterplot(x=y_test, y=best_predictions, ax=ax)
        limits = [
            min(float(y_test.min()), float(np.min(best_predictions))),
            max(float(y_test.max()), float(np.max(best_predictions)))
        ]
        ax.plot(limits, limits, "r--")
        ax.set_xlabel("Actual Salary")
        ax.set_ylabel("Predicted Salary")
        ax.set_title(f"Actual vs Predicted — {best_model_name}")
        st.pyplot(fig)
        plt.close(fig)

        st.subheader("Residual analysis")
        residuals = y_test.to_numpy() - best_predictions
        left, right = st.columns(2)
        with left:
            fig, ax = plt.subplots(figsize=(7, 4))
            sns.scatterplot(x=best_predictions, y=residuals, ax=ax)
            ax.axhline(0, color="red", linestyle="--")
            ax.set_xlabel("Predicted salary")
            ax.set_ylabel("Residual")
            st.pyplot(fig)
            plt.close(fig)
        with right:
            fig, ax = plt.subplots(figsize=(7, 4))
            sns.histplot(residuals, kde=True, ax=ax)
            ax.set_title("Residual distribution")
            st.pyplot(fig)
            plt.close(fig)

    elif section == "Predict Salary":
        st.header("4. Predict an employee's salary")
        st.write("Enter an employee profile. The best-performing model is selected using test RMSE.")
        col1, col2 = st.columns(2)
        with col1:
            age = st.number_input("Age", min_value=18, max_value=100, value=30)
            gender_options = sorted(df["Gender"].dropna().astype(str).unique().tolist())
            gender = st.selectbox("Gender", gender_options)
            education_options = sorted(df["Education Level"].dropna().astype(str).unique().tolist())
            education = st.selectbox("Education Level", education_options)
        with col2:
            job_options = sorted(df["Job Title"].dropna().astype(str).unique().tolist())
            job_title = st.selectbox("Job Title", job_options)
            max_experience = max(60.0, float(df["Years of Experience"].max()))
            experience = st.number_input(
                "Years of Experience", min_value=0.0,
                max_value=max_experience, value=5.0, step=0.5
            )

        if st.button("Predict Salary", type="primary"):
            employee = pd.DataFrame([{
                "Age": age,
                "Gender": gender,
                "Education Level": education,
                "Job Title": job_title,
                "Years of Experience": experience
            }])
            estimated_salary = best_model.predict(employee)[0]
            st.metric("Estimated Salary", f"{estimated_salary:,.2f}")
            st.caption(f"Prediction generated using {best_model_name}. This is an estimate, not a guaranteed salary.")

st.divider()
st.caption("Project: Salary Data Analysis & Salary Prediction | Models: Linear Regression and Random Forest Regression")
