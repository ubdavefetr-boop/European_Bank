import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = "European_Bank.csv"
NUMERIC_FEATURES = [
    "CreditScore",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "EstimatedSalary",
    "BalanceToSalaryRatio",
]
CATEGORICAL_FEATURES = ["Geography", "Gender"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


@st.cache_data(show_spinner=False)
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["BalanceToSalaryRatio"] = df["Balance"] / df["EstimatedSalary"].replace(0, np.nan)
    df["BalanceToSalaryRatio"] = df["BalanceToSalaryRatio"].fillna(0)
    return df


@st.cache_resource(show_spinner=False)
def train_churn_model(df: pd.DataFrame) -> Pipeline:
    X = df[FEATURES]
    y = df["Exited"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("classifier", LogisticRegression(max_iter=3000, random_state=42)),
        ]
    )
    model.fit(X, y)
    return model


def classify_risk(probability: float) -> str:
    if probability >= 0.70:
        return "High"
    if probability >= 0.40:
        return "Medium"
    return "Low"


def build_customer_row(values: dict) -> dict:
    row = {
        "CreditScore": values["CreditScore"],
        "Geography": values["Geography"],
        "Gender": values["Gender"],
        "Age": values["Age"],
        "Tenure": values["Tenure"],
        "Balance": values["Balance"],
        "NumOfProducts": values["NumOfProducts"],
        "HasCrCard": values["HasCrCard"],
        "IsActiveMember": values["IsActiveMember"],
        "EstimatedSalary": values["EstimatedSalary"],
    }
    row["BalanceToSalaryRatio"] = row["Balance"] / row["EstimatedSalary"] if row["EstimatedSalary"] else 0
    return row


def score_dataset(df: pd.DataFrame, model: Pipeline) -> pd.DataFrame:
    scored = df.copy()
    scored["Probability"] = model.predict_proba(scored[FEATURES])[:, 1]
    scored["RiskScore"] = scored["Probability"] * 100
    scored["RiskTier"] = scored["Probability"].apply(classify_risk)
    return scored


def predict_probability(row: dict, model: Pipeline) -> float:
    prediction_frame = pd.DataFrame([row])
    return float(model.predict_proba(prediction_frame[FEATURES])[0, 1])


st.set_page_config(page_title="European Bank Retention Dashboard", layout="wide")
st.title("European Bank Retention Intelligence Dashboard")
st.caption(
    "Interactive churn scoring, risk segmentation, and scenario analysis for retention planning."
)


df = load_data(DATA_PATH)
model = train_churn_model(df)
scored_df = score_dataset(df, model)

with st.sidebar:
    st.header("Customer profile")
    customer_inputs = {
        "CreditScore": st.slider("Credit score", 300, 850, 650),
        "Geography": st.selectbox("Geography", ["France", "Germany", "Spain"]),
        "Gender": st.selectbox("Gender", ["Female", "Male"]),
        "Age": st.slider("Age", 18, 90, 42),
        "Tenure": st.slider("Tenure (years)", 0, 10, 3),
        "Balance": st.slider("Balance", 0, 200000, 120000),
        "NumOfProducts": st.slider("Number of products", 1, 4, 2),
        "HasCrCard": st.selectbox(
            "Has credit card",
            [0, 1],
            format_func=lambda value: "Yes" if value == 1 else "No",
        ),
        "IsActiveMember": st.selectbox(
            "Active member",
            [0, 1],
            format_func=lambda value: "Yes" if value == 1 else "No",
        ),
        "EstimatedSalary": st.slider("Estimated salary", 10000, 200000, 100000),
    }

    st.divider()
    st.subheader("What-if scenario")
    engagement_uplift = st.slider("Engagement uplift (%)", 0, 100, 20)
    product_additions = st.slider("Product additions", 0, 3, 1)

customer_row = build_customer_row(customer_inputs)
probability = predict_probability(customer_row, model)
risk_score = probability * 100
risk_tier = classify_risk(probability)

col1, col2, col3 = st.columns(3)
col1.metric("Predicted churn probability", f"{probability:.1%}")
col2.metric("Risk score", f"{risk_score:.1f}/100")
col3.metric("Risk tier", risk_tier)

st.subheader("Probability distribution visualization")
probability_bins = np.linspace(0, 1, 11)
hist_values, hist_edges = np.histogram(scored_df["Probability"], bins=probability_bins)
hist_df = pd.DataFrame(
    {
        "Probability range": [f"{hist_edges[i]:.2f}-{hist_edges[i+1]:.2f}" for i in range(len(hist_values))],
        "Customers": hist_values,
    }
)
st.bar_chart(hist_df.set_index("Probability range"), height=260)

st.subheader("Feature importance dashboard")
feature_names = model.named_steps["preprocess"].get_feature_names_out()
coefficients = pd.Series(model.named_steps["classifier"].coef_[0], index=feature_names).abs()
feature_importance = (
    coefficients.sort_values(ascending=False).head(10).reset_index()
)
feature_importance.columns = ["Feature", "Importance"]
feature_importance["Feature"] = feature_importance["Feature"].str.replace("num__", "", regex=False).str.replace("cat__", "", regex=False)
st.bar_chart(feature_importance.set_index("Feature"), height=280)

st.subheader("What-if scenario simulator")
scenario_row = build_customer_row(customer_inputs)
scenario_row["IsActiveMember"] = 1 if engagement_uplift > 0 else scenario_row["IsActiveMember"]
scenario_row["Balance"] = scenario_row["Balance"] * (1 + engagement_uplift / 100)
scenario_row["NumOfProducts"] = min(4, scenario_row["NumOfProducts"] + product_additions)
scenario_row["BalanceToSalaryRatio"] = (
    scenario_row["Balance"] / scenario_row["EstimatedSalary"] if scenario_row["EstimatedSalary"] else 0
)
scenario_probability = predict_probability(scenario_row, model)
scenario_delta = scenario_probability - probability

col4, col5, col6 = st.columns(3)
col4.metric("Scenario churn probability", f"{scenario_probability:.1%}")
col5.metric("Change vs. baseline", f"{scenario_delta:+.1%}")
col6.metric("Scenario tier", classify_risk(scenario_probability))

st.info(
    "The model suggests that stronger engagement, higher product adoption, and healthier balance-to-salary patterns generally reduce churn risk."
)

st.subheader("High-risk customer table")
high_risk = scored_df.sort_values("Probability", ascending=False).head(10)[
    [
        "CustomerId",
        "Surname",
        "Geography",
        "Probability",
        "RiskScore",
        "RiskTier",
        "Balance",
        "EstimatedSalary",
        "NumOfProducts",
        "IsActiveMember",
    ]
].copy()
high_risk["Probability"] = high_risk["Probability"].map(lambda value: f"{value:.1%}")
high_risk["RiskScore"] = high_risk["RiskScore"].map(lambda value: f"{value:.1f}")
st.dataframe(high_risk, use_container_width=True)

st.subheader("Situational insights")
st.write(
    "- Germany stands out as a higher-risk geography and should be prioritized for targeted retention offers."
)
st.write(
    "- Inactive accounts are especially exposed to churn, making engagement and service-touch programs the strongest lever."
)
st.write(
    "- Low-balance customers with limited activity are vulnerable and may benefit from personalized cross-sell or loyalty offers."
)
st.write(
    "- Elevated balance-to-salary ratios signal customers who may be financially constrained or exploring alternatives."
)
