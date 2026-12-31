import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(page_title="House Price Prediction", page_icon="🏠", layout="wide")
st.title("🏠 House Price Prediction")
st.write("Enter the property details to estimate its selling price using a machine-learning model trained on the Housing.csv dataset.")

@st.cache_data
def load_data():
    path = Path(__file__).parent / "Housing.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)

@st.cache_resource
def train_model(data, target):
    X = data.drop(columns=[target]).copy()
    y = pd.to_numeric(data[target], errors="coerce")
    valid = y.notna()
    X, y = X.loc[valid], y.loc[valid]
    numeric_cols = X.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]
    numeric_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("encode", OneHotEncoder(handle_unknown="ignore"))])
    prep = ColumnTransformer([("num", numeric_pipe, numeric_cols), ("cat", categorical_pipe, categorical_cols)])
    model = Pipeline([("prep", prep), ("regressor", RandomForestRegressor(n_estimators=250, random_state=42))])
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    metrics = {"MAE": mean_absolute_error(y_test, pred), "RMSE": mean_squared_error(y_test, pred) ** 0.5, "R² score": r2_score(y_test, pred)}
    return model, metrics, X

data = load_data()
if data is None:
    st.error("Housing.csv was not found. Upload the Housing.csv file from your GitHub repository in the sidebar, or place it beside app.py.")
    uploaded = st.file_uploader("Upload Housing.csv", type=["csv"])
    if uploaded is not None:
        data = pd.read_csv(uploaded)
    else:
        st.info("Keep app.py, requirements.txt and Housing.csv in the same GitHub repository, then deploy the app.")
        st.stop()

if data.empty or len(data.columns) < 2:
    st.error("The dataset must contain at least one input column and one target column.")
    st.stop()

# 'price' is the usual target name in the common Housing.csv dataset.
target_candidates = [c for c in data.columns if c.strip().lower() in ["price", "house_price", "selling_price"]]
default_target = target_candidates[0] if target_candidates else data.columns[-1]
target = st.sidebar.selectbox("Select the price/target column", data.columns.tolist(), index=data.columns.get_loc(default_target))

try:
    model, metrics, feature_data = train_model(data, target)
except Exception as exc:
    st.error(f"Could not train the model: {exc}")
    st.stop()

st.subheader("Dataset overview")
c1, c2, c3 = st.columns(3)
c1.metric("Total records", f"{len(data):,}")
c2.metric("Input features", str(len(data.columns) - 1))
c3.metric("Target column", target)
with st.expander("Preview dataset"):
    st.dataframe(data.head(10), use_container_width=True)

st.subheader("Model performance (test data)")
m1, m2, m3 = st.columns(3)
m1.metric("MAE", f"{metrics['MAE']:,.2f}")
m2.metric("RMSE", f"{metrics['RMSE']:,.2f}")
m3.metric("R² score", f"{metrics['R² score']:.3f}")

st.subheader("Predict a house price")
st.caption("Choose values for the property features below.")
with st.form("prediction_form"):
    values = {}
    cols = st.columns(2)
    for i, col in enumerate(feature_data.columns):
        series = feature_data[col]
        with cols[i % 2]:
            if pd.api.types.is_numeric_dtype(series):
                clean = pd.to_numeric(series, errors="coerce").dropna()
                default = float(clean.median()) if not clean.empty else 0.0
                minimum = float(clean.min()) if not clean.empty else 0.0
                maximum = float(clean.max()) if not clean.empty else max(default + 1, 1.0)
                if minimum == maximum:
                    maximum = minimum + 1.0
                values[col] = st.number_input(col.replace("_", " ").title(), min_value=minimum, max_value=maximum, value=min(max(default, minimum), maximum))
            else:
                options = sorted(series.dropna().astype(str).unique().tolist())
                if not options:
                    options = ["Unknown"]
                values[col] = st.selectbox(col.replace("_", " ").title(), options)
    submitted = st.form_submit_button("Predict House Price", type="primary", use_container_width=True)

if submitted:
    sample = pd.DataFrame([values], columns=feature_data.columns)
    prediction = float(model.predict(sample)[0])
    st.success("Estimated House Price")
    st.markdown(f"## {prediction:,.2f}")
    st.caption("This is an estimate based on the patterns in the supplied dataset, not a guaranteed market value.")

st.divider()
st.caption("Built with Python, Pandas, Scikit-learn and Streamlit.")
