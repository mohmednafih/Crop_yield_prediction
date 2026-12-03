import joblib
import pandas as pd
import streamlit as st
from sklearn.metrics import mean_absolute_percentage_error, r2_score


st.set_page_config(
    page_title="Crop Yield Prediction",
    page_icon="🌱",
    layout="wide",
)

app_css = """
<style>
html, body {
    background-color: #A9CDA3 !important;
}

.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stAppViewContainer"] > .main,
[data-testid="stHeader"] {
    background-color: #A9CDA3 !important;
    color: #183A2B;
}

.block-container {
    max-width: 1100px;
    padding: 2rem;
    background-color: #FFFFFF;
    border-radius: 18px;
    box-shadow: 0 8px 24px rgba(22, 75, 53, 0.10);
}

h1 {
    color: #164B35;
    font-size: 45px !important;
    font-weight: 800 !important;
}

h2, h3 {
    color: #287A46;
    font-weight: 700;
}

label {
    color: #183A2B !important;
    font-weight: 600 !important;
}

div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {
    background-color: #F0F4EF;
    color: #183A2B !important;
    border: 1px solid #C7D7C3;
    border-radius: 10px;
}

div[data-baseweb="select"] span,
div[data-baseweb="input"] input {
    color: #183A2B !important;
}

.stButton > button {
    background-color: #258B45;
    color: white;
    border: none;
    border-radius: 12px;
    height: 55px;
    font-size: 18px;
    font-weight: bold;
    width: 100%;
    transition: all 0.2s ease;
}

.stButton > button:hover {
    background-color: #176B35;
    color: white;
    border: none;
    transform: translateY(-1px);
    box-shadow: 0 6px 14px rgba(23, 107, 53, 0.20);
}

hr {
    border-color: #C7D7C3;
}

div[data-testid="stAlert"] {
    border-radius: 12px;
    background-color: #DDF5E3 !important;
    color: #164B35 !important;
}

div[data-testid="stAlert"] p,
div[data-testid="stAlert"] span,
div[data-testid="stAlert"] svg {
    color: #164B35 !important;
}

.prediction-success {
    background-color: #E7F7EC;
    color: #164B35;
    border: 1px solid #A8D5B5;
    border-left: 5px solid #35A85A;
    border-radius: 12px;
    padding: 0.9rem 1.1rem;
    margin: 0.75rem 0;
    font-size: 1rem;
    font-weight: 600;
}

div[data-testid="stMetric"] {
    background-color: #DDF5E3;
    border: 1px solid #C7D7C3;
    border-radius: 12px;
    padding: 1rem;
}

div[data-testid="stMetricValue"] {
    color: #164B35;
    font-weight: 800;
}

div[data-testid="stMetricLabel"] {
    color: #287A46;
    font-weight: 700;
}
</style>
"""
st.markdown(app_css, unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return joblib.load("crop_yield_model.pkl")


@st.cache_resource
def load_scaler():
    return joblib.load("crop_yield_scaler.pkl")


@st.cache_data
def get_training_columns():
    data = pd.read_csv("crop_yield.csv")
    features = data.drop(columns=["Yield_tons_per_hectare"])
    return pd.get_dummies(
        features,
        columns=["Region", "Soil_Type", "Crop", "Weather_Condition"],
        drop_first=True,
    ).columns.tolist()


@st.cache_data
def get_model_performance():
    data = pd.read_csv("crop_yield.csv")
    target = data["Yield_tons_per_hectare"]
    features = data.drop(columns=["Yield_tons_per_hectare"])
    encoded = pd.get_dummies(
        features,
        columns=["Region", "Soil_Type", "Crop", "Weather_Condition"],
        drop_first=True,
    )
    encoded = encoded.reindex(columns=training_columns, fill_value=0.0)
    predictions = model.predict(scaler.transform(encoded))

    return {
        "r2": r2_score(target, predictions),
        "mape": mean_absolute_percentage_error(target, predictions),
    }


scaler = load_scaler()
model = load_model()
training_columns = get_training_columns()

st.title("🌱 Crop Yield Prediction")
st.markdown(
    """
### Smart Agriculture Powered by Machine Learning

Predict crop production using soil, weather, and agricultural information.
"""
)

st.subheader("📊 Model Performance")
performance = get_model_performance()

metric_col1, metric_col2 = st.columns(2)
with metric_col1:
    st.metric("R² Score", f"{performance['r2']:.4f}")
with metric_col2:
    st.metric("MAPE", f"{performance['mape']:.2f}")

st.caption(
    "Performance evaluated on the complete crop yield dataset. "
    "R² shows overall prediction accuracy; MAPE is a decimal ratio "
    "(for example, 0.11 means 11% average percentage error)."
)

st.divider()
st.subheader("🌾 Enter Agricultural Details")

col1, col2 = st.columns(2, gap="large")

with col1:
    st.markdown("### 🌍 Location & Crop Details")
    region = st.selectbox("Region", ["North", "South", "East", "West"])
    soil = st.selectbox(
        "Soil Type",
        ["Sandy", "Clay", "Loam", "Peaty", "Chalky", "Silt"],
    )
    crop = st.selectbox(
        "Crop",
        ["Rice", "Wheat", "Maize", "Cotton", "Soybean", "Barley"],
    )
    rainfall = st.number_input("Rainfall (mm)", min_value=0.0, value=500.0)
    temperature = st.number_input("Temperature (°C)", value=25.0)

with col2:
    st.markdown("### 🚜 Farming & Weather Details")
    fertilizer = st.selectbox("Fertilizer Used", [True, False])
    irrigation = st.selectbox("Irrigation Used", [True, False])
    weather = st.selectbox(
        "Weather Condition",
        ["Sunny", "Rainy", "Cloudy"],
    )
    days = st.number_input("Days to Harvest", min_value=1, value=100)

st.divider()

if st.button("🌾 Predict Crop Yield", use_container_width=True):
    numeric_row = {column: 0.0 for column in training_columns}
    numeric_row.update(
        {
            "Rainfall_mm": float(rainfall),
            "Temperature_Celsius": float(temperature),
            "Fertilizer_Used": float(fertilizer),
            "Irrigation_Used": float(irrigation),
            "Days_to_Harvest": float(days),
        }
    )

    category_columns = {
        "Region": region,
        "Soil_Type": soil,
        "Crop": crop,
        "Weather_Condition": weather,
    }
    for prefix, value in category_columns.items():
        dummy_name = f"{prefix}_{value}"
        if dummy_name in numeric_row:
            numeric_row[dummy_name] = 1.0

    encoded_data = pd.DataFrame([numeric_row], columns=training_columns)
    scaled_data = scaler.transform(encoded_data)
    prediction = model.predict(scaled_data)

    st.markdown(
        '<div class="prediction-success">Prediction completed successfully.</div>',
        unsafe_allow_html=True,
    )
    st.markdown("### 🌾 Your Crop Yield Prediction")
    st.metric(
        label="Predicted Crop Yield",
        value=f"{prediction[0]:.2f} Tons / Hectare",
    )
