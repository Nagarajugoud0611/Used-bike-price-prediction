import pickle
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Used Bike Price Predictor",
    page_icon="🏍️",
    layout="centered",
)

# ── Load artefacts ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    with open("preprocessor.pkl", "rb") as f:
        preprocessor = pickle.load(f)
    with open("y_scaler.pkl", "rb") as f:
        y_scaler = pickle.load(f)
    model = tf.keras.models.load_model("model.keras")
    return preprocessor, y_scaler, model

try:
    preprocessor, y_scaler, model = load_artifacts()
    artifacts_loaded = True
except Exception as e:
    artifacts_loaded = False
    load_error = str(e)

# ── Bike catalog (typical specs from used_bike_prices.csv) ─────────────────────
BIKE_SPECS = {
    "Bajaj": {
        "Avenger 220":   {"cc": 220, "ex_showroom": 140000, "mileage": 40.0},
        "Dominar 400":   {"cc": 373, "ex_showroom": 230000, "mileage": 30.0},
        "Platina":       {"cc": 102, "ex_showroom": 65000,  "mileage": 70.0},
        "Pulsar 150":    {"cc": 150, "ex_showroom": 110000, "mileage": 50.0},
        "Pulsar NS200":  {"cc": 200, "ex_showroom": 150000, "mileage": 40.0},
    },
    "Hero": {
        "Glamour":       {"cc": 125, "ex_showroom": 85000,  "mileage": 60.0},
        "HF Deluxe":     {"cc": 97,  "ex_showroom": 60000,  "mileage": 70.0},
        "Passion Pro":   {"cc": 110, "ex_showroom": 78000,  "mileage": 65.0},
        "Splendor Plus": {"cc": 97,  "ex_showroom": 75000,  "mileage": 70.0},
        "Xtreme 160R":   {"cc": 160, "ex_showroom": 120000, "mileage": 48.0},
    },
    "Honda": {
        "Activa 6G":      {"cc": 110, "ex_showroom": 80000,  "mileage": 50.0},
        "CB Hornet 160R": {"cc": 160, "ex_showroom": 130000, "mileage": 50.0},
        "CB350":          {"cc": 350, "ex_showroom": 205000, "mileage": 35.0},
        "Shine":          {"cc": 125, "ex_showroom": 80000,  "mileage": 55.0},
        "Unicorn":        {"cc": 160, "ex_showroom": 110000, "mileage": 55.0},
    },
    "KTM": {
        "Duke 200": {"cc": 200, "ex_showroom": 190000, "mileage": 35.0},
        "Duke 390": {"cc": 373, "ex_showroom": 310000, "mileage": 28.0},
        "RC 200":   {"cc": 200, "ex_showroom": 215000, "mileage": 35.0},
    },
    "Royal Enfield": {
        "Bullet 350":  {"cc": 349, "ex_showroom": 175000, "mileage": 35.0},
        "Classic 350": {"cc": 349, "ex_showroom": 195000, "mileage": 35.0},
        "Himalayan":   {"cc": 411, "ex_showroom": 215000, "mileage": 30.0},
        "Hunter 350":  {"cc": 349, "ex_showroom": 150000, "mileage": 36.0},
        "Meteor 350":  {"cc": 349, "ex_showroom": 210000, "mileage": 35.0},
    },
    "Suzuki": {
        "Access 125":     {"cc": 125, "ex_showroom": 85000,  "mileage": 52.0},
        "Burgman Street": {"cc": 125, "ex_showroom": 95000,  "mileage": 50.0},
        "Gixxer":         {"cc": 155, "ex_showroom": 130000, "mileage": 45.0},
    },
    "TVS": {
        "Apache RTR 160": {"cc": 160, "ex_showroom": 120000, "mileage": 45.0},
        "Apache RTR 200": {"cc": 200, "ex_showroom": 145000, "mileage": 40.0},
        "Jupiter":        {"cc": 110, "ex_showroom": 78000,  "mileage": 50.0},
        "Raider 125":     {"cc": 125, "ex_showroom": 95000,  "mileage": 55.0},
        "Star City+":     {"cc": 110, "ex_showroom": 75000,  "mileage": 65.0},
    },
    "Yamaha": {
        "FZ-S V3":     {"cc": 149, "ex_showroom": 115000, "mileage": 45.0},
        "Fascino 125": {"cc": 125, "ex_showroom": 85000,  "mileage": 55.0},
        "MT-15":       {"cc": 155, "ex_showroom": 168000, "mileage": 40.0},
        "R15 V4":      {"cc": 155, "ex_showroom": 185000, "mileage": 40.0},
    },
}

CITIES = [
    "Ahmedabad", "Bangalore", "Chennai", "Delhi", "Hyderabad", "Jaipur",
    "Kolkata", "Lucknow", "Mumbai", "Pune", "Vijayawada", "Warangal",
]

# ── UI ─────────────────────────────────────────────────────────────────────────
st.title("🏍️ Used Bike Price Prediction")
st.markdown(
    "Enter the motorcycle details below to estimate its **resale selling price (₹ INR)** "
    "using our tuned Artificial Neural Network."
)

if not artifacts_loaded:
    st.error(
        f"⚠️ Could not load model artefacts. "
        f"Make sure `preprocessor.pkl`, `y_scaler.pkl`, and `model.keras` are in the same "
        f"directory as this script.\n\n`{load_error}`"
    )
    st.stop()

st.divider()

st.subheader("Bike Selection")
col_b1, col_b2 = st.columns(2)
with col_b1:
    brand = st.selectbox("Brand", list(BIKE_SPECS.keys()), index=4)  # Royal Enfield default
with col_b2:
    model_options = list(BIKE_SPECS[brand].keys())
    bike_model = st.selectbox("Model", model_options, index=0)

defaults = BIKE_SPECS[brand][bike_model]

# ── Input form ─────────────────────────────────────────────────────────────────
with st.form("bike_form"):
    st.subheader("Specifications & Usage")

    col1, col2 = st.columns(2)

    with col1:
        year = st.slider(
            "Registration Year", min_value=2006, max_value=2025, value=2021,
            help="Year of registration (age is calculated relative to 2026)"
        )
        kms_driven = st.number_input(
            "Kilometers Driven", min_value=500, max_value=250000, value=25000, step=500,
            help="Total distance ridden in kilometers"
        )
        owner_type = st.selectbox(
            "Owner Type",
            options=[1.0, 2.0, 3.0, 4.0],
            format_func=lambda x: {1.0: "1st Owner", 2.0: "2nd Owner", 3.0: "3rd Owner", 4.0: "4th Owner"}[x],
            index=0,
        )
        condition = st.selectbox(
            "Condition",
            ["Excellent", "Good", "Fair", "Poor"],
            index=1,
        )
        abs_choice = st.selectbox(
            "ABS Available",
            options=["0", "1"],
            format_func=lambda x: "Yes" if x == "1" else "No",
            index=1 if defaults["cc"] >= 150 else 0,
        )

    with col2:
        engine_cc = st.number_input(
            "Engine Capacity (cc)",
            min_value=50, max_value=1000, value=int(defaults["cc"]), step=1,
            key=f"cc_{brand}_{bike_model}",
        )
        mileage_kmpl = st.number_input(
            "Mileage (km/l)",
            min_value=10.0, max_value=100.0, value=float(defaults["mileage"]), step=0.5,
            key=f"mileage_{brand}_{bike_model}",
        )
        ex_showroom_price = st.number_input(
            "Ex-Showroom Price (₹)",
            min_value=30000, max_value=1000000, value=int(defaults["ex_showroom"]), step=1000,
            key=f"ex_{brand}_{bike_model}",
        )
        city = st.selectbox("City", CITIES, index=4)  # Hyderabad default
        seller_type = st.selectbox("Seller Type", ["Individual", "Dealer"], index=0)

    insurance_status = st.selectbox(
        "Insurance Status",
        ["Comprehensive", "Third Party", "Expired"],
        index=0,
    )

    submitted = st.form_submit_button("🔍 Predict Selling Price", use_container_width=True)

# ── Prediction ─────────────────────────────────────────────────────────────────
if submitted:
    age_years = max(1, 2026 - year)
    kms_per_year = kms_driven / age_years

    row = pd.DataFrame([{
        "brand":             brand,
        "model":             bike_model,
        "age_years":         age_years,
        "kms_driven":        kms_driven,
        "owner_type":        owner_type,
        "engine_cc":         engine_cc,
        "mileage_kmpl":      mileage_kmpl,
        "city":              city,
        "seller_type":       seller_type,
        "condition":         condition,
        "insurance_status":  insurance_status,
        "abs_available":     abs_choice,
        "ex_showroom_price": ex_showroom_price,
        "Kms_Per_Year":      kms_per_year,
    }])

    try:
        X_transformed = preprocessor.transform(row)
        if hasattr(X_transformed, "toarray"):
            X_transformed = X_transformed.toarray()
        X_transformed = X_transformed.astype("float32")

        pred_scaled = float(model.predict(X_transformed, verbose=0)[0][0])
        pred_inr = float(y_scaler.inverse_transform(np.array([[pred_scaled]])).ravel()[0])
        pred_inr = max(0.0, pred_inr)

        retained_pct = (pred_inr / ex_showroom_price) * 100 if ex_showroom_price > 0 else 0.0

        st.divider()
        st.subheader("Estimated Valuation")

        col_r1, col_r2, col_r3 = st.columns(3)
        with col_r1:
            st.metric("Predicted Price", f"₹ {pred_inr:,.0f}")
        with col_r2:
            st.metric("Value Retained", f"{retained_pct:.1f}%")
        with col_r3:
            st.metric("Usage / Year", f"{kms_per_year:,.0f} km")

        st.success(
            f"💰 **Estimated Resale Price:** ₹ **{pred_inr:,.0f}** "
            f"for a {year} **{brand} {bike_model}** ({age_years} yr old, {kms_driven:,} km).",
            icon="✅",
        )

        with st.expander("View model input features"):
            st.dataframe(row, use_container_width=True)

    except Exception as e:
        st.error(f"Prediction failed: {e}")

# ── Footer ─────────────────────────────────────────────────────────────────────
st.divider()
st.caption(
    "Model: Optuna-tuned ANN (1 hidden layer, 96 ReLU units, Dropout 0.113, Adam lr=0.000286) "
    "trained on 250,000 records from used_bike_prices.csv."
)
