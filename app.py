import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go

# -----------------------------------------
# Page Configuration & Theming
# -----------------------------------------
st.set_page_config(
    page_title="Smart Power Forecaster",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for a professional dashboard look
st.markdown("""
    <style>
    /* Adjust top padding */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    /* Style the metric values */
    div[data-testid="stMetricValue"] {
        color: #1f77b4;
        font-size: 2.5rem;
        font-weight: 700;
    }
    /* Style the delta indicator */
    div[data-testid="stMetricDelta"] {
        font-size: 1.2rem;
    }
    /* Add subtle borders to containers */
    .st-emotion-cache-1y4p8pa {
        padding: 1.5rem;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.05);
        background-color: #ffffff;
    }
    </style>
""", unsafe_allow_html=True)


# -----------------------------------------
# Load Artifacts
# -----------------------------------------
@st.cache_resource
def load_artifacts():
    try:
        model = joblib.load('best_model.pkl')
        scaler = joblib.load('scaler.pkl')
        selected_features = joblib.load('selected_features.pkl')
        all_features = joblib.load('all_features.pkl')
        return model, scaler, selected_features, all_features
    except Exception as e:
        return None, None, None, None


model, scaler, selected_features, all_features = load_artifacts()


# -----------------------------------------
# Helper Function for Gauge Chart
# -----------------------------------------
def create_gauge_chart(prediction):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=prediction,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': "Predicted Next Hour (kW)", 'font': {'size': 20, 'color': '#333333'}},
        number={'font': {'size': 40, 'color': '#1f77b4'}, 'valueformat': ".2f", 'suffix': " kW"},
        gauge={
            'axis': {'range': [None, 10], 'tickwidth': 1, 'tickcolor': "darkblue"},
            'bar': {'color': "#1f77b4"},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "#e0e0e0",
            'steps': [
                {'range': [0, 2], 'color': "#e6f2fd"},  # Low (Light Blue)
                {'range': [2, 5], 'color': "#fff3e0"},  # Medium (Light Orange)
                {'range': [5, 10], 'color': "#ffebee"}  # High (Light Red)
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': prediction
            }
        }
    ))
    fig.update_layout(height=350, margin=dict(l=20, r=20, t=50, b=20))
    return fig


# -----------------------------------------
# Sidebar UI: Temporal & Historical Context
# -----------------------------------------
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3595/3595458.png", width=60)  # Placeholder icon
    st.title("Settings & Context")
    st.markdown("Adjust the time and historical variables here.")

    st.subheader("🕒 Time Context")
    hour = st.slider("Hour of Day", 0, 23, 12, help="0 = Midnight, 23 = 11 PM")
    day = st.selectbox("Day of Week", options=[0, 1, 2, 3, 4, 5, 6],
                       format_func=lambda x: ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][x])

    st.subheader("📉 Historical Lags")
    lag_1 = st.number_input("Prev Hour Power (kW)", value=1.40, min_value=0.0, step=0.1)
    rolling_mean_24 = st.number_input("24h Avg Power (kW)", value=1.30, min_value=0.0, step=0.1)

# -----------------------------------------
# Main UI Building
# -----------------------------------------
st.title("⚡ Smart Home Electricity Forecaster")
st.markdown(
    "Predict your **next hour's electricity consumption** based on real-time grid metrics and historical trends.")

if model is None:
    st.error(
        "⚠️ **Warning:** Model artifacts (`best_model.pkl`, etc.) were not found. The app is running in **Demo Mode** with mock predictions.")

tab1, tab2 = st.tabs(["🎛️ Prediction Dashboard", "⚙️ Model Details"])

with tab1:
    # --- Input Section ---
    with st.container():
        st.markdown("### 🔌 Current Power Grid Metrics")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            global_active_power = st.number_input("Active Power (kW)", value=1.50, min_value=0.0, step=0.1,
                                                  help="Total active power consumed.")
        with col2:
            global_reactive_power = st.number_input("Reactive Power (kW)", value=0.10, min_value=0.0, step=0.01)
        with col3:
            voltage = st.number_input("Voltage (V)", value=240.0, min_value=0.0, step=1.0)
        with col4:
            global_intensity = st.number_input("Intensity (A)", value=5.0, min_value=0.0, step=0.5)

    st.write("")  # Spacer

    with st.container():
        st.markdown("### 🏠 Sub-Metering (Appliances)")
        col5, col6, col7 = st.columns(3)
        with col5:
            sub_metering_1 = st.number_input("Kitchen (Wh)", value=0.0, min_value=0.0, step=1.0,
                                             help="Dishwasher, oven, microwave.")
        with col6:
            sub_metering_2 = st.number_input("Laundry (Wh)", value=0.0, min_value=0.0, step=1.0,
                                             help="Washing machine, dryer, fridge.")
        with col7:
            sub_metering_3 = st.number_input("Climate/Water (Wh)", value=18.0, min_value=0.0, step=1.0,
                                             help="Water heater, AC.")

    # Dictionary mapping inputs
    input_data = {
        'Global_active_power': global_active_power, 'Global_reactive_power': global_reactive_power,
        'Voltage': voltage, 'Global_intensity': global_intensity,
        'Sub_metering_1': sub_metering_1, 'Sub_metering_2': sub_metering_2, 'Sub_metering_3': sub_metering_3,
        'hour': hour, 'day': day, 'lag_1': lag_1, 'rolling_mean_24': rolling_mean_24
    }

    # --- Prediction Action ---
    st.markdown("<br>", unsafe_allow_html=True)
    predict_button = st.button("🚀 Predict Next Hour's Consumption", use_container_width=True, type="primary")

    if predict_button:
        with st.spinner('Analyzing grid data...'):
            if model is not None:
                # Preprocess real model
                input_df = pd.DataFrame([input_data])[all_features]
                scaled_array = scaler.transform(input_df)
                scaled_df = pd.DataFrame(scaled_array, columns=all_features)
                final_input = scaled_df[selected_features]

                # Predict
                prediction = model.predict(final_input)[0]
            else:
                # Mock prediction for UI demonstration if model fails to load
                prediction = global_active_power * np.random.uniform(0.8, 1.5)

            prediction = max(0, prediction)  # Ensure no negative predictions

            # --- Display Results ---
            st.divider()
            st.markdown("### 📊 Forecasting Results")
            res_col1, res_col2 = st.columns([1.5, 2])

            with res_col1:
                diff = prediction - global_active_power

                # Metric display
                st.metric(
                    label="Forecasted Global Active Power",
                    value=f"{prediction:.2f} kW",
                    delta=f"{diff:.2f} kW vs Current",
                    delta_color="inverse"
                )

                # Alerts based on thresholds
                st.write("")
                if prediction > 5.0:
                    st.error(
                        "⚠️ **High Consumption Alert:** Expected load is high. Consider delaying heavy appliance usage.")
                elif prediction < 2.0:
                    st.success("🌱 **Optimal Efficiency:** Expected consumption is low.")
                else:
                    st.info("⚡ **Normal Operation:** Expected consumption is within average bounds.")

            with res_col2:
                # Plotly Gauge Chart
                st.plotly_chart(create_gauge_chart(prediction), use_container_width=True,
                                config={'displayModeBar': False})

with tab2:
    st.subheader("⚙️ Model Architecture & Features")
    st.write(
        "This application utilizes a **Ridge Regression** algorithm, validated using `TimeSeriesSplit` to handle temporal dependencies naturally found in electricity consumption datasets.")

    if selected_features is not None:
        st.markdown("#### 🔍 Automatically Selected Features")
        st.caption("The following features were selected via Forward Feature Selection:")
        for feature in selected_features:
            st.markdown(f"- `{feature}`")
    else:
        st.info("Model files missing. Feature list unavailable.")

    st.markdown("#### 📐 Data Preprocessing")
    st.write(
        "All numerical inputs are dynamically transformed using a `StandardScaler`. This scaler is trained on the original dataset distribution to ensure standardized inputs before passing through the Ridge Regression model.")
