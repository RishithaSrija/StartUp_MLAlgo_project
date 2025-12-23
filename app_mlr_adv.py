import streamlit as st
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import base64


from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error


# Page configuration
st.set_page_config(page_title="Startup MLR", layout="wide")

# ---------- BACKGROUND IMAGE ----------
def set_bg(image_file):
    with open(image_file, "rb") as f:
        encoded = base64.b64encode(f.read()).decode()
    st.markdown(
        f"""
        <style>
        .stApp {{
            background: url("data:image/jpg;base64,{encoded}") no-repeat center center fixed;
            background-size: cover;
            min-height: 100vh;
            font-family: 'Segoe UI';
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

set_bg("assets/finan_back.jpg")

# Load CSS
def load_css(file):
    with open(file) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

load_css("style1.css")


# Main container
st.markdown('<div class="main-container">', unsafe_allow_html=True)


# Title
st.markdown("""
<div class='card'>
    <h1>Multiple Linear Regression</h1>
    <p>Predict <b>Profit</b> based on <b>R&D Spend, Administration, Marketing Spend</b></p>
</div>
""", unsafe_allow_html=True)


# Load data
@st.cache_data
def load_data():
    df = pd.read_csv("50_Startups.csv")
    df.columns = df.columns.str.strip()
    return df

df = load_data()


# Dataset preview
st.markdown("""
<div class="card">
    <h2>Dataset Preview</h2>
</div>
""", unsafe_allow_html=True)

st.dataframe(df.head())


# Prepare data
X = df[['R&D Spend', 'Administration', 'Marketing Spend']]
y = df['Profit']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train model (CORRECT: use scaled data)
model = LinearRegression()
model.fit(X_train_scaled, y_train)

y_pred = model.predict(X_test_scaled)

# Metrics
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)
n = len(y_test)
p = X.shape[1]
adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1)

st.markdown("""
<div class="card">
    <h2>Actual vs Predicted Profit</h2>
</div>""", unsafe_allow_html=True)
fig, ax = plt.subplots(figsize=(7,5))
ax.scatter(df['R&D Spend'],df['Profit'],alpha=0.8)
ax.plot(df['R&D Spend'],model.predict(scaler.transform(X)),color='red')

ax.set_xlabel("Actual Sales")
ax.set_ylabel("Predicted Sales")
ax.set_title("MLR Model Performance")
ax.grid(alpha=0.3)
st.pyplot(fig)

# Performance section
st.markdown("""
<div class="card">
    <h2>Model Performance</h2>
</div>
""", unsafe_allow_html=True)
c1, c2 = st.columns(2)
c1.metric("MAE", f"{mae:.2f}")
c2.metric("RMSE", f"{rmse:.2f}")
c3, c4 = st.columns(2)
c3.metric("R² Score", f"{r2:.3f}")
c4.metric("Adjusted R²", f"{adj_r2:.3f}")
# Model coefficients
st.markdown(f"""
<div class="card">
    <h3>Model Coefficients</h3>
    <p>
        <b>R&D Spend:</b> {model.coef_[0]:.3f}<br>
        <b>Administration:</b> {model.coef_[1]:.3f}<br>
        <b>Marketing Spend:</b> {model.coef_[2]:.3f}<br>
        <b>Intercept:</b> {model.intercept_:.3f}
    </p>
</div>
""", unsafe_allow_html=True)

# Prediction section
st.markdown("""
<div class="card">
    <h2>Profit Prediction</h2>
</div>
""", unsafe_allow_html=True)

rd_spend = st.slider(
    "R&D Spend (₹)",
    float(df['R&D Spend'].min()),
    float(df['R&D Spend'].max()),
    float(df['R&D Spend'].mean())
)

admin_spend = st.slider(
    "Administration Spend (₹)",
    float(df['Administration'].min()),
    float(df['Administration'].max()),
    float(df['Administration'].mean())
)

marketing_spend = st.slider(
    "Marketing Spend (₹)",
    float(df['Marketing Spend'].min()),
    float(df['Marketing Spend'].max()),
    float(df['Marketing Spend'].mean())
)

input_df = pd.DataFrame(
    [[rd_spend, admin_spend, marketing_spend]],
    columns=['R&D Spend', 'Administration', 'Marketing Spend']
)

input_scaled = scaler.transform(input_df)
predicted_profit = model.predict(input_scaled)[0]

st.markdown(
    f'<div class="prediction-box">Predicted Profit: ₹ {predicted_profit:,.2f}</div>',
    unsafe_allow_html=True
)

st.markdown('</div>', unsafe_allow_html=True)
