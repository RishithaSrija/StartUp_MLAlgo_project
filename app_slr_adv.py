import streamlit as st
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_percentage_error

# Page Configuration
st.set_page_config(page_title="Startup SLR", layout="centered")
   

# Load CSS
def load_css(file):
    with open(file) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

load_css("style.css")

st.markdown("""
<div class='card'> 
    <h1>Simple Linear Regression</h1>
    <p>Predict <b>Profit</b> based on <b>Marketing Spend</b></p>
</div>
""", unsafe_allow_html=True)


# Load Data
@st.cache_data
def load_data():
    df = pd.read_csv("50_Startups.csv")
    df.columns = df.columns.str.strip()
    return df

df = load_data()

# Data Preview
st.markdown("""
<div class="card">
    <h2>Dataset Preview</h2>
</div>
""", unsafe_allow_html=True)

st.dataframe(df.head())


# Prepare Data
X = df[['Marketing Spend']]
y = df['Profit']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train Model

model = LinearRegression()
model.fit(X_train_scaled, y_train)

y_pred = model.predict(X_test_scaled)

# Metrics
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)
mape = mean_absolute_percentage_error(y_test, y_pred)

# Visualization
st.markdown("""
<div class="card">
    <h2>Marketing Spend vs Profit</h2>
</div>
""", unsafe_allow_html=True)

fig, ax = plt.subplots()

ax.scatter(X, y, alpha=0.6)

X_sorted = np.sort(X.values, axis=0)
X_sorted_df = pd.DataFrame(X_sorted, columns=['Marketing Spend'])
X_sorted_scaled = scaler.transform(X_sorted_df)

ax.plot(X_sorted, model.predict(X_sorted_scaled), color='red')

ax.set_xlabel("Marketing Spend (₹)")
ax.set_ylabel("Profit (₹)")

st.pyplot(fig)

# Model Performance
st.markdown(f"""
<div class="card">
    <h2>Model Performance</h2>
    <p>
    <b>Coefficient:</b> {model.coef_[0]:.3f}<br>
    <b>Intercept:</b> {model.intercept_:.3f}<br>
    <b>RMSE:</b> {rmse:.2f}<br>
    <b>R² Score:</b> {r2:.3f}<br>
    <b>MAPE:</b> {mape:.2%}
    </p>
</div>
""", unsafe_allow_html=True)

# Prediction Section
st.markdown("""
<div class="card">
    <h2>Profit Prediction</h2>
</div>
""", unsafe_allow_html=True)

marketing_spend = st.slider(
    "Marketing Spend (₹)",
    float(X.min().iloc[0]),
    float(X.max().iloc[0]),
    float(X.mean().iloc[0])
)

input_df = pd.DataFrame(
    [[marketing_spend]],
    columns=['Marketing Spend']
)

input_scaled = scaler.transform(input_df)
predicted_profit = model.predict(input_scaled)[0]

st.markdown(f'''
    <div class="prediction-box" >
        Predicted Profit: ₹ {predicted_profit:,.2f}
    </div>''',unsafe_allow_html=True)

