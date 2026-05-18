import streamlit as st
import yfinance as yf
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.stats import norm
from datetime import datetime

# --- BLACK-SCHOLES ENGINE ---
def black_scholes_call(S, K, T, r, sigma):
    if T <= 0:
        return max(0.0, S - K), 0.0, 0.0
    if sigma <= 0:
        sigma = 0.01  # Prevent division by zero if IV is non-existent
        
    d1 = (np.log(S / K) + (r + (sigma ** 2) / 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    
    call_price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    delta = norm.cdf(d1)
    theta = (- (S * norm.pdf(d1) * sigma) / (2 * np.sqrt(T)) 
             - r * K * np.exp(-r * T) * norm.cdf(d2)) / 365 
    
    return call_price, delta, theta

# --- UI APP CONFIG ---
st.set_page_config(layout="wide", page_title="Live Yahoo Finance Options Dashboard")
st.title("🦅 Live Options Analytics Engine (Powered by Yahoo Finance)")

# --- SIDEBAR CONTROL PANEL ---
st.sidebar.header("🔍 Market Data Pull")
ticker_input = st.sidebar.text_input("Enter Ticker Symbol", "AAPL").upper().strip()

# Fetch Core Live Stock Data
@st.cache_data(ttl=60) # Cache data for 60 seconds to avoid spamming Yahoo Finance
def fetch_stock_data(symbol):
    try:
        tk = yf.Ticker(symbol)
        # Handle fast-updating live price data
        price = tk.fast_info['lastPrice'] 
        expirations = tk.options
        return tk, price, expirations
    except Exception as e:
        return None, None, None

ticker_obj, current_stock_price, expiry_dates = fetch_stock_data(ticker_input)

if ticker_obj is None or current_stock_price is None:
    st.error(f"Could not fetch data for ticker '{ticker_input}'. Please check the symbol or connectivity.")
    st.stop()

st.sidebar.markdown(f"**Live {ticker_input} Price:** `${current_stock_price:.2f}`")

# Expiration Date Selector
selected_expiry = st.sidebar.selectbox("Select Expiration Date (DTE)", expiry_dates)

# Calculate days left to expiration
expiry_dt = datetime.strptime(selected_expiry, "%Y-%m-%d")
today = datetime.now()
days_to_exp = max((expiry_dt - today).days, 1)
st.sidebar.caption(f"Days to Expiration: {days_to_exp} days")

# Fetch Chain Data for selected expiry
@st.cache_data(ttl=60)
def fetch_options_chain(tk_obj, expiry):
    chains = tk_obj.option_chain(expiry)
    return chains.calls # Focus on Call Options chains for this workspace

calls_df = fetch_options_chain(ticker_obj, selected_expiry)

# Let user pick Strike from real available strikes
available_strikes = calls_df['strike'].tolist()
# Default to an At-The-Money strike index
closest_strike_idx = min(range(len(available_strikes)), key=lambda i: abs(available_strikes[i]-current_stock_price))
selected_strike = st.sidebar.selectbox("Select Strike Price ($)", available_strikes, index=closest_strike_idx)

# Extract real market parameters matching that specific contract row
contract_row = calls_df[calls_df['strike'] == selected_strike].iloc[0]
market_ask_premium = float(contract_row['ask'])
market_iv = float(contract_row['impliedVolatility'])

# Fallback constraints if market closed or data is distorted
if market_ask_premium <= 0:
    market_ask_premium = float(contract_row['lastPrice'])

st.sidebar.markdown("---")
st.sidebar.header("🎯 Simulation Target Scenario")
target_stock_price = st.sidebar.number_input("Target Stock Price ($)", value=float(np.round(current_stock_price * 1.1, 2)), step=1.0)
days_passed = st.sidebar.slider("Days Passed Since Entering Position", min_value=0, max_value=days_to_exp, value=int(days_to_exp * 0.3))
target_iv_shift = st.sidebar.slider("Volatility Shift (IV Change %)", min_value=-50, max_value=50, value=0)

# --- ENGINE PROCESSING ---
r_rate = 0.045 # Fixed standard risk-free rate (4.5%)
T_entry = days_to_exp / 365.0
T_scenario = max((days_to_exp - days_passed), 0.001) / 365.0
simulated_iv = max(market_iv + (target_iv_shift / 100.0), 0.01)

# Dynamic Math Calculations
entry_theoretical, entry_delta, entry_theta = black_scholes_call(current_stock_price, selected_strike, T_entry, r_rate, market_iv)
target_theoretical, target_delta, target_theta = black_scholes_call(target_stock_price, selected_strike, T_scenario, r_rate, simulated_iv)

# P&L Formulas
breakeven_at_expiry = selected_strike + market_ask_premium
net_pnl_per_contract = (target_theoretical - market_ask_premium) * 100

# True Probability of Profit calculation mapped to real market IV
d1_be = (np.log(current_stock_price / breakeven_at_expiry) + (r_rate + (market_iv ** 2) / 2) * T_entry) / (market_iv * np.sqrt(T_entry))
prob_of_profit = norm.cdf(d1_be) * 100

# --- MAIN DASHBOARD INTERFACE ---
st.header(f"📊 Dashboard Analysis for {ticker_input} ${selected_strike} Call (Exp: {selected_expiry})")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Simulated P&L (per contract)", f"${net_pnl_contract:,.2f}" if 'net_pnl_contract' in locals() else f"${net_pnl_per_contract:,.2f}",
            delta=f"${net_pnl_per_contract:,.2f}" if net_pnl_per_contract >= 0 else f"${net_pnl_per_contract:,.2f}")
col2.metric("Probability of Profit (POP)", f"{prob_of_profit:.1f}%")
col3.metric("Live Market Ask (Premium)", f"${market_ask_premium:.2f}")
col4.metric("Market Implied Volatility (IV)", f"{market_iv*100:.1f}%")

st.markdown("---")

# Generate Matrix Datasets for Plotting
price_range = np.linspace(current_stock_price * 0.85, current_stock_price * 1.2, 15)
time_range = np.linspace(days_to_exp, 0, 10)

# TAB 1: Growth Engine Visualization
tab1, tab2 = st.tabs(["📈 Growth (Price vs. Time Matrix)", "🌪️ Volatility Crush/Spike Simulation"])

with tab1:
    st.subheader("Growth Matrix: Profit Dynamics Across Asset Price & Time")
    st.caption("This interactive heatmap models the exact non-linear relationship between underlying growth and time decay.")
    
    z_pnl = []
    for p in price_range:
        row = []
        for t in time_range:
            t_years = t / 365.0
            theoretical, _, _ = black_scholes_call(p, selected_strike, t_years, r_rate, simulated_iv)
            pnl = (theoretical - market_ask_premium) * 100
            row.append(pnl)
        z_pnl.append(row)
        
    fig_price_time = go.Figure(data=go.Heatmap(
        z=z_pnl,
        x=[f"{int(t)} DTE" for t in time_range],
        y=np.round(price_range, 2),
        colorscale='RdYlGn',
        zmid=0
    ))
    fig_price_time.update_layout(xaxis_title="Time Remaining (Theta Decay)", yaxis_title="Underlying Stock Price (Growth)")
    st.plotly_chart(fig_price_time, use_container_width=True)

with tab2:
    st.subheader("Volatility Matrix: IV Fluctuations vs. Time Decay")
    st.caption("This view maps out how changes in Implied Volatility (Vega) impact option values as time passes (assumes asset price remains constant at your target price).")
    
    iv_range = np.linspace(max(0.05, market_iv - 0.2), market_iv + 0.3, 15)
    
    z_iv = []
    for iv in iv_range:
        row = []
        for t in time_range:
            t_years = t / 365.0
            theoretical, _, _ = black_scholes_call(target_stock_price, selected_strike, t_years, r_rate, iv)
            pnl = (theoretical - market_ask_premium) * 100
            row.append(pnl)
        z_iv.append(row)
        
    fig_iv_time = go.Figure(data=go.Heatmap(
        z=z_iv,
        x=[f"{int(t)} DTE" for t in time_range],
        y=[f"{int(iv*100)}%" for iv in iv_range],
        colorscale='RdYlGn',
        zmid=0
    ))
    fig_iv_time.update_layout(xaxis_title="Time Remaining (Theta Decay)", yaxis_title="Implied Volatility (IV Shift)")
    st.plotly_chart(fig_iv_time, use_container_width=True)