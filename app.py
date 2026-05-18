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

# --- FETCH CORE LIVE STOCK DATA (UPGRADED FOR CLOUD RESILIENCY) ---
@st.cache_data(ttl=60)
def fetch_stock_data(symbol):
    try:
        tk = yf.Ticker(symbol)
        
        # Resilient price fetching fallback for shared cloud server IPs
        try:
            price = tk.fast_info['lastPrice']
        except Exception:
            hist = tk.history(period="1d")
            if not hist.empty:
                price = float(hist['Close'].iloc[-1])
            else:
                price = None
                
        expirations = tk.options
        return tk, price, expirations
    except Exception:
        return None, None, None

ticker_obj, current_stock_price, expiry_dates = fetch_stock_data(ticker_input)

# Fallback gate to catch missing or throttled API returns
if ticker_obj is None or current_stock_price is None or not expiry_dates:
    st.error(f"⚠️ Yahoo Finance throttled or couldn't find active options data for '{ticker_input}'.")
    st.info("💡 Tip: Try a highly liquid benchmark ticker like **AAPL**, **TSLA**, or **SPY** to clear the connection pipeline, or try refreshing your app screen in a few moments.")
    st.stop()

st.sidebar.markdown(f"**Live {ticker_input} Price:** `${current_stock_price:.2f}`")

# Expiration Date Selector
selected_expiry = st.sidebar.selectbox("Select Expiration Date", expiry_dates)

# Calculate days left to expiration
expiry_dt = datetime.strptime(selected_expiry, "%Y-%m-%d")
today = datetime.now()
days_to_exp = max((expiry_dt - today).days, 1)
st.sidebar.caption(f"Days to Expiration: {days_to_exp} days")

# Fetch Chain Data for selected expiry
@st.cache_data(ttl=60)
def fetch_options_chain(tk_obj, expiry):
    try:
        chains = tk_obj.option_chain(expiry)
        return chains.calls
    except Exception:
        return None

calls_df = fetch_options_chain(ticker_obj, selected_expiry)

if calls_df is None or calls_df.empty:
    st.error(f"Could not load the options chain matrix for {selected_expiry}. The data feed may be temporarily restricted.")
    st.stop()

# Let user pick Strike from real available strikes
available_strikes = calls_df['strike'].tolist()
closest_strike_idx = min(range(len(available_strikes)), key=lambda i: abs(available_strikes[i]-current_stock_price))
selected_strike = st.sidebar.selectbox("Select Strike Price ($)", available_strikes, index=closest_strike_idx)

# Extract real market parameters matching that specific contract row
contract_row = calls_df[calls_df['strike'] == selected_strike].iloc[0]
market_ask_premium = float(contract_row['ask'])
market_iv = float(contract_row['impliedVolatility'])

# Extra guardrails against bad or empty quote feeds during market off-hours
if market_ask_premium <= 0:
    market_ask_premium = float(contract_row['lastPrice']) if float(contract_row['lastPrice']) > 0 else 1.00

st.sidebar.markdown("---")
st.sidebar.header("🎯 Simulation Target Scenario")
target_stock_price = st.sidebar.number_input("Target Stock Price ($)", value=float(np.round(current_stock_price * 1.1, 2)), step=1.0)
days_passed = st.sidebar.slider("Days Passed Since Entering Position", min_value=0, max_value=days_to_exp, value=int(days_to_exp * 0.3))
target_iv_shift = st.sidebar.slider("Volatility Shift (IV Change %)", min_value=-50, max_value=50, value=0)

# --- SIMULATION CALCULATIONS ---
r_rate = 0.045  # Standardized risk-free rate assumption (4.5%)
T_entry = days_to_exp / 365.0
T_scenario = max((days_to_exp - days_passed), 0.001) / 365.0
simulated_iv = max(market_iv + (target_iv_shift / 100.0), 0.01)

# Math Runs
entry_theoretical, entry_delta, entry_theta = black_scholes_call(current_stock_price, selected_strike, T_entry, r_rate, market_iv)
target_theoretical, target_delta, target_theta = black_scholes_call(target_stock_price, selected_strike, T_scenario, r_rate, simulated_iv)

# Performance Math
breakeven_at_expiry = selected_strike + market_ask_premium
net_pnl_per_contract = (target_theoretical - market_ask_premium) * 100

# Analytical Probability of Profit Calculation
d1_be = (np.log(current_stock_price / breakeven_at_expiry) + (r_rate + (market_iv ** 2) / 2) * T_entry) / (market_iv * np.sqrt(T_entry))
prob_of_profit = norm.cdf(d1_be) * 100

# --- MAIN DASHBOARD VIEW ---
st.header(f"📊 Dashboard Analysis for {ticker_input} ${selected_strike} Call (Exp: {selected_expiry})")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Simulated P&L
