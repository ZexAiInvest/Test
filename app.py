import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
from pypfopt import EfficientFrontier, risk_models, expected_returns, EfficientCVaR
from dwave.system import LeapHybridSampler
from datetime import datetime, timedelta

# --- App Configuration ---
st.set_page_config(
    page_title="ZexAi - Quantum Crypto Trading",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Custom CSS for Dark Mode ---
st.markdown(
    """
    <style>
    .stApp {
        background-color: #0E1117;
        color: #FAFAFA;
    }
    .stSidebar {
        background-color: #161A25;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- Main App ---
def main():
    """Main function to run the Streamlit app."""
    st.title("ZexAi - Quantum-Enhanced Crypto Trading")
    st.markdown(
        """
        Welcome to the future of crypto trading. ZexAi leverages quantum computing
        to optimize your portfolio for maximum returns.
        """
    )

    # --- Data Fetching ---
    cryptos = ["BTC-USD", "ETH-USD", "SOL-USD", "AVAX-USD", "LINK-USD", "UNI-USD", "AAVE-USD", "MATIC-USD"]
    data = get_crypto_data(cryptos)

    # --- Portfolio Optimization ---
    mu = expected_returns.mean_historical_return(data)
    S = risk_models.CovarianceShrinkage(data).ledoit_wolf()

    returns = data.pct_change().dropna()
    classical_weights = classical_optimization(mu, returns)
    quantum_weights = quantum_optimization(mu, S, returns)

    # --- Display Results ---
    display_results(classical_weights, quantum_weights, data, returns)

    # --- Early Access Form ---
    get_early_access()

def get_crypto_data(cryptos):
    """Downloads historical price data for the given cryptocurrencies for the past year."""
    end_date = datetime.today()
    start_date = end_date - timedelta(days=365)
    data = yf.download(cryptos, start=start_date, end=end_date)
    return data['Close'].dropna()

def classical_optimization(mu, returns):
    """Performs classical portfolio optimization using CVaR."""
    ec = EfficientCVaR(mu, returns)
    weights = ec.min_cvar()
    cleaned_weights = ec.clean_weights()
    return cleaned_weights

def quantum_optimization(mu, S, returns):
    """Performs quantum portfolio optimization using asset selection."""

    # --- Parameters ---
    num_assets = len(mu)
    num_select = 4  # Select 4 assets

    # Risk aversion parameter (can be tuned)
    q = np.mean(mu)

    # Penalty for constraint (must be larger than other terms)
    P = np.max(np.abs(S.values)) * num_assets

    # --- Build the QUBO ---
    Q = S.copy()
    # Add linear terms to the diagonal
    for i in range(num_assets):
        Q.iloc[i, i] -= q * mu.iloc[i]

    # Add constraint penalty: P * (sum(x_i) - num_select)^2
    for i in range(num_assets):
        Q.iloc[i, i] += P * (1 - 2 * num_select)
        for j in range(i + 1, num_assets):
            Q.iloc[i, j] += 2 * P
            Q.iloc[j, i] += 2 * P

    Q_dict = {(i, j): Q.iloc[i, j] for i in range(num_assets) for j in range(num_assets)}

    # --- Run the Sampler ---
    try:
        sampler = LeapHybridSampler()
        response = sampler.sample_qubo(Q_dict, label='ZexAi Portfolio Optimization')
        sample = response.first.sample
        selected_indices = [i for i, val in sample.items() if val == 1]

        if not selected_indices or len(selected_indices) != num_select:
             st.warning("Quantum optimizer failed to find a valid portfolio. Falling back to classical.")
             return classical_optimization(mu, returns)

        # --- Calculate weights for selected assets ---
        selected_assets = mu.index[selected_indices]
        mu_selected = mu[selected_assets]
        S_selected = S.loc[selected_assets, selected_assets]

        ef_selected = EfficientFrontier(mu_selected, S_selected)
        weights_selected = ef_selected.max_sharpe()
        cleaned_weights_selected = ef_selected.clean_weights()

        final_weights = pd.Series(0.0, index=mu.index)
        for asset, weight in cleaned_weights_selected.items():
            final_weights[asset] = weight

        return final_weights

    except Exception as e:
        st.error(f"D-Wave Sampler Error: {e}")
        st.info("Ensure your D-Wave API token is configured as DWAVE_API_TOKEN.")
        st.info("Falling back to classical optimization.")
        return classical_optimization(mu, returns)

def display_results(classical_weights, quantum_weights, data, returns):
    """Displays the optimization results."""
    st.subheader("Portfolio Weights")

    # Combine weights into a single DataFrame
    weights_df = pd.DataFrame(
        {
            "Classical": classical_weights,
            "Quantum": quantum_weights,
        }
    )
    st.dataframe(weights_df.style.format("{:.2%}"))

    # --- Performance Visualization ---
    st.subheader("Cumulative Returns")

    # Calculate portfolio returns
    classical_returns = (returns * classical_weights).sum(axis=1)
    quantum_returns = (returns * quantum_weights).sum(axis=1)
    cumulative_classical_returns = (1 + classical_returns).cumprod()
    cumulative_quantum_returns = (1 + quantum_returns).cumprod()

    # Create a DataFrame for plotting
    returns_df = pd.DataFrame(
        {
            "Classical": cumulative_classical_returns,
            "Quantum": cumulative_quantum_returns,
        }
    )
    st.line_chart(returns_df)

    # --- Sharpe Ratio Comparison ---
    st.subheader("Sharpe Ratio")
    classical_sharpe = (classical_returns.mean() / classical_returns.std()) * np.sqrt(252)
    quantum_sharpe = (quantum_returns.mean() / quantum_returns.std()) * np.sqrt(252)

    col1, col2 = st.columns(2)
    col1.metric("Classical Sharpe Ratio", f"{classical_sharpe:.2f}")
    col2.metric("Quantum Sharpe Ratio", f"{quantum_sharpe:.2f}")

def get_early_access():
    """Displays an email capture form for early access."""
    st.sidebar.title("Get Early Access")
    with st.sidebar.form(key="early_access_form"):
        email = st.text_input("Enter your email")
        submit_button = st.form_submit_button(label="Notify Me")

        if submit_button:
            st.sidebar.success(f"Thank you! We'll notify {email} at launch.")

if __name__ == "__main__":
    main()
