# ZexAi - Quantum-Enhanced Crypto Trading MVP

This repository contains the MVP for ZexAi, a Streamlit application that demonstrates a quantum-enhanced portfolio optimization for cryptocurrencies.

## Features

-   **Real-time Data:** Pulls daily price data for 8 major cryptocurrencies using `yfinance`.
-   **Quantum & Classical Optimization:**
    -   **Quantum:** Utilizes the D-Wave Leap Hybrid Sampler to select an optimal subset of assets.
    -   **Classical:** Provides a baseline portfolio optimized for Conditional Value at Risk (CVaR) using `PyPortfolioOpt`.
-   **Performance Comparison:**
    -   Displays a clear table of portfolio weights.
    -   Visualizes cumulative returns with an interactive chart.
    -   Compares the Sharpe ratios of both portfolios.
-   **Sleek UI:** Features a dark-mode, crypto-inspired aesthetic.
-   **Early Access:** Includes an email capture form for users interested in the platform's launch.

## One-Click Deploy

[![Deploy to Streamlit Cloud](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/gh/your-username/your-repo-name/main/app.py)

