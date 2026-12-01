# 📊 Synthetic Financial Time-Series Generator for Stress Testing

A Python-based financial analytics and simulation platform that generates synthetic financial time-series data, simulates extreme market conditions, and evaluates financial risk using statistical analysis and quantitative risk metrics.

The application enables users to compare historical and synthetic market behavior through an interactive Streamlit dashboard, helping explore how different market conditions can affect asset prices, returns, volatility, and portfolio risk.

---

## 🚀 Project Overview

Financial institutions and quantitative analysts use stress testing to understand how financial assets may behave under different market conditions, including periods of elevated volatility and sudden market crashes.

This project provides an interactive framework to:

- Retrieve historical financial market data using Yahoo Finance.
- Clean and preprocess historical asset prices.
- Calculate daily returns and annualized rolling volatility.
- Generate synthetic financial time-series using statistical simulation.
- Simulate different market stress scenarios.
- Calculate important financial risk metrics.
- Compare historical and synthetic return distributions.
- Visualize financial performance through interactive charts.
- Export generated synthetic financial data as CSV files.

The application currently supports stock, bond, and forex market data.

## ✨ Key Features

### 1. Historical Financial Data Collection
- Retrieve historical financial data through Yahoo Finance.
- Supported financial assets:
  - **SPY:** Stock market ETF.
  - **TLT:** Long-term Treasury bond ETF.
  - **EURUSD=X:** EUR/USD forex exchange rate.
- Select custom historical date ranges.
- Handle missing values and invalid closing prices.

### 2. Data Preprocessing and Feature Engineering
- Convert dates and closing prices into appropriate formats.
- Remove invalid and duplicate records.
- Calculate daily percentage returns.
- Calculate 20-day rolling volatility.
- Annualize volatility using 252 trading days.
- Generate descriptive statistical summaries.

### 3. Synthetic Financial Data Generation
- Generate future synthetic daily returns using a normal distribution.
- Estimate historical mean and standard deviation.
- Generate reproducible results using configurable random seeds.
- Calculate synthetic asset prices through compounded returns.
- Generate configurable future time-series data.

### 4. Market Stress Scenario Simulation

The application supports three market scenarios:

| Scenario | Description |
|---|---|
| Normal Market | Uses the original generated synthetic returns. |
| High Volatility | Generates returns with increased volatility. |
| Market Crash | Simulates elevated volatility with additional negative market shocks. |

Users can configure the generation period and random seed through the dashboard.

### 5. Financial Risk Analysis

The application calculates the following financial risk metrics:

| Risk Metric | Description |
|---|---|
| Annualized Volatility | Measures annualized fluctuations in returns. |
| Value at Risk (VaR 95%) | Estimates the loss threshold at the 95% confidence level using historical returns. |
| Conditional Value at Risk (CVaR 95%) | Estimates the average loss in the worst 5% of returns. |
| Maximum Drawdown | Measures the largest observed decline from a previous price peak. |
| Sharpe Ratio | Measures annualized excess return relative to annualized volatility. |

### 6. Statistical Validation
Compare historical and synthetic returns using:

- Mean
- Standard Deviation
- Minimum Return
- Maximum Return
- Skewness
- Kurtosis

Additional capabilities include:
- Historical versus synthetic return distribution comparison.
- Rolling volatility comparison.
- Statistical summary tables.
- Handling of missing and invalid return observations.

### 7. Interactive Streamlit Dashboard

The application provides an interactive dashboard with four analytical sections:

- **Price Comparison:** Historical versus synthetic asset prices.
- **Return Analysis:** Historical and synthetic daily returns.
- **Volatility Analysis:** 20-day annualized rolling volatility.
- **Distribution Analysis:** Comparison of historical and synthetic return distributions.

Additional dashboard features:
- Configurable asset selection.
- Historical date-range selection.
- Market stress scenario selection.
- Synthetic generation period.
- Random seed configuration.
- Risk-free rate configuration.
- Financial KPI cards.
- CSV export functionality.

---

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Manipulation | Pandas, NumPy |
| Financial Data | Yahoo Finance, yfinance |
| Statistical Analysis | SciPy |
| Machine Learning Ecosystem | Scikit-learn |
| Data Visualization | Plotly |
| Dashboard Development | Streamlit |
| Data Export | CSV |
| Testing | Python, Pandas, NumPy |

---

## 🏗️ Project Architecture

The application follows a modular Python architecture, separating data collection, preprocessing, synthetic generation, stress simulation, risk analysis, and validation.

```text
Synthetic-Financial-Time-Series-Generator-for-Stress-Testing/
│
├── app.py
│
├── modules/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── synthetic_generator.py
│   ├── stress_scenarios.py
│   ├── risk_analysis.py
│   └── validation.py
│
├── test_preprocessing.py
├── test_synthetic_generator.py
├── test_stress_scenarios.py
├── test_risk_analysis.py
├── test_validation.py
│
├── requirements.txt
├── README.md
├── .gitignore
│
└── Screenshots/
```

### Module Description

| File | Responsibility |
|---|---|
| `app.py` | Main Streamlit application and interactive dashboard. |
| `data_loader.py` | Downloads historical financial data from Yahoo Finance. |
| `preprocessing.py` | Cleans historical data and calculates returns and volatility. |
| `synthetic_generator.py` | Generates synthetic financial returns and prices. |
| `stress_scenarios.py` | Applies normal, high-volatility, and market-crash scenarios. |
| `risk_analysis.py` | Calculates financial risk metrics. |
| `validation.py` | Compares historical and synthetic statistical characteristics. |

---

## ⚙️ Installation and Setup

Follow these steps to run the project locally.

### Prerequisites

- Python 3.10 or higher recommended.
- pip package manager.
- Git.
- Internet connection for downloading Yahoo Finance data.

### Step 1: Clone the Repository

```bash
git clone https://github.com/ShivamRawat-Hqlive/Synthetic-Financial-Time-Series-Generator-for-Stress-Testing.git
```

### Step 2: Navigate to the Project Directory

```bash
cd Synthetic-Financial-Time-Series-Generator-for-Stress-Testing
```

### Step 3: Create a Virtual Environment

```bash
python -m venv .venv
```

### Step 4: Activate the Virtual Environment

**Windows:**

```bash
.venv\Scripts\activate
```

**macOS / Linux:**

```bash
source .venv/bin/activate
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Run the Application

```bash
streamlit run app.py
```

The application will open in your default browser.

Default local URL:

```text
http://localhost:8501
```

---

## 📈 How to Use the Application

1. Launch the Streamlit application.
2. Select a financial asset:
   - Stock (SPY)
   - Bond (TLT)
   - Forex (EURUSD=X)
3. Choose the historical start and end dates.
4. Select a market stress scenario.
5. Configure the number of synthetic generation days.
6. Set a random seed for reproducibility.
7. Configure the annual risk-free rate.
8. Click **Generate Analysis**.
9. Explore the historical and synthetic price comparison.
10. Analyze returns, volatility, and distribution patterns.
11. Review statistical validation results.
12. Examine financial risk metrics.
13. Export the generated synthetic dataset as a CSV file.

---

## 🧮 Methodology

### 1. Daily Return Calculation

Daily percentage returns are calculated using:

```python
Daily_Return = Close.pct_change()
```

### 2. Annualized Volatility

The 20-day rolling standard deviation is annualized using:

\[
\sigma_{annual} = \sigma_{daily}\sqrt{252}
\]

### 3. Synthetic Return Generation

Synthetic returns are sampled from a normal distribution using the historical mean and standard deviation:

\[
R_t \sim \mathcal{N}(\mu,\sigma^2)
\]

Where:

- \(R_t\) = Synthetic daily return.
- \(\mu\) = Historical mean daily return.
- \(\sigma\) = Historical standard deviation of daily returns.

### 4. Synthetic Price Calculation

Synthetic prices are calculated through compounding:

\[
P_t = P_{t-1}(1+R_t)
\]

Where:

- \(P_t\) = Current synthetic price.
- \(P_{t-1}\) = Previous synthetic price.
- \(R_t\) = Synthetic daily return.

### 5. Value at Risk (VaR)

The 95% historical VaR is calculated using the fifth percentile of daily returns:

\[
VaR_{95} = \max(-Q_{0.05}(R),0)
\]

### 6. Conditional Value at Risk (CVaR)

CVaR estimates the average loss among returns at or below the fifth percentile:

\[
CVaR_{95} = \max(-E[R \mid R \leq Q_{0.05}],0)
\]

These metrics use a positive-loss convention.

---

## 🧪 Testing

The project includes separate Python test scripts for validating its core functionality.

| Test File | Testing Focus |
|---|---|
| `test_preprocessing.py` | Daily returns, rolling volatility, and data preprocessing. |
| `test_synthetic_generator.py` | Synthetic data generation, positive prices, and reproducibility. |
| `test_stress_scenarios.py` | Market scenarios, volatility changes, and crash shocks. |
| `test_risk_analysis.py` | Risk metrics, finite values, and edge cases. |
| `test_validation.py` | Statistical comparisons and rolling volatility analysis. |

Run individual tests:

```bash
python test_preprocessing.py
python test_synthetic_generator.py
python test_stress_scenarios.py
python test_risk_analysis.py
python test_validation.py
```

**Note:** The test scripts download historical SPY data from Yahoo Finance, so an internet connection is required.

---

## 🔍 Limitations and Future Improvements

The current implementation provides a statistical simulation framework rather than a production-grade financial forecasting or risk engine.

Potential improvements include:

- Implementing Monte Carlo simulation with multiple correlated asset paths.
- Introducing GARCH models for time-varying volatility.
- Exploring Student's t-distribution to model heavy-tailed returns.
- Incorporating historical crisis datasets for scenario calibration.
- Adding correlation and covariance analysis across multiple assets.
- Implementing portfolio-level risk calculations.
- Adding backtesting and model performance evaluation.
- Integrating advanced time-series forecasting techniques.
- Adding downloadable historical and synthetic comparison reports.

**Important modeling limitation:** The current synthetic generator assumes independently sampled, normally distributed daily returns using historical mean and standard deviation. It does not explicitly model volatility clustering, serial correlation, fat tails, or cross-asset dependencies. Therefore, generated data should not be treated as realistic market forecasts or used directly for investment decisions.

---

## 💼 Real-World Applications

This project demonstrates concepts relevant to:

- Financial Risk Management
- Quantitative Finance
- Financial Data Analytics
- Market Stress Testing
- Portfolio Risk Assessment
- Synthetic Data Generation
- Statistical Simulation
- Financial Modeling

---

## 👨‍💻 Author

**Shivam Rawat**

B.Tech – Computer Science and Engineering

**Technical Interests:** Python Development | Artificial Intelligence | Machine Learning | Data Science | Financial Analytics

- GitHub: [ShivamRawat-Hqlive](https://github.com/ShivamRawat-Hqlive)
- LinkedIn: [Connect with me](https://www.linkedin.com/in/shivam-rawat-95a71b175/)

---

## ⭐ Support

If you find this project useful or interesting, consider giving the repository a ⭐ on GitHub.

Contributions, suggestions, and feedback are welcome.

---

**Disclaimer:** This project is developed for educational, research, and analytical purposes only. Synthetic financial data and calculated risk metrics are simulations and should not be considered financial advice, investment recommendations, or guarantees of future market behavior.
