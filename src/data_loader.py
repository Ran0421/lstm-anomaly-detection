import yfinance as yf
import pandas as pd
import numpy as np
from ta.momentum import RSIIndicator

STOCKS = [
    'RELIANCE.NS', 'TCS.NS', 'HDFCBANK.NS', 'INFY.NS',
    'ICICIBANK.NS', 'HINDUNILVR.NS', 'NESTLEIND.NS', 'BRITANNIA.NS',
    'BAJFINANCE.NS', 'MARUTI.NS', 'TITAN.NS', 'SBIN.NS'
]

SECTORS = {
    'RELIANCE.NS': 'Energy',
    'TCS.NS': 'IT',
    'HDFCBANK.NS': 'Banking',
    'INFY.NS': 'IT',
    'ICICIBANK.NS': 'Banking',
    'HINDUNILVR.NS': 'FMCG',
    'NESTLEIND.NS': 'FMCG',
    'BRITANNIA.NS': 'FMCG',
    'BAJFINANCE.NS': 'NBFC',
    'MARUTI.NS': 'Auto',
    'TITAN.NS': 'Consumer',
    'SBIN.NS': 'PSU Banking'
}

START_DATE = '2019-01-01'
END_DATE   = '2024-01-01'

def download_stock_data(ticker: str) -> pd.DataFrame:
    df = yf.download(ticker, start=START_DATE, end=END_DATE, auto_adjust=True)
    df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
    df = df[['Close', 'Volume']].copy()
    df.dropna(inplace=True)
    return df

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    # Daily returns
    df['Returns'] = df['Close'].pct_change()

    # Rolling 7-day volatility of returns
    df['Volatility'] = df['Returns'].rolling(window=7).std()

    # RSI (14-day)
    rsi = RSIIndicator(close=df['Close'], window=14)
    df['RSI'] = rsi.rsi()

    # Normalise volume to log scale (handles large numbers)
    df['Volume'] = np.log1p(df['Volume'])

    df.dropna(inplace=True)
    return df

def load_all_stocks() -> dict:
    """
    Returns dict: {ticker: DataFrame with 5 features}
    Features: Close, Volume, Returns, Volatility, RSI
    """
    data = {}
    for ticker in STOCKS:
        print(f"Downloading {ticker}...")
        df = download_stock_data(ticker)
        df = engineer_features(df)
        data[ticker] = df
        print(f"  {ticker}: {len(df)} trading days, {df.shape[1]} features")
    print(f"\nAll stocks loaded. Date range: {START_DATE} to {END_DATE}")
    return data