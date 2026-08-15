import numpy as np
from sklearn.preprocessing import MinMaxScaler

FEATURES   = ['Close', 'Volume', 'Returns', 'Volatility', 'RSI']
WINDOW     = 30   # 30-day sliding window
STEP       = 1    # slide by 1 day

def normalise(df):
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(df[FEATURES])
    return scaled, scaler

def create_sequences(scaled: np.ndarray, window: int = WINDOW, step: int = STEP):
    """
    Convert scaled time series into overlapping windows
    Shape: (n_windows, window_size, n_features)
    """
    sequences = []
    for i in range(0, len(scaled) - window, step):
        sequences.append(scaled[i:i + window])
    return np.array(sequences)

def prepare_stock(df):
    """Full pipeline for one stock: normalise → sequence"""
    scaled, scaler = normalise(df)
    sequences = create_sequences(scaled)
    print(f"  Sequences shape: {sequences.shape}")
    return sequences, scaler

def prepare_all_stocks(data: dict):
    """
    Returns:
        all_sequences: dict {ticker: np.array of shape (n_windows, 30, 5)}
        all_scalers:   dict {ticker: fitted MinMaxScaler}
    """
    all_sequences = {}
    all_scalers   = {}
    for ticker, df in data.items():
        print(f"Preparing {ticker}...")
        seqs, scaler = prepare_stock(df)
        all_sequences[ticker] = seqs
        all_scalers[ticker]   = scaler
    return all_sequences, all_scalers