import sys
sys.path.append('/Users/ranjeetamashal/lstm-anomaly-detection')

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional
import time
import numpy as np
import torch

from src.data_loader import download_stock_data, engineer_features, STOCKS
from src.preprocessor import prepare_stock, WINDOW
from src.model import build_model
from src.trainer import train_model, compute_reconstruction_errors
from src.anomaly_detector import run_full_detection

app = FastAPI(
    title="LSTM Anomaly Detection API",
    description="Real-time anomaly detection on NSE stock time series",
    version="1.0.0"
)

# ── Request / Response schemas ──────────────────────────────────────────────

class DetectionRequest(BaseModel):
    ticker: str
    start_date: Optional[str] = "2019-01-01"
    end_date: Optional[str]   = "2024-01-01"
    epochs: Optional[int]     = 30            # fewer epochs for API speed

class AnomalyWindow(BaseModel):
    window_index: int
    reconstruction_error: float
    is_anomaly: bool
    cluster_label: Optional[int]

class DetectionResponse(BaseModel):
    ticker: str
    total_windows: int
    anomaly_count: int
    anomaly_rate_pct: float
    threshold: float
    silhouette_score: Optional[float]
    inference_time_ms: float
    top_anomalies: list[AnomalyWindow]   # top 10 highest error windows

# ── Health check ─────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": "LSTM Autoencoder",
        "supported_tickers": STOCKS
    }

# ── Supported tickers ────────────────────────────────────────────────────────

@app.get("/tickers")
def list_tickers():
    return {"tickers": STOCKS}

# ── Main detection endpoint ──────────────────────────────────────────────────

@app.post("/detect-anomalies", response_model=DetectionResponse)
def detect_anomalies(request: DetectionRequest):

    # Validate ticker
    if request.ticker not in STOCKS:
        raise HTTPException(
            status_code=400,
            detail=f"Ticker {request.ticker} not supported. "
                   f"Use /tickers to see available options."
        )

    start_time = time.time()

    try:
        # 1. Download and engineer features
        import yfinance as yf
        import pandas as pd

        df = yf.download(
            request.ticker,
            start=request.start_date,
            end=request.end_date,
            auto_adjust=True
        )
        df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
        df = df[['Close', 'Volume']].copy()
        df.dropna(inplace=True)
        df = engineer_features(df)

        if len(df) < WINDOW + 10:
            raise HTTPException(
                status_code=400,
                detail=f"Insufficient data for {request.ticker} "
                       f"in date range {request.start_date} to {request.end_date}"
            )

        # 2. Prepare sequences
        sequences, scaler = prepare_stock(df)

        # 3. Train model
        model = build_model(n_features=5)
        model, _ = train_model(model, sequences, epochs=request.epochs)

        # 4. Compute reconstruction errors
        errors = compute_reconstruction_errors(model, sequences)

        # 5. Detect anomalies + cluster
        results = run_full_detection(errors)

        # 6. Measure inference time
        inference_time_ms = (time.time() - start_time) * 1000

        # 7. Build top anomalies list (top 10 by reconstruction error)
        anomaly_indices = results['anomaly_indices']
        cluster_labels  = results['cluster_labels']

        top_idx = anomaly_indices[
            np.argsort(errors[anomaly_indices])[::-1][:10]
        ]

        top_anomalies = []
        for i, idx in enumerate(top_idx):
            label = None
            if cluster_labels is not None:
                # find position of idx in anomaly_indices
                pos = np.where(anomaly_indices == idx)[0]
                if len(pos) > 0:
                    label = int(cluster_labels[pos[0]])

            top_anomalies.append(AnomalyWindow(
                window_index=int(idx),
                reconstruction_error=float(errors[idx]),
                is_anomaly=True,
                cluster_label=label
            ))

        return DetectionResponse(
            ticker=request.ticker,
            total_windows=int(len(errors)),
            anomaly_count=int(results['anomaly_flags'].sum()),
            anomaly_rate_pct=float(results['anomaly_flags'].mean() * 100),
            threshold=float(results['threshold']),
            silhouette_score=float(results['silhouette_score'])
                             if results['silhouette_score'] else None,
            inference_time_ms=round(inference_time_ms, 2),
            top_anomalies=top_anomalies
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))