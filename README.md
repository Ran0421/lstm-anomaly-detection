# LSTM Autoencoder Anomaly Detection on NSE Financial Data

> Detecting anomalous market microstructure patterns across 12 Nifty50 stocks using LSTM Autoencoders trained on multivariate time series — **zero labels used**, purely unsupervised.

---

## Why LSTM Autoencoder for Anomaly Detection?

Standard stock analysis flags anomalies using rule-based thresholds (e.g. price drop >5%). This project takes a fundamentally different approach: **let the model learn what "normal" looks like, then flag deviations automatically.**

An autoencoder learns to compress and reconstruct normal patterns. When it encounters an anomaly:

```
Normal day   → Autoencoder reconstructs well  → Low reconstruction error  → NORMAL
Anomalous day → Autoencoder fails to reconstruct → High reconstruction error → FLAGGED
```

**Why LSTM specifically?**
Stock data is sequential — today's price depends on yesterday's. LSTM captures these temporal dependencies through its gating mechanism, making it far more suitable than a standard dense autoencoder for time series.

**What DBSCAN adds:**
After the LSTM flags anomalous windows, DBSCAN clusters them — separating isolated one-off anomalies from clustered market-wide events (like the COVID crash). Silhouette score measures how well-separated these clusters are.

---

## End-to-End Pipeline

```
yfinance API
     ↓
Raw OHLCV data (12 stocks × 5 years: 2019–2024)
     ↓
Feature Engineering
(daily returns, rolling volatility, RSI, log volume)
     ↓
Sliding window sequences (30-day windows, step=1)
     ↓
LSTM Autoencoder training (on first 80% — normal behaviour)
     ↓
Reconstruction error computation (all windows)
     ↓
Anomaly thresholding (95th percentile of reconstruction error)
     ↓
DBSCAN clustering on anomalous windows
     ↓
Silhouette score + visualisation
```

---

## Dataset

**12 Nifty50 stocks across 6 sectors — 5 years (Jan 2019 – Jan 2024)**

| Stock | Sector |
|---|---|
| RELIANCE.NS | Energy / Conglomerate |
| TCS.NS | IT |
| INFY.NS | IT |
| HDFCBANK.NS | Banking |
| ICICIBANK.NS | Banking |
| SBIN.NS | PSU Banking |
| BAJFINANCE.NS | NBFC |
| HINDUNILVR.NS | FMCG |
| NESTLEIND.NS | FMCG |
| BRITANNIA.NS | FMCG |
| MARUTI.NS | Auto |
| TITAN.NS | Consumer |

**Features engineered per stock (5 total):**

| Feature | Description |
|---|---|
| Close | Adjusted closing price |
| Volume | Log-transformed daily volume |
| Returns | Daily percentage change in price |
| Volatility | Rolling 7-day standard deviation of returns |
| RSI | 14-day Relative Strength Index |

**Sequence shape per stock:** (1,192 windows × 30 days × 5 features)

Data downloaded automatically via `yfinance` — no manual download needed.

---

## Project Structure

```
lstm-anomaly-detection/
├── data/
│   └── .gitkeep                  ← data downloaded at runtime via yfinance
├── src/
│   ├── __init__.py
│   ├── data_loader.py            — yfinance download + feature engineering
│   ├── preprocessor.py           — normalisation + sliding window sequences
│   ├── model.py                  — LSTM Autoencoder architecture (119K params)
│   ├── trainer.py                — training loop + reconstruction error computation
│   ├── anomaly_detector.py       — p95 thresholding + DBSCAN clustering
│   └── visualiser.py             — reconstruction error, cluster, price overlay plots
├── notebooks/
│   └── lstm_anomaly_detection.ipynb   — end-to-end walkthrough
├── outputs/
│   ├── training_loss_*.png
│   ├── anomalies_*.png
│   ├── clusters_*.png
│   ├── price_anomalies_*.png
│   └── summary_all_stocks.png
└── README.md
```

---

## Model Architecture

```
Input: (batch, 30 days, 5 features)
         ↓
LSTM Encoder (2 layers, hidden=64)
         ↓
Fully Connected → Latent space (8 dimensions)
         ↓
Fully Connected → Expand back (hidden=64)
         ↓
LSTM Decoder (2 layers, hidden=64)
         ↓
Output Layer → Reconstruction (batch, 30 days, 5 features)
```

**Key design choices:**
- **8-dimensional latent space** — forces the model to compress 5×30=150 values into 8, learning only the most essential patterns
- **2-layer LSTM** with dropout 0.2 — captures both short and medium-term temporal patterns
- **Gradient clipping** (max norm=1.0) — prevents exploding gradients common in LSTM training
- **Chronological train/test split** (80/20) — no data leakage; model trained only on earlier data

---

## Results

### Model Performance

| Stock | Final Loss | Anomalies | Clusters | Silhouette Score |
|---|---|---|---|---|
| RELIANCE.NS | 0.01192 | 60 | 2 | 0.5738 |
| TCS.NS | 0.01646 | 60 | 3 | 0.5772 |
| HDFCBANK.NS | 0.01252 | 60 | 2 | **0.7957** |
| INFY.NS | 0.01556 | 60 | 2 | **0.7831** |
| ICICIBANK.NS | 0.01024 | 60 | 3 | 0.5073 |
| HINDUNILVR.NS | 0.01160 | 60 | 3 | 0.5473 |
| NESTLEIND.NS | 0.01325 | 60 | 2 | **0.7106** |
| BRITANNIA.NS | 0.01537 | 60 | 2 | 0.5689 |
| BAJFINANCE.NS | 0.03156 | 60 | 1 | N/A |
| MARUTI.NS | 0.01112 | 60 | 2 | 0.4460 |
| TITAN.NS | 0.01284 | 60 | 3 | 0.4326 |
| SBIN.NS | 0.01354 | 60 | 3 | 0.6191 |
| **Average** | | **720 total** | | **0.5965** |

### Key Findings

**Total anomalies detected:** 720 windows across 12 stocks (5% of all windows per stock)

**Named market events flagged automatically (zero labels):**

| Event | Date | Stocks flagged | Reconstruction error spike |
|---|---|---|---|
| COVID-19 market crash | Mar 2020 | All 12 stocks | 2–4× above threshold |
| HDFC Bank merger volatility | Late 2023 | HDFCBANK | 1.1× above threshold |
| Rate hike cycle volatility | 2022 | Banking stocks | Moderate spike |

**Best performing stocks (silhouette > 0.70):**
- HDFCBANK: 0.7957 — cleanest two-cluster separation (COVID crash vs merger event)
- INFY: 0.7831 — IT sector anomalies well separated
- NESTLEIND: 0.7106 — FMCG defensive behaviour creates distinct anomaly clusters

### Visualisations

**RELIANCE.NS — Reconstruction Error:**
The model flags the COVID crash (March 2020) as a sharp spike in reconstruction error — exactly when Reliance price dropped from ₹700 to ₹400. No labels provided.

![RELIANCE Anomalies](outputs/anomalies_RELIANCE_NS.png)

**HDFCBANK.NS — Two distinct anomaly clusters:**
Cluster 0 = COVID crash (Mar 2020). Cluster 1 = HDFC merger volatility (Late 2023). Silhouette 0.7957 confirms clean separation.

![HDFCBANK Anomalies](outputs/anomalies_HDFCBANK_NS.png)

![HDFCBANK Price](outputs/price_anomalies_HDFCBANK_NS.png)

---

## How to Run

### Installation

```bash
pip install yfinance pandas numpy matplotlib scikit-learn torch ta
```

### Run the notebook

```bash
jupyter notebook notebooks/lstm_anomaly_detection.ipynb
```

Data downloads automatically from yfinance — no manual setup needed.

---

## Key Concepts for Interviews

**Q: Why use an autoencoder for anomaly detection instead of a supervised classifier?**
Anomalies in financial data have no reliable labels — we don't know in advance what the next crash will look like. An autoencoder learns normal patterns unsupervised; anything it fails to reconstruct is anomalous by definition. This is more robust and generalises to novel anomalies a supervised model has never seen.

**Q: What is reconstruction error and why is it the anomaly signal?**
The autoencoder is trained to compress then reconstruct normal 30-day windows. Reconstruction error (MSE between input and output) is low for patterns it has seen before. On anomalous windows — crashes, circuit breakers, unusual volume spikes — the learned compression fails and error spikes. The 95th percentile of training errors becomes the threshold above which we flag anomalies.

**Q: Why 8-dimensional latent space specifically?**
The input is 30 days × 5 features = 150 values compressed to 8. This compression ratio (~19×) forces the model to learn only the most essential temporal patterns, discarding noise. Too large a latent space memorises everything including noise; too small loses important structure. 8 was chosen empirically.

**Q: What does the silhouette score measure here?**
After flagging anomalous windows, DBSCAN groups them into clusters. Silhouette score measures how well-separated these clusters are — a score near 1.0 means anomalies of different types are clearly distinct. HDFCBANK's score of 0.7957 reflects clean separation between the COVID crash cluster and the 2023 merger volatility cluster.

**Q: How did you validate that the anomalies correspond to real events?**
We overlaid anomaly windows on the actual stock price chart. Flagged windows consistently aligned with known market events — COVID crash (March 2020), RBI rate actions, and the HDFC-HDFC Bank merger — without any labels or event data provided to the model.

**Q: Why LSTM over a standard dense autoencoder?**
Stock returns exhibit serial correlation — today's volatility predicts tomorrow's (GARCH effects). A dense autoencoder treats each day independently, losing temporal structure. LSTM's gating mechanism explicitly models how information flows across time steps, capturing patterns like momentum, mean-reversion, and volatility clustering that are invisible to a dense model.

---

## Tech Stack

![Python](https://img.shields.io/badge/Python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.13-red)
![yfinance](https://img.shields.io/badge/yfinance-1.6-green)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3-orange)

- **PyTorch** — LSTM Autoencoder architecture and training
- **yfinance** — NSE stock data download
- **ta (Technical Analysis)** — RSI computation
- **scikit-learn** — DBSCAN clustering, silhouette score, MinMaxScaler
- **pandas / numpy** — data manipulation
- **matplotlib** — all visualisations

---

## References

- Hochreiter, S. & Schmidhuber, J. (1997). Long Short-Term Memory. *Neural Computation*
- Ester, M. et al. (1996). A Density-Based Algorithm for Discovering Clusters. *KDD*
- yfinance documentation: `ranaroussi.github.io/yfinance`
- NSE India: `nseindia.com`

---

## Author

**Ranjeeta Mashal**
Dual Degree (B.Tech + M.Tech), Metallurgical & Materials Engineering
IIT Kharagpur | [GitHub](https://github.com/Ran0421) | ranjeetamashal0421@gmail.com
