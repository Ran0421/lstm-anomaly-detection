import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import os

os.makedirs('outputs', exist_ok=True)

def plot_training_loss(losses, ticker, save=True):
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(losses, color='#534AB7', linewidth=2)
    ax.set_title(f'LSTM Autoencoder Training Loss — {ticker}', fontsize=13)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('MSE Loss')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save:
        plt.savefig(f'../outputs/training_loss_{ticker.replace(".", "_")}.png', dpi=150)
    plt.show()

def plot_reconstruction_errors(errors, anomaly_flags, threshold,
                                dates, ticker, save=True):
    fig, ax = plt.subplots(figsize=(14, 5))

    ax.plot(dates, errors, color='steelblue', linewidth=0.8,
            alpha=0.7, label='Reconstruction Error')
    ax.axhline(threshold, color='red', linestyle='--',
               linewidth=1.5, label=f'Threshold (p95): {threshold:.4f}')
    ax.scatter(dates[anomaly_flags], errors[anomaly_flags],
               color='red', s=20, zorder=5, label='Anomaly', alpha=0.8)

    ax.set_title(f'Reconstruction Error with Anomalies — {ticker}', fontsize=13)
    ax.set_xlabel('Date')
    ax.set_ylabel('MSE Reconstruction Error')
    ax.legend()
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save:
        plt.savefig(f'../outputs/anomalies_{ticker.replace(".", "_")}.png', dpi=150)
    plt.show()

def plot_dbscan_clusters(errors, anomaly_indices, labels, ticker, save=True):
    if labels is None:
        print("No clusters to plot")
        return

    fig, ax = plt.subplots(figsize=(10, 5))
    unique_labels = set(labels)
    colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))

    for label, color in zip(sorted(unique_labels), colors):
        mask = labels == label
        idx  = anomaly_indices[mask]
        name = f'Cluster {label}' if label != -1 else 'Noise (isolated)'
        ax.scatter(idx, errors[idx], c=[color], label=name, s=40, zorder=5)

    ax.plot(errors, color='steelblue', linewidth=0.5, alpha=0.4)
    ax.set_title(f'DBSCAN Anomaly Clusters — {ticker}', fontsize=13)
    ax.set_xlabel('Window Index')
    ax.set_ylabel('Reconstruction Error')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save:
        plt.savefig(f'../outputs/clusters_{ticker.replace(".", "_")}.png', dpi=150)
    plt.show()

def plot_stock_with_anomalies(df, anomaly_flags, window, ticker, save=True):
    """Overlay anomaly windows on actual stock price"""
    # Align dates with windows (window starts at index 'window')
    dates  = df.index[window:]
    prices = df['Close'].values[window:]
    flags  = anomaly_flags[:len(dates)]

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(dates, prices, color='steelblue', linewidth=1, label='Close Price')
    ax.scatter(dates[flags], prices[flags], color='red',
               s=15, zorder=5, label='Anomaly Window', alpha=0.8)

    ax.set_title(f'{ticker} — Stock Price with Anomaly Windows', fontsize=13)
    ax.set_xlabel('Date')
    ax.set_ylabel('Price (INR)')
    ax.legend()
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save:
        plt.savefig(f'../outputs/price_anomalies_{ticker.replace(".", "_")}.png',
                    dpi=150)
    plt.show()