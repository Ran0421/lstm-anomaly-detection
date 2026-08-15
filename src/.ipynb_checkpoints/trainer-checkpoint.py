import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

EPOCHS     = 50
BATCH_SIZE = 32
LR         = 1e-3
DEVICE     = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def train_model(model, sequences: np.ndarray, epochs: int = EPOCHS):
    """Train LSTM Autoencoder on normal (non-anomalous) sequences"""
    model = model.to(DEVICE)

    # Use first 80% of data for training (chronological split)
    n_train = int(len(sequences) * 0.8)
    train_seqs = sequences[:n_train]

    X = torch.FloatTensor(train_seqs).to(DEVICE)
    dataset = TensorDataset(X, X)   # input = target (autoencoder)
    loader  = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)

    print(f"Training on {DEVICE} | {n_train} sequences | {epochs} epochs")
    losses = []

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            output = model(batch_x)
            loss   = criterion(output, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(loader)
        losses.append(avg_loss)
        scheduler.step()

        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch+1}/{epochs} — Loss: {avg_loss:.6f}")

    print(f"Training complete. Final loss: {losses[-1]:.6f}")
    return model, losses

def compute_reconstruction_errors(model, sequences: np.ndarray) -> np.ndarray:
    """Compute per-window reconstruction error (MSE)"""
    model.eval()
    errors = []

    with torch.no_grad():
        X = torch.FloatTensor(sequences).to(DEVICE)
        # Process in batches to avoid memory issues
        for i in range(0, len(X), BATCH_SIZE):
            batch = X[i:i + BATCH_SIZE]
            recon = model(batch)
            mse   = ((batch - recon) ** 2).mean(dim=(1, 2))
            errors.extend(mse.cpu().numpy())

    return np.array(errors)