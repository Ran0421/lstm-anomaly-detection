import torch
import torch.nn as nn

class LSTMAutoencoder(nn.Module):
    def __init__(self, n_features: int = 5, hidden_dim: int = 64, latent_dim: int = 8):
        super(LSTMAutoencoder, self).__init__()

        self.n_features = n_features
        self.hidden_dim  = hidden_dim
        self.latent_dim  = latent_dim

        # Encoder — compress sequence into latent representation
        self.encoder_lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=0.2
        )
        self.encoder_fc = nn.Linear(hidden_dim, latent_dim)

        # Decoder — reconstruct sequence from latent representation
        self.decoder_fc   = nn.Linear(latent_dim, hidden_dim)
        self.decoder_lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=0.2
        )
        self.output_layer = nn.Linear(hidden_dim, n_features)

    def forward(self, x):
        # x shape: (batch, window, n_features)
        batch_size, window_size, _ = x.size()

        # Encode
        enc_out, (h_n, _) = self.encoder_lstm(x)
        latent = self.encoder_fc(h_n[-1])          # (batch, latent_dim)

        # Decode — repeat latent across time steps
        dec_input = self.decoder_fc(latent)         # (batch, hidden_dim)
        dec_input = dec_input.unsqueeze(1).repeat(1, window_size, 1)
        dec_out, _ = self.decoder_lstm(dec_input)
        reconstruction = self.output_layer(dec_out) # (batch, window, n_features)

        return reconstruction

def build_model(n_features: int = 5) -> LSTMAutoencoder:
    model = LSTMAutoencoder(
        n_features=n_features,
        hidden_dim=64,
        latent_dim=8
    )
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    return model