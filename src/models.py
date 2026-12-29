import torch
from torch import nn

class FraudAutoencoder(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 32), nn.ReLU(),
            nn.Linear(32, 12), nn.ReLU(),
            nn.Linear(12, 6)
        )
        self.decoder = nn.Sequential(
            nn.Linear(6, 12), nn.ReLU(),
            nn.Linear(12, 32), nn.ReLU(),
            nn.Linear(32, input_dim)
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))

def train_autoencoder(X_legit, epochs=20, batch_size=512, learning_rate=1e-3):
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FraudAutoencoder(X_legit.shape[1]).to(device)
    tensor = torch.tensor(X_legit, dtype=torch.float32)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(tensor),
        batch_size=batch_size, shuffle=True
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = nn.MSELoss()
    model.train()
    for epoch in range(epochs):
        total = 0.0
        for (batch,) in loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            reconstructed = model(batch)
            loss = loss_fn(reconstructed, batch)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
        print(f"Autoencoder epoch {epoch + 1}/{epochs} - loss: {total / len(tensor):.6f}")
    model.cpu().eval()
    return model

def reconstruction_errors(model, X):
    with torch.no_grad():
        tensor = torch.tensor(X, dtype=torch.float32)
        reconstructed = model(tensor)
        return torch.mean((tensor - reconstructed) ** 2, dim=1).numpy()
