"""CPU autoencoder with deterministic training and batched reconstruction scores."""

from copy import deepcopy
import random

import numpy as np
import torch
from torch import nn

SEED = 42
HIDDEN_WIDTHS = (24, 12)
BOTTLENECK_WIDTH = 4
BATCH_SIZE = 2048
LEARNING_RATE = 0.001
MAX_EPOCHS = 35
PATIENCE = 5
MIN_DELTA = 1e-5
CPU_THREADS = 2


class Autoencoder(nn.Module):
    def __init__(self, input_width: int):
        super().__init__()
        outer, inner = HIDDEN_WIDTHS
        self.network = nn.Sequential(
            nn.Linear(input_width, outer), nn.ReLU(),
            nn.Linear(outer, inner), nn.ReLU(),
            nn.Linear(inner, BOTTLENECK_WIDTH),
            nn.Linear(BOTTLENECK_WIDTH, inner), nn.ReLU(),
            nn.Linear(inner, outer), nn.ReLU(),
            nn.Linear(outer, input_width),
        )

    def forward(self, inputs):
        return self.network(inputs)


@torch.inference_mode()
def reconstruction_scores(model: Autoencoder, inputs: np.ndarray) -> np.ndarray:
    model.eval()
    batches = torch.from_numpy(inputs).split(BATCH_SIZE)
    errors = [(model(batch) - batch).square().mean(dim=1) for batch in batches]
    return torch.cat(errors).numpy()


def train_autoencoder(
    normal_train: np.ndarray, normal_validation: np.ndarray
) -> tuple[Autoencoder, dict]:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(CPU_THREADS)
    torch.use_deterministic_algorithms(True)

    model = Autoencoder(normal_train.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.MSELoss()
    data = torch.from_numpy(normal_train)
    shuffle_generator = torch.Generator().manual_seed(SEED)
    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    patience_anchor = float("inf")
    stale_epochs = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        order = torch.randperm(len(data), generator=shuffle_generator)
        for indices in order.split(BATCH_SIZE):
            batch = data[indices]
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(batch), batch)
            loss.backward()
            optimizer.step()

        validation_loss = float(reconstruction_scores(model, normal_validation).mean(dtype=np.float64))
        if not np.isfinite(validation_loss):
            raise ValueError("Autoencoder validation reconstruction error is non-finite")
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())

        if validation_loss < patience_anchor - MIN_DELTA:
            patience_anchor = validation_loss
            stale_epochs = 0
        else:
            stale_epochs += 1
        print(f"Autoencoder epoch {epoch:02d} | normal validation MSE={validation_loss:.8f}", flush=True)
        if stale_epochs >= PATIENCE:
            break

    model.load_state_dict(best_state)
    return model, {
        "input_width": normal_train.shape[1],
        "hidden_widths": HIDDEN_WIDTHS,
        "bottleneck_width": BOTTLENECK_WIDTH,
        "batch_size": BATCH_SIZE,
        "optimizer": "Adam",
        "learning_rate": LEARNING_RATE,
        "loss": "mean squared reconstruction error",
        "max_epochs": MAX_EPOCHS,
        "patience": PATIENCE,
        "min_delta": MIN_DELTA,
        "cpu_threads": CPU_THREADS,
        "epochs_run": epoch,
        "best_epoch": best_epoch,
        "best_validation_mse": best_loss,
    }
