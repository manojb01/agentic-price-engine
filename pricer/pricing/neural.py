"""Residual deep neural network price estimator.

The network architecture mirrors the one used during training
(:mod:`pricer.pricing.train_neural`): a hashed bag-of-words input, an input
projection, a stack of residual blocks, and a single regression output on a
log-normalized price scale.
"""

import numpy as np
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import HashingVectorizer

from pricer.config import (
    NEURAL_NETWORK_INPUT_SIZE,
    NEURAL_NETWORK_WEIGHTS_PATH,
    NEURAL_NETWORK_Y_MEAN,
    NEURAL_NETWORK_Y_STD,
)
from pricer.logging_setup import Component, MAGENTA


class ResidualBlock(nn.Module):
    def __init__(self, hidden_size, dropout_prob):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout_prob),
            nn.Linear(hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),
        )
        self.relu = nn.ReLU()

    def forward(self, x):
        residual = x
        out = self.block(x)
        out += residual  # Skip connection
        return self.relu(out)


class DeepNeuralNetwork(nn.Module):
    def __init__(self, input_size, num_layers=10, hidden_size=4096, dropout_prob=0.2):
        super().__init__()

        # First layer
        self.input_layer = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout_prob),
        )

        # Residual blocks
        self.residual_blocks = nn.ModuleList()
        for _ in range(num_layers - 2):
            self.residual_blocks.append(ResidualBlock(hidden_size, dropout_prob))

        # Output layer
        self.output_layer = nn.Linear(hidden_size, 1)

    def forward(self, x):
        x = self.input_layer(x)
        for block in self.residual_blocks:
            x = block(x)
        return self.output_layer(x)


def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class NeuralNetworkEstimator(Component):
    """Loads the trained residual network and prices a product description."""

    name = "Neural Network Estimator"
    color = MAGENTA

    def __init__(self, weights_path: str = NEURAL_NETWORK_WEIGHTS_PATH):
        self.log("Neural Network Estimator is initializing")
        np.random.seed(42)
        torch.manual_seed(42)

        self.vectorizer = HashingVectorizer(
            n_features=NEURAL_NETWORK_INPUT_SIZE, stop_words="english", binary=True
        )
        self.device = select_device()

        self.model = DeepNeuralNetwork(NEURAL_NETWORK_INPUT_SIZE)
        self.model.load_state_dict(torch.load(weights_path, map_location=self.device))
        self.model.to(self.device)
        self.model.eval()
        self.log("Neural Network Estimator is ready")

    def price(self, description: str) -> float:
        self.log("Neural Network Estimator is starting a prediction")
        with torch.no_grad():
            vector = self.vectorizer.transform([description])
            vector = torch.FloatTensor(vector.toarray()).to(self.device)
            pred = self.model(vector)[0]
            result = torch.exp(pred * NEURAL_NETWORK_Y_STD + NEURAL_NETWORK_Y_MEAN) - 1
            result = max(0, result.item())
        self.log(f"Neural Network Estimator completed - predicting ${result:.2f}")
        return result
