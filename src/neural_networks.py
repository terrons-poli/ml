"""Feed-forward PyTorch networks with a scikit-learn interface."""

import copy

import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import train_test_split
from sklearn.utils.validation import check_is_fitted
from torch import nn

ACTIVATIONS = {"tanh": nn.Tanh, "relu": nn.ReLU}


class FeedForwardNetwork(nn.Module):
    """Linear layers with an activation after each hidden layer.

    The output layer has no activation. `CrossEntropyLoss` already applies the
    softmax, and an autoencoder needs outputs on the whole real line.
    """

    def __init__(self, sizes, activation="tanh"):
        super().__init__()
        layers = []
        for size_in, size_out in zip(sizes[:-2], sizes[1:-1]):
            layers += [nn.Linear(size_in, size_out), ACTIVATIONS[activation]()]
        layers.append(nn.Linear(sizes[-2], sizes[-1]))
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


def to_tensor(X):
    return torch.tensor(np.asarray(X), dtype=torch.float32)


class _NetworkEstimator(BaseEstimator):
    """Training loop shared by the classifier and the autoencoder.

    Each epoch shuffles the rows and updates the weights batch by batch with
    Adam. Training stops when the loss on rows held out from the training set
    has not improved for `patience` epochs, and the best weights are restored.
    """

    def _train(self, sizes, loss_function, inputs, targets, stratify=None):
        # One thread per model, so parallel cross-validation does not overload the CPU.
        torch.set_num_threads(1)
        torch.manual_seed(self.random_state)
        fit_rows, held_out_rows = train_test_split(
            np.arange(len(inputs)),
            test_size=self.validation_fraction,
            random_state=self.random_state,
            stratify=stratify,
        )
        fit_inputs, fit_targets = inputs[fit_rows], targets[fit_rows]
        held_out_inputs, held_out_targets = (
            inputs[held_out_rows],
            targets[held_out_rows],
        )

        self.network_ = FeedForwardNetwork(sizes, self.activation)
        optimizer = torch.optim.Adam(self.network_.parameters(), lr=self.learning_rate)
        self.train_losses_, self.validation_losses_ = [], []
        best_loss, best_state, self.best_epoch_ = np.inf, None, 0

        for epoch in range(self.max_epochs):
            self.network_.train()
            order = torch.randperm(len(fit_inputs))
            total = 0.0
            for batch in order.split(self.batch_size):
                loss = loss_function(
                    self.network_(fit_inputs[batch]), fit_targets[batch]
                )
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total += loss.item() * len(batch)
            self.train_losses_.append(total / len(fit_inputs))

            self.network_.eval()
            with torch.no_grad():
                held_out = loss_function(
                    self.network_(held_out_inputs), held_out_targets
                )
            self.validation_losses_.append(held_out.item())

            if self.validation_losses_[-1] < best_loss:
                best_loss, self.best_epoch_ = self.validation_losses_[-1], epoch
                # Without a deep copy the saved weights would keep changing.
                best_state = copy.deepcopy(self.network_.state_dict())
            elif epoch - self.best_epoch_ >= self.patience:
                break

        self.network_.load_state_dict(best_state)
        self.network_.eval()
        return self

    def _output(self, X):
        check_is_fitted(self, "network_")
        with torch.no_grad():
            return self.network_(to_tensor(X))


class NeuralNetworkClassifier(ClassifierMixin, _NetworkEstimator):
    """Multi-class network trained with cross-entropy.

    `hidden=None` uses two hidden layers with as many neurons as the features.
    """

    def __init__(
        self,
        hidden=None,
        activation="tanh",
        learning_rate=1e-3,
        batch_size=64,
        max_epochs=500,
        patience=5,
        validation_fraction=0.1,
        random_state=0,
    ):
        self.hidden = hidden
        self.activation = activation
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.validation_fraction = validation_fraction
        self.random_state = random_state

    def fit(self, X, y):
        self.classes_, codes = np.unique(y, return_inverse=True)
        inputs, targets = to_tensor(X), torch.tensor(codes, dtype=torch.long)
        hidden = self.hidden or (inputs.shape[1], inputs.shape[1])
        sizes = (inputs.shape[1], *hidden, len(self.classes_))
        return self._train(sizes, nn.CrossEntropyLoss(), inputs, targets, codes)

    def predict_proba(self, X):
        return torch.softmax(self._output(X), dim=1).numpy()

    def predict(self, X):
        return self.classes_[self._output(X).argmax(dim=1).numpy()]


class Autoencoder(_NetworkEstimator):
    """Network that rebuilds its input through a narrow layer.

    `hidden=(32, 8)` means 32 neurons, 8 in the narrow layer, then 32 again.
    """

    def __init__(
        self,
        hidden=(32, 8),
        activation="tanh",
        learning_rate=1e-3,
        batch_size=64,
        max_epochs=1000,
        patience=20,
        validation_fraction=0.1,
        random_state=0,
    ):
        self.hidden = hidden
        self.activation = activation
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.validation_fraction = validation_fraction
        self.random_state = random_state

    def fit(self, X, y=None):
        inputs = to_tensor(X)
        sizes = (inputs.shape[1], *self.hidden, *self.hidden[-2::-1], inputs.shape[1])
        return self._train(sizes, nn.MSELoss(), inputs, inputs)

    def reconstruction_error(self, X):
        """Mean squared error between each row and its reconstruction."""
        return ((self._output(X) - to_tensor(X)) ** 2).mean(dim=1).numpy()
