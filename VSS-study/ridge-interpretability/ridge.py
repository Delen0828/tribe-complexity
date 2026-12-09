"""Fold-local standardization and exact linear Ridge paths in float64."""
from dataclasses import dataclass

import numpy as np
import torch

from inputs import splits

# Alpha is expressed per variance-normalized representation block.
ALPHAS = np.logspace(-4, 3, 8)


@dataclass
class StandardizedSplit:
    train: torch.Tensor
    test: torch.Tensor
    mean: torch.Tensor
    scale: torch.Tensor

    @classmethod
    def from_matrix(cls, matrix, train, test, block_widths):
        training = matrix[train]
        variance, mean = torch.var_mean(training, dim=0, correction=0)
        scale = torch.where(variance > 0, variance.sqrt(), 1.0)
        widths = torch.as_tensor(block_widths, device=matrix.device)
        scale = scale * torch.repeat_interleave(widths.sqrt(), widths, output_size=matrix.shape[1])
        return cls((training - mean) / scale, (matrix[test] - mean) / scale, mean, scale)


class RidgePath:
    def __init__(self, features, train_target):
        x = features.train
        self.dual = x.shape[1] > len(x)
        gram = x @ x.T if self.dual else x.T @ x
        self.eigenvalues, self.basis = torch.linalg.eigh(gram)
        self.center = train_target.mean(dim=0)
        centered = train_target - self.center
        self.projected = self.basis.T @ (centered if self.dual else x.T @ centered)
        self.features = features
        if self.dual:
            self.evaluation = (features.test @ x.T) @ self.basis
        else:
            self.evaluation = features.test @ self.basis

    def predict(self):
        alpha = torch.as_tensor(ALPHAS, device=self.evaluation.device)
        coefficients = self.projected[..., None] / (self.eigenvalues[:, None, None] + alpha)
        values = self.evaluation @ coefficients.flatten(1)
        return values.reshape(len(values), *coefficients.shape[1:]) + self.center[None, :, None]

    def decoder(self, alpha):
        weights = self.basis @ (self.projected[:, 0] / (self.eigenvalues + alpha))
        return self.features.train.T @ weights if self.dual else weights


def decode(matrix, targets, train, test, groups, block_widths):
    """Tune each target separately in the same inner folds, then refit once."""
    device = matrix.device
    loss = torch.zeros((targets.shape[1], len(ALPHAS)), dtype=torch.float64, device=device)
    for fit, validation in splits(train, groups, 4):
        feats = StandardizedSplit.from_matrix(matrix, fit, validation, block_widths)
        predictions = RidgePath(feats, targets[fit]).predict()
        loss += (predictions - targets[validation, :, None]).abs().sum(0)
    best = loss.argmin(dim=1)
    feats = StandardizedSplit.from_matrix(matrix, train, test, block_widths)
    ridge = RidgePath(feats, targets[train])
    prediction = ridge.predict()[:, torch.arange(len(best), device=device), best]
    alpha = ALPHAS[best.cpu().numpy()]
    w = ridge.decoder(alpha[0])
    np.testing.assert_allclose((feats.test @ w + ridge.center[0]).cpu().numpy(),
                               prediction[:, 0].cpu().numpy(), atol=1e-7, rtol=0)
    return prediction.cpu().numpy(), alpha, w, ridge.center[0], feats


def apply_decoder(matrix, w, center, feats):
    return ((matrix - feats.mean) / feats.scale @ w + center).cpu().numpy()
