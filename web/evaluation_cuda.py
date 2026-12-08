"""CUDA operations for the lab's supervised models. PyTorch is optional."""
from functools import cache

import numpy as np
from scipy.sparse.linalg import LinearOperator, lsqr
import torch


@cache
def training_device(requested):
    if not torch.cuda.is_available():
        return None
    device = torch.device('cuda' if requested == 'auto' else requested)
    # A CUDA-enabled build can still lack kernels for the installed card.
    torch.zeros(1, device=device).add_(1).item()
    return device


def release_cache():
    try:
        torch.cuda.empty_cache()
    except RuntimeError:
        pass


def tree_predictions(train, test, target, classes, max_depth, free_bytes):
    """Grow a CART with exact split candidates and bounded CUDA scratch space."""
    train = train.T.contiguous()
    predictions = torch.empty(len(test), dtype=target.dtype, device=train.device)

    def best_split(rows, labels, counts, leaf):
        size = len(rows)
        left = torch.arange(1, size, dtype=train.dtype, device=train.device)
        weight = left.reciprocal() + (size - left).reciprocal()
        chunk_size = max(1, free_bytes // (128 * size))
        best = (-float('inf'), 0, 0.0)
        for start in range(0, len(train), chunk_size):
            chunk = train[start:start + chunk_size].index_select(1, rows)
            values, order = chunk.sort(dim=1)
            sorted_labels = labels[order]
            if classes:
                score = torch.zeros_like(values[:, :-1])
                for label in range(classes):
                    cumulative = (sorted_labels == label).cumsum(1, dtype=train.dtype)[:, :-1]
                    cumulative -= left * (counts[label] / size)
                    score.addcmul_(cumulative, cumulative)
            else:
                score = (sorted_labels - leaf).cumsum(1)[:, :-1].square_()
            score.mul_(weight)
            score.masked_fill_(values[:, 1:] <= values[:, :-1] + 1e-7, -torch.inf)
            index = score.argmax()
            gain = score.flatten()[index].item()
            if gain > best[0]:
                feature, split = divmod(index.item(), size - 1)
                low, high = values[feature, split:split + 2].tolist()
                best = (gain, start + feature, (low + high) / 2)
        return best

    def grow(rows, test_rows, depth):
        if not len(test_rows):
            return
        labels = target[rows]
        counts = torch.bincount(labels, minlength=classes) if classes else None
        leaf = counts.argmax() if classes else labels.mean()
        if depth == max_depth or len(rows) < 2 or labels.max() == labels.min():
            predictions[test_rows] = leaf
            return

        gain, feature, threshold = best_split(rows, labels, counts, leaf)
        if gain == -float('inf'):
            predictions[test_rows] = leaf
            return
        # A midpoint between adjacent float32 values can round up to the right value.
        # Compare in double precision to keep the split on the scored boundary.
        go_left = train[feature, rows].double() <= threshold
        test_left = test[test_rows, feature].double() <= threshold
        grow(rows[go_left], test_rows[test_left], depth + 1)
        grow(rows[~go_left], test_rows[~test_left], depth + 1)

    grow(torch.arange(train.shape[1], device=train.device), torch.arange(len(test), device=train.device), 0)
    return predictions.cpu().numpy()


class CudaModels:
    def __init__(self, train, test, y, classification, device):
        self.device = device
        self.train = torch.as_tensor(train, device=device)
        self.test = torch.as_tensor(test, device=device)
        self.classes, labels = np.unique(y, return_inverse=True) if classification else (None, y)
        self.target = torch.as_tensor(labels, device=device, dtype=torch.long if classification else self.train.dtype)
        self.standardized = False

    def standardize(self):
        if not self.standardized:
            variance, mean = torch.var_mean(self.train, dim=0, correction=0)
            scale = torch.where(variance > 0, variance.sqrt(), 1)
            self.train.sub_(mean).div_(scale)
            self.test.sub_(mean).div_(scale)
            self.gamma = 1 / max(1, variance.count_nonzero().item())
            self.standardized = True

    def fit(self, model, estimator):
        if model == 'tree':
            free, _ = torch.cuda.mem_get_info(self.device)
            result = tree_predictions(self.train, self.test, self.target,
                                      0 if self.classes is None else len(self.classes), estimator.max_depth, free // 2)
            return result if self.classes is None else self.classes[result]
        self.standardize()
        if model == 'rbf':
            return self.svm(estimator)
        if model == 'lasso':
            return self.lasso(estimator)
        if model == 'linear':
            return self.linear(estimator.tol)
        return self.ridge(estimator.alpha)

    def ridge(self, alpha):
        y = self.target[:, None] if self.classes is None else (
            2 * (self.target[:, None] == torch.arange(len(self.classes), device=self.device)).to(self.train.dtype) - 1)
        mean = y.mean(dim=0)
        gram = self.train @ self.train.T
        gram.diagonal().add_(alpha)
        dual = torch.cholesky_solve(y - mean, torch.linalg.cholesky(gram))
        prediction = self.test @ (self.train.T @ dual) + mean
        if self.classes is None:
            return prediction[:, 0].cpu().numpy()
        return self.classes[prediction.argmax(dim=1).cpu().numpy()]

    def linear(self, tol):
        # LSQR handles rank-deficient responses without squaring the condition number.
        def multiply(matrix, vector):
            v = torch.as_tensor(np.asarray(vector), device=self.device, dtype=self.train.dtype)
            return (matrix @ v).cpu().numpy()

        operator = LinearOperator(self.train.shape, matvec=lambda v: multiply(self.train, v),
                                  rmatvec=lambda v: multiply(self.train.T, v), dtype=np.float32)
        mean = self.target.mean()
        coef = lsqr(operator, (self.target - mean).cpu().numpy(), atol=tol, btol=tol)[0]
        weights = torch.as_tensor(coef, device=self.device, dtype=self.train.dtype)
        return (self.test @ weights + mean).cpu().numpy()

    def svm(self, estimator):
        # libsvm solves the same model on the CPU. The dense RBF kernels stay on CUDA until ready.
        train_norms = self.train.square().sum(dim=1)

        def kernel(values, norms):
            result = values @ self.train.T
            result.mul_(-2).add_(norms[:, None]).add_(train_norms)
            return result.clamp_min_(0).mul_(-self.gamma).exp_().double().cpu().numpy()

        estimator.fit(kernel(self.train, train_norms), self.target.cpu().numpy())
        result = estimator.predict(kernel(self.test, self.test.square().sum(dim=1)))
        return result if self.classes is None else self.classes[result]

    def lasso(self, estimator):
        # Fit a small working set and check the omitted vertices against the full L1 objective.
        mean = self.target.mean()
        centered = self.target - mean
        y = centered.cpu().numpy()
        active = torch.zeros(self.train.shape[1], dtype=torch.bool, device=self.device)
        residual = centered
        while True:
            gradient = (self.train.T @ residual).abs_().div_(len(y)).masked_fill_(active, 0)
            violating = (gradient > estimator.alpha + 1e-6).count_nonzero().item()
            if not violating:
                if not active.any():
                    return np.full(len(self.test), mean.item())
                return (self.test[:, columns] @ weights + mean + offset).cpu().numpy()
            active[gradient.topk(min(64, violating)).indices] = True
            columns = active.nonzero().flatten()
            subset = self.train[:, columns]
            estimator.fit(subset.T.contiguous().cpu().numpy().T, y)
            weights = torch.as_tensor(estimator.coef_, device=self.device, dtype=self.train.dtype)
            offset = estimator.intercept_
            residual = centered - subset @ weights - offset
