"""Exercise CUDA prediction and per-model CPU fallback."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from web.evaluation import cuda_backend, fit_models


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.train = rng.normal(size=(192, 16)).astype(np.float32)
        self.test = rng.normal(size=(50, 16)).astype(np.float32)
        # The OLS comparison exercises a rank-deficient design.
        self.train[:, -1] = self.train[:, 0]
        self.test[:, -1] = self.test[:, 0]

    def fit(self, models, targets, *, classification=False, device='auto', progress=None):
        return fit_models(models, self.train.copy(), self.test.copy(), targets,
                          classification, 2, progress, device=device)

    def test_cuda_error_retries_only_the_failed_model(self):
        y = self.train[:, 0].astype(float)
        expected = self.fit(['ridge'], y, device='cpu')['ridge']
        simulated_result = np.zeros(len(self.test))
        fitter = Mock()
        fitter.fit.side_effect = [RuntimeError('CUDA out of memory'), simulated_result]
        backend = SimpleNamespace(CudaModels=Mock(return_value=fitter), release_cache=Mock())
        with patch('web.evaluation.cuda_backend', return_value=(backend, 'cuda')), self.assertLogs('web.evaluation'):
            result = self.fit(['ridge', 'linear'], y)
        np.testing.assert_array_equal(result['ridge'], expected)
        np.testing.assert_array_equal(result['linear'], simulated_result)
        backend.release_cache.assert_called_once()

    def test_cuda_predictions_match_cpu(self):
        if cuda_backend('auto')[1] is None:
            self.skipTest('CUDA PyTorch is unavailable')
        y = (2 * self.train[:, 0] - self.train[:, 1]).astype(float)
        models = ['ridge', 'linear', 'lasso', 'rbf']
        progress = Mock()
        cpu = self.fit(models, y, device='cpu')
        gpu = self.fit(models, y, progress=progress)
        for model in models:
            with self.subTest(model=model):
                np.testing.assert_allclose(gpu[model], cpu[model], atol=0.01)
        labels = (self.train[:, 2] > 0).astype(int)
        cpu = self.fit(['tree'], labels, classification=True, device='cpu')
        gpu = self.fit(['tree'], labels, classification=True, progress=progress)
        np.testing.assert_array_equal(gpu['tree'], cpu['tree'])
        self.assertEqual(sum('with CUDA' in call.args[0] for call in progress.call_args_list), 5)
        self.assertFalse(any('on CPU' in call.args[0] for call in progress.call_args_list))
