"""Fit supervised models to individual stimulus-onset responses."""
import logging

import numpy as np
from sklearn.linear_model import Lasso, Ridge, RidgeClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from threadpoolctl import threadpool_limits

from web.analysis import axis_groups

MODELS = {
    'ridge': 'Ridge', 'rbf': 'RBF SVM', 'tree': 'Decision tree',
    'linear': 'Linear regression', 'lasso': 'Lasso',
}
REGRESSION_ONLY = ('linear', 'lasso')
LOG = logging.getLogger(__name__)


def split_rows(source_hashes, labels, train_fraction, require_all_classes):
    """Pick a reproducible hash-grouped holdout near the requested size and class mix."""
    group_count = len(set(source_hashes))
    if group_count < 2:
        raise ValueError('Training and testing require at least two distinct images.')
    totals = np.bincount(labels)
    best = None
    test_groups = min(group_count - 1, max(1, round(group_count * (1 - train_fraction))))
    splits = GroupShuffleSplit(n_splits=96, test_size=test_groups, random_state=0)
    for train, test in splits.split(labels, groups=source_hashes):
        # A model score needs enough observations for the held-out metrics.
        if min(len(train), len(test)) < 2:
            continue
        counts = np.bincount(labels[train], minlength=len(totals))
        if require_all_classes and np.any((counts == 0) | (counts == totals)):
            continue
        score = np.mean((counts / totals - train_fraction) ** 2)
        score += (len(train) / len(labels) - train_fraction) ** 2
        if best is None or score < best[0]:
            best = score, train, test
    if best is None:
        raise ValueError('This split cannot represent the target in both sets with duplicate images kept together. '
                         'Adjust the split or choose a label with more images in each class.')
    return best[1:]


def rbf_kernel(left, right, gamma):
    norms = np.einsum('ij,ij->i', left, left)
    result = left @ right.T
    result *= -2
    result += norms[:, None]
    result += np.einsum('ij,ij->i', right, right)
    np.maximum(result, 0, out=result)
    result *= -gamma
    return np.exp(result, out=result)


def cuda_backend(device):
    if device != 'cpu':
        try:
            from web import evaluation_cuda
            active = evaluation_cuda.training_device(device)
            if active is not None:
                return evaluation_cuda, active
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            LOG.info('CUDA training unavailable: %s', error)
    return None, None


def prediction_model(model, classification):
    if model == 'tree':
        factory = DecisionTreeClassifier if classification else DecisionTreeRegressor
        return factory(max_depth=6, random_state=0)
    if model == 'rbf':
        return SVC(kernel='precomputed', C=100) if classification else SVR(kernel='precomputed', C=100, epsilon=2)
    if model == 'lasso':
        return Lasso(alpha=0.2, max_iter=2000, tol=0.001)
    if classification:
        return RidgeClassifier(alpha=100, solver='lsqr')
    return Ridge(alpha=100 if model == 'ridge' else 0, solver='lsqr')


def fit_models(models, train, test, y_train, classification, threads, progress=None, *, device='auto'):
    predictions = {}
    scaler = None
    total = 2 * len(models) + 1
    # Fit the tree on raw values before standardizing the shared arrays in place.
    ordered = sorted(models, key=lambda model: model != 'tree')
    backend, active = cuda_backend(device) if len(train) >= 128 else (None, None)
    accelerator = None
    if backend is not None:
        try:
            accelerator = backend.CudaModels(train, test, y_train, classification, active)
        except RuntimeError as error:
            LOG.warning('Using CPU for model training: %s', error)
    try:
        with threadpool_limits(limits=threads, user_api='blas'):
            for i, model in enumerate(ordered):
                estimator = prediction_model(model, classification)
                if accelerator is not None:
                    if progress:
                        progress(f'Training {MODELS[model]} with CUDA…', 2 * i, total)
                    try:
                        result = accelerator.fit(model, estimator)
                        if not np.isfinite(result).all():
                            raise ArithmeticError('Non-finite CUDA model result')
                        predictions[model] = result
                    except (RuntimeError, ArithmeticError) as error:
                        LOG.warning('Retrying %s on CPU: %s', MODELS[model], error)
                    else:
                        if progress:
                            progress(f'Testing {MODELS[model]}…', 2 * i + 1, total)
                        continue
                if progress:
                    progress(f'Training {MODELS[model]} on CPU…', 2 * i, total)
                if model != 'tree' and scaler is None:
                    scaler = StandardScaler(copy=False)
                    train = scaler.fit_transform(train)
                    test = scaler.transform(test)
                if model == 'rbf':
                    gamma = 1 / max(1, np.count_nonzero(scaler.var_))
                    estimator.fit(rbf_kernel(train, train, gamma), y_train)
                else:
                    estimator.fit(train, y_train)
                if progress:
                    progress(f'Testing {MODELS[model]}…', 2 * i + 1, total)
                predictions[model] = estimator.predict(rbf_kernel(test, train, gamma) if model == 'rbf' else test)
    finally:
        if backend is not None:
            del accelerator
            backend.release_cache()
    return predictions


def classification_metrics(actual, predicted):
    return [
        float(accuracy_score(actual, predicted)),
        float(f1_score(actual, predicted, average='macro', zero_division=0)),
    ]


def regression_errors(actual, predicted):
    residual = actual - predicted
    return [float(np.abs(residual).mean()), float(np.sqrt(np.square(residual).mean()))]


def regression_metrics(actual, predicted):
    return [*regression_errors(actual, predicted),
            float(r2_score(actual, predicted)) if np.ptp(actual) else None]


def group_metrics(actual, predicted, group_masks, classification):
    if classification:
        precision, recall, f1, _ = precision_recall_fscore_support(
            actual, predicted, labels=np.arange(len(group_masks)), zero_division=0)
        return np.column_stack((precision, recall, f1)).tolist()
    return [regression_errors(actual[mask], predicted[mask]) if mask.any() else [None, None]
            for mask in group_masks]


def target_groups(rows, definition, selected):
    groups = [group for group in axis_groups(rows, definition) if group['indices']]
    if definition['kind'] != 'membership':
        return groups
    group = next((group for group in groups if group['value'] == selected), None)
    if group is None:
        raise ValueError('Select an uploaded group to predict its membership.')
    included = set(group['indices'])
    return [dict(group, label=f'In “{group["label"]}”'),
            dict(value=None, label=f'Outside “{group["label"]}”',
                 indices=[row['index'] for row in rows if row['index'] not in included])]


def evaluate(metadata, maps, *, target, mode, models, train_percent, selected_group=None,
             threads=2, progress=None, device='auto'):
    definitions = {definition['key']: definition for definition in metadata['attributes']}
    if not isinstance(target, str) or target not in definitions or target == 'stimulus':
        raise ValueError('Choose a grouping label as a prediction target.')
    if mode not in ('classification', 'regression'):
        raise ValueError('Unknown prediction mode.')
    classification = mode == 'classification'
    definition = definitions[target]
    if not classification and definition['kind'] not in ('tertile', 'range'):
        raise ValueError('Choose a numeric label to run regression.')
    if (not isinstance(models, list) or not 1 <= len(models) <= len(MODELS)
            or any(not isinstance(model, str) or model not in MODELS
                   or (classification and model in REGRESSION_ONLY) for model in models)
            or len(set(models)) != len(models)):
        raise ValueError('Choose one or more distinct models that support the prediction mode.')
    if type(train_percent) is not int or not 1 <= train_percent <= 99:
        raise ValueError('Training percentage must be a whole number from 1 to 99.')

    rows = metadata['rows']
    groups = target_groups(rows, definition, selected_group)
    if classification and (len(groups) < 2 or any(not group['indices'] for group in groups)):
        raise ValueError('Classification requires at least two classes with images.')
    classes = {index: i for i, group in enumerate(groups) for index in group['indices']}
    strata = np.asarray([classes[row['index']] for row in rows])
    hashes = [metadata['source_hashes'][row['index']] for row in rows]
    if progress:
        progress('Preparing split…')
    train, test = split_rows(hashes, strata, train_percent / 100, classification)
    numeric_field = definition.get('numeric_field')
    y = strata if classification else np.asarray([
        row[numeric_field] if numeric_field else row['attributes'][target] for row in rows], dtype=float)
    actual = y[test]
    predictions = fit_models(models, maps[train], maps[test], y[train], classification, threads, progress,
                             device=device)
    if progress:
        progress('Scoring results…', 2 * len(models), 2 * len(models) + 1)
    group_masks = [strata[test] == i for i in range(len(groups))]
    if classification:
        metric_names = ['Accuracy', 'Macro F1']
        group_metric_names = ['Precision', 'Recall', 'F1']
        baseline_value = np.bincount(y[train]).argmax()
        baseline = dict(label='Baseline (most common class)', value=groups[baseline_value]['label'])
        score = classification_metrics
    else:
        metric_names = ['MAE', 'RMSE', 'R²']
        group_metric_names = ['MAE', 'RMSE']
        baseline_value = float(y[train].mean())
        baseline = dict(label='Baseline (training mean)', value=baseline_value)
        score = regression_metrics
    baseline['scores'] = score(actual, np.full_like(actual, baseline_value))

    results = []
    for model in models:
        predicted = predictions[model]
        if not np.isfinite(predicted).all():
            raise ValueError(f'{MODELS[model]} returned non-finite predictions.')
        results.append(dict(label=MODELS[model], scores=score(actual, predicted),
                            group_scores=group_metrics(actual, predicted, group_masks, classification)))

    return dict(dataset=metadata['title'], target=definition['label'], mode=mode,
                train_count=len(train), test_count=len(test), models=results, baseline=baseline,
                metrics=metric_names, group_metrics=group_metric_names, groups=[
                    dict(value=group['value'], label=group['label'], test_count=int(mask.sum()))
                    for group, mask in zip(groups, group_masks)])
