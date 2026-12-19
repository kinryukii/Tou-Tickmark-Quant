"""Opt-in exact inference for the pinned scikit-learn T4 numeric tree models."""
from functools import wraps

import numpy as np


def install():
    """Use the pinned sklearn kernels with the original accumulation and dtypes."""
    import sklearn

    if sklearn.__version__ != "1.9.0":
        return False

    from sklearn._loss.link import IdentityLink
    from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
    from sklearn.ensemble._hist_gradient_boosting._predictor import _predict_from_raw_data
    from sklearn.utils._openmp_helpers import _openmp_effective_n_threads

    from tickmark.t4_research_models import _TreeHeads

    original = _TreeHeads.predict
    if getattr(original, "_t4_exact_tree_inference", False):
        return True

    @wraps(original)
    def predict(self, features):
        if (type(features) is not np.ndarray or features.dtype != np.float32
                or features.ndim != 2 or not len(features) or not np.isfinite(features).all()):
            return original(self, features)

        width = features.shape[1]
        numeric = np.ascontiguousarray(features)
        histogram_data = None

        def predict_member(model):
            nonlocal histogram_data
            if getattr(model, "n_features_in_", None) != width:
                return model.predict(features)
            if (type(model) is ExtraTreesRegressor and model.n_jobs == 1
                    and model.n_outputs_ == 1 and model.estimators_):
                result = np.zeros(len(numeric), dtype=np.float64)
                for tree in model.estimators_:
                    result += tree.tree_.predict(numeric)[:, 0]
                result /= len(model.estimators_)
                return result

            if (type(model) is HistGradientBoostingRegressor and not getattr(model, "_in_fit", False)
                    and model._preprocessor is None and model.is_categorical_ is None
                    and model.n_trees_per_iteration_ == 1 and isinstance(model._loss.link, IdentityLink)
                    and model._baseline_prediction.shape == (1, 1)
                    and model._baseline_prediction.dtype == np.float64):
                if histogram_data is None:
                    categories, columns = model._bin_mapper.make_known_categories_bitsets()
                    histogram_data = (numeric.astype(np.float64), categories, columns,
                                      np.empty(len(numeric), dtype=np.float64),
                                      _openmp_effective_n_threads())
                x, categories, columns, leaf, threads = histogram_data
                result = np.zeros(len(x), dtype=np.float64)
                result += model._baseline_prediction[0, 0]
                for (tree,) in model._predictors:
                    _predict_from_raw_data(tree.nodes, x, tree.raw_left_cat_bitsets, categories,
                                           columns, threads, leaf)
                    result += leaf
                return result

            return model.predict(features)

        return np.column_stack([
            sum(count * predict_member(model) for count, model in head) / sum(count for count, _ in head)
            for head in self.members
        ])

    predict._t4_exact_tree_inference = True
    _TreeHeads.predict = predict
    return True
