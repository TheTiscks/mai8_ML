import numbers
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted


def find_best_split(feature_vector, target_vector):
    x = np.asarray(feature_vector, dtype=float)
    y = np.asarray(target_vector)
    if x.ndim != 1 or y.ndim != 1 or len(x) != len(y):
        raise ValueError("Ожидаются два одномерных вектора одинаковой длины")
    if not np.all(np.isfinite(x)):
        raise ValueError("Числовой признак должен содержать конечные значения")
    classes, y = np.unique(y, return_inverse=True)
    if len(classes) > 2:
        raise ValueError("Поддерживается только бинарная классификация")
    order = np.argsort(x, kind="stable")
    xs, ys = x[order], y[order]
    positions = np.flatnonzero(xs[:-1] < xs[1:])
    if positions.size == 0:
        return np.array([], dtype=float), np.array([], dtype=float), None, None
    thresholds = xs[positions] / 2 + xs[positions + 1] / 2
    # При округлении середины до левой границы сохраняем непустой сплит x < t.
    thresholds = np.where(thresholds <= xs[positions], xs[positions + 1], thresholds)
    left_n = positions + 1
    right_n = len(y) - left_n
    prefix = np.cumsum(ys, dtype=float)
    left_p = prefix[positions] / left_n
    right_p = (prefix[-1] - prefix[positions]) / right_n
    ginis = -(left_n * 2 * left_p * (1 - left_p)
              + right_n * 2 * right_p * (1 - right_p)) / len(y)
    best = int(np.flatnonzero(np.isclose(ginis, ginis.max(), rtol=0, atol=1e-14))[0])
    return thresholds, ginis, float(thresholds[best]), float(ginis[best])


class DecisionTree(ClassifierMixin, BaseEstimator):
    def __init__(self, feature_types, max_depth=None, min_samples_split=None,
                 min_samples_leaf=None):
        # Не преобразуем параметры в __init__: это необходимо для sklearn.clone.
        self.feature_types = feature_types
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf

    @staticmethod
    def _sample_limit(value, default, minimum, n, upper):
        if value is None:
            return default
        if isinstance(value, numbers.Integral) and not isinstance(value, bool):
            if value < minimum:
                raise ValueError("Слишком малое число объектов")
            return int(value)
        if isinstance(value, numbers.Real) and 0 < value <= upper:
            return max(minimum, int(np.ceil(value * n)))
        raise ValueError("Некорректное ограничение на число объектов")

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        if X.ndim != 2 or y.ndim != 1 or len(X) != len(y) or len(y) == 0:
            raise ValueError("Ожидаются непустые X (n, p) и y (n,)")
        if len(self.feature_types) != X.shape[1]:
            raise ValueError("Число типов не совпадает с числом признаков")
        if any(t not in ("real", "categorical") for t in self.feature_types):
            raise ValueError("Неизвестный тип признака")
        if self.max_depth is not None and (
            isinstance(self.max_depth, bool)
            or not isinstance(self.max_depth, numbers.Integral)
            or self.max_depth < 1
        ):
            raise ValueError("max_depth должен быть положительным целым или None")
        self.classes_, encoded_y = np.unique(y, return_inverse=True)
        if len(self.classes_) > 2:
            raise ValueError("Поддерживается только бинарная классификация")
        self.n_features_in_ = X.shape[1]
        self._feature_types = self.feature_types
        self._max_depth = self.max_depth
        self._min_samples_leaf = self._sample_limit(
            self.min_samples_leaf, 1, 1, len(y), 0.5)
        self._min_samples_split = self._sample_limit(
            self.min_samples_split, 2, 2, len(y), 1.0)
        self._tree = {}
        self._fit_node(X, encoded_y, self._tree, depth=0)
        return self

    def _fit_node(self, sub_X, sub_y, node, depth=0):
        node["n_samples"] = len(sub_y)
        node["depth"] = depth
        node["type"] = "terminal"
        # При равенстве частот выбирается первый класс в self.classes_.
        node["class"] = self.classes_[np.argmax(np.bincount(sub_y, minlength=2))]
        if (np.all(sub_y == sub_y[0])
            or (self._max_depth is not None and depth >= self._max_depth)
            or len(sub_y) < max(self._min_samples_split, 2 * self._min_samples_leaf)):
            return

        best_score = -np.inf
        best = None
        for feature, feature_type in enumerate(self._feature_types):
            raw = sub_X[:, feature]
            if feature_type == "real":
                values = np.asarray(raw, dtype=float)
                categories_map = None
            else:
                categories, inverse, counts = np.unique(
                    raw, return_inverse=True, return_counts=True)
                positives = np.bincount(inverse, weights=sub_y, minlength=len(categories))
                order = np.argsort(positives / counts, kind="stable")
                ranks = np.empty(len(categories), dtype=int)
                ranks[order] = np.arange(len(categories))
                values = ranks[inverse]
                categories_map = dict(zip(categories.tolist(), ranks.tolist()))

            thresholds, scores, _, _ = find_best_split(values, sub_y)
            if thresholds.size == 0:
                continue
            left_n = np.searchsorted(np.sort(values), thresholds, side="left")
            valid = ((left_n >= self._min_samples_leaf)
                     & (len(sub_y) - left_n >= self._min_samples_leaf))
            # Ищем лучший среди допустимых порогов, а не отбрасываем признак
            # целиком, если его неограниченный оптимум нарушает min_samples_leaf.
            if not np.any(valid):
                continue
            thresholds, scores = thresholds[valid], scores[valid]
            index = np.flatnonzero(np.isclose(scores, scores.max(), rtol=0, atol=1e-14))[0]
            score, threshold = float(scores[index]), float(thresholds[index])
            if best is None or score > best_score + 1e-14:
                best_score = score
                best = (feature, threshold, values < threshold, categories_map)

        if best is None:
            return
        feature, threshold, mask, categories_map = best
        node["type"] = "nonterminal"
        node["feature_split"] = feature
        if categories_map is None:
            node["threshold"] = threshold
        else:
            node["categories_split"] = [c for c, rank in categories_map.items() if rank < threshold]
        node["left_child"], node["right_child"] = {}, {}
        self._fit_node(sub_X[mask], sub_y[mask], node["left_child"], depth + 1)
        self._fit_node(sub_X[~mask], sub_y[~mask], node["right_child"], depth + 1)

    def _predict_node(self, x, node):
        while node["type"] != "terminal":
            feature = node["feature_split"]
            if self._feature_types[feature] == "real":
                go_left = float(x[feature]) < node["threshold"]
            else:
                go_left = x[feature] in node["categories_split"]
            node = node["left_child"] if go_left else node["right_child"]
        return node["class"]

    def predict(self, X):
        check_is_fitted(self, "classes_")
        X = np.asarray(X)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError("Неверная форма X")
        return np.asarray([self._predict_node(x, self._tree) for x in X], dtype=self.classes_.dtype)

    def get_depth(self):
        check_is_fitted(self, "classes_")
        def depth(node):
            if node["type"] == "terminal":
                return node["depth"]
            return max(depth(node["left_child"]), depth(node["right_child"]))
        return depth(self._tree)

    def get_n_leaves(self):
        check_is_fitted(self, "classes_")
        def leaves(node):
            if node["type"] == "terminal":
                return 1
            return leaves(node["left_child"]) + leaves(node["right_child"])
        return leaves(self._tree)
