from __future__ import annotations
import numpy as np

from sklearn.tree import DecisionTreeRegressor
from .sampler import FeatureSampler
from scipy.optimize import minimize_scalar
from scipy.special import expit


class Booster:
    def __init__(self, base_estimator, feature_sampler, n_estimators=10, lr=.5, **params):
        """
        n_estimators : int
            number of base estimators
        base_estimator : class
            class with fit() and predict() methods
        feature_sampler : instance of FeatureSampler
        lr : float
            learning rate for estimators
        params : kwargs
            kwargs for base_estimator init
        """
        self.n_estimators = n_estimators
        self.base_estimator = base_estimator
        self.feature_sampler = feature_sampler
        self.estimators = []
        self.indices = []
        self.weights = []
        self.lr = lr
        self.params = params

    def _fit_first_estimator(self, X, y) -> Booster:

        #############################
        ### ╰( ͡° ͜ʖ ͡° )つ──────☆*:・ﾟ
        #############################

        raise NotImplementedError('Put your code here')

    def _gradient(self, y_true, y_pred):
        raise NotImplementedError

    def _loss(self, y_true, y_pred):
        raise NotImplementedError

    def _fit_base_estimator(self, X, y, predictions):
        raise NotImplementedError

    def fit(self, X, y) -> Booster:
        """
        Calculate final predictions:
            1) fit first estimator
            2) fit next estimator based on previous predictions
            3) update predictions
            4) go to step 2
        Don't forget, that each estimator has its own feature indices for prediction
        """

        self.estimators = []
        self.indices = []
        self.weights = []

        #############################
        ### ╰( ͡° ͜ʖ ͡° )つ──────☆*:・ﾟ
        #############################

        raise NotImplementedError('Put your code here')

    def predict(self, X) -> np.ndarray:
        """
        Returns
        -------
        scores : numpy ndarray of shape (n_objects,)
            Weighted sum of the base estimators' predictions for each object.
            In binary classification these scores are logits.

        Calculate final predictions:
            1) calculate first estimator predictions
            2) calculate updates from next estimator
            3) update predictions
            4) go to step 2
        Don't forget, that each estimator has its own feature indices for prediction
        """
        if not (0 < len(self.estimators) == len(self.indices) == len(self.weights)):
            raise RuntimeError('Booster is not fitted', (len(self.estimators), len(self.indices)))

        #############################
        ### ╰( ͡° ͜ʖ ͡° )つ──────☆*:・ﾟ
        #############################

        raise NotImplementedError('Put your code here')


class GradientBoostingClassifier(Booster):
    def __init__(self, n_estimators=30, max_features_samples=0.8, lr=.5, max_depth=None, min_samples_leaf=1,
                 random_state=None, **params):
        base_estimator = DecisionTreeRegressor
        feature_sampler = FeatureSampler(max_samples=max_features_samples, random_state=random_state)

        super().__init__(
            base_estimator=base_estimator,
            feature_sampler=feature_sampler,
            n_estimators=n_estimators,
            lr=lr,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
            **params,
        )

    def _gradient(self, y_true, y_pred) -> np.ndarray:
        """
        Calculate gradient for NLL
        """

        #############################
        ### ╰( ͡° ͜ʖ ͡° )つ──────☆*:・ﾟ
        #############################

        raise NotImplementedError('Put your code here')

    def _loss(self, y_true, y_pred) -> float:
        """
        Calculate average NLL
        """

        #############################
        ### ╰( ͡° ͜ʖ ͡° )つ──────☆*:・ﾟ
        #############################

        raise NotImplementedError('Put your code here')

    def _fit_base_estimator(self, X, y, predictions) -> GradientBoostingClassifier:
        """
        Fits next estimator:
            1) calculate gradient
            2) select random indices of features for current estimator
            3) fit base_estimator (use only the selected features)
            4) save base_estimator (self.estimators) and feature indices (self.indices)
            5) find optimal weight for estimator using one-dimensional optimization

        NOTE that self.base_estimator is class and you should init it with
        self.base_estimator(**self.params) before fitting
        
        For one-dimensional optimization you may use scipy.optimize.minimize_scalar
        """

        #############################
        ### ╰( ͡° ͜ʖ ͡° )つ──────☆*:・ﾟ
        #############################

        raise NotImplementedError('Put your code here')

    def predict_proba(self, X):
        """Return the probability of class 1 for each object."""
        return expit(super().predict(X))

    def predict(self, X):
        return (self.predict_proba(X) > 0.5).astype(int)
