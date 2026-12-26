"""The perceptron and its averaged variant, written out.

The perceptron walks the training set, and whenever it misclassifies a point it adds the point (scaled
by the learning rate) to the weight vector. If the data is linearly separable it converges in a finite
number of updates; if it is not, it never converges and just keeps swinging, which is the honest limit
and the reason the demo includes an XOR case that cannot work.
"""
from __future__ import annotations

import random


class Perceptron:
    def __init__(self, learning_rate: float = 1.0, epochs: int = 20, seed: int | None = 0):
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if epochs < 1:
            raise ValueError("epochs must be at least 1")
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.seed = seed
        self.weights: list[float] = []
        self.bias = 0.0
        self.updates = 0

    @staticmethod
    def _check(X, y):
        rows = [list(map(float, row)) for row in X]
        labels = [int(value) for value in y]
        if not rows:
            raise ValueError("no training rows")
        if len(rows) != len(labels):
            raise ValueError("X and y must have the same length")
        if any(label not in (-1, 1) for label in labels):
            raise ValueError("labels must be -1 or 1")
        width = len(rows[0])
        if any(len(row) != width for row in rows):
            raise ValueError("all rows must have the same length")
        return rows, labels

    def _raw(self, row) -> float:
        return sum(weight * value for weight, value in zip(self.weights, row)) + self.bias

    def fit(self, X, y):
        rows, labels = self._check(X, y)
        rng = random.Random(self.seed)
        self.weights = [0.0] * len(rows[0])
        self.bias = 0.0
        self.updates = 0
        order = list(range(len(rows)))
        for _ in range(self.epochs):
            rng.shuffle(order)
            mistakes = 0
            for index in order:
                if labels[index] * self._raw(rows[index]) <= 0:
                    for feature, value in enumerate(rows[index]):
                        self.weights[feature] += self.learning_rate * labels[index] * value
                    self.bias += self.learning_rate * labels[index]
                    self.updates += 1
                    mistakes += 1
            if mistakes == 0:
                break
        return self

    def predict(self, X):
        rows = [list(map(float, row)) for row in X]
        if self.weights and any(len(row) != len(self.weights) for row in rows):
            raise ValueError("rows have the wrong number of features")
        return [1 if self._raw(row) > 0 else -1 for row in rows]

    def score(self, X, y):
        predictions = self.predict(X)
        labels = [int(value) for value in y]
        if len(predictions) != len(labels):
            raise ValueError("X and y must have the same length")
        return sum(1 for predicted, actual in zip(predictions, labels) if predicted == actual) / len(labels)


class AveragedPerceptron(Perceptron):
    """Averages the weight vector over every update, which generalises better than the last one."""

    def fit(self, X, y):
        rows, labels = self._check(X, y)
        rng = random.Random(self.seed)
        self.weights = [0.0] * len(rows[0])
        self.bias = 0.0
        self.updates = 0
        totals = [0.0] * len(rows[0])
        bias_total = 0.0
        steps = 0
        order = list(range(len(rows)))
        for _ in range(self.epochs):
            rng.shuffle(order)
            mistakes = 0
            for index in order:
                steps += 1
                if labels[index] * self._raw(rows[index]) <= 0:
                    for feature, value in enumerate(rows[index]):
                        self.weights[feature] += self.learning_rate * labels[index] * value
                    self.bias += self.learning_rate * labels[index]
                    self.updates += 1
                    mistakes += 1
                for feature in range(len(self.weights)):
                    totals[feature] += self.weights[feature]
                bias_total += self.bias
            if mistakes == 0:
                break
        if steps:
            self.weights = [total / steps for total in totals]
            self.bias = bias_total / steps
        return self
