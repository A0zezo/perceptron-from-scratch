import random

import pytest

from perceptron import AveragedPerceptron, Perceptron


def separable(seed=1, per_class=40):
    rng = random.Random(seed)
    rows, labels = [], []
    for _ in range(per_class):
        rows.append([rng.gauss(2, 0.5), rng.gauss(2, 0.5)])
        labels.append(1)
        rows.append([rng.gauss(-2, 0.5), rng.gauss(-2, 0.5)])
        labels.append(-1)
    return rows, labels


def test_learns_a_separable_problem():
    rows, labels = separable()
    model = Perceptron(epochs=20, seed=0).fit(rows, labels)
    assert model.score(rows, labels) == 1.0
    assert model.updates > 0


def test_averaged_variant_also_learns_it():
    rows, labels = separable(seed=4)
    model = AveragedPerceptron(epochs=20, seed=0).fit(rows, labels)
    assert model.score(rows, labels) == 1.0


def test_xor_cannot_be_learned():
    rows = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
    labels = [-1, 1, 1, -1]
    model = Perceptron(epochs=50, seed=0).fit(rows, labels)
    assert model.score(rows, labels) < 1.0        # a single straight line cannot separate XOR


def test_deterministic_with_a_seed():
    rows, labels = separable(seed=7)
    first = Perceptron(epochs=5, seed=42).fit(rows, labels)
    second = Perceptron(epochs=5, seed=42).fit(rows, labels)
    assert first.weights == second.weights and first.updates == second.updates


def test_predictions_are_labels():
    rows, labels = separable()
    model = Perceptron(epochs=10, seed=0).fit(rows, labels)
    assert set(model.predict(rows)) <= {-1, 1}


def test_validation():
    model = Perceptron()
    with pytest.raises(ValueError):
        Perceptron(learning_rate=0)
    with pytest.raises(ValueError):
        Perceptron(epochs=0)
    with pytest.raises(ValueError):
        model.fit([], [])
    with pytest.raises(ValueError):
        model.fit([[1.0]], [1, -1])
    with pytest.raises(ValueError):
        model.fit([[1.0]], [2])
    with pytest.raises(ValueError):
        model.fit([[1.0, 2.0], [1.0]], [1, -1])
