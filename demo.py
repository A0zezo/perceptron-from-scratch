"""Two Gaussian blobs, an XOR case that cannot be learned, and the averaged variant."""
import random

from perceptron import AveragedPerceptron, Perceptron


def blobs(seed, per_class=100, noise=1.0):
    rng = random.Random(seed)
    rows, labels = [], []
    for _ in range(per_class):
        rows.append([rng.gauss(1.5, noise), rng.gauss(1.5, noise)])
        labels.append(1)
        rows.append([rng.gauss(-1.5, noise), rng.gauss(-1.5, noise)])
        labels.append(-1)
    return rows, labels


train_rows, train_labels = blobs(1)
test_rows, test_labels = blobs(2)
print("two overlapping Gaussian blobs, 200 training rows, 200 fresh rows")
for name, model in (("perceptron", Perceptron(epochs=20, seed=0)),
                    ("averaged", AveragedPerceptron(epochs=20, seed=0))):
    model.fit(train_rows, train_labels)
    print(f"  {name:<10} train {model.score(train_rows, train_labels):.3f}  test {model.score(test_rows, test_labels):.3f}  updates {model.updates}")

print()
print("the same data with more noise: the line has to give up accuracy")
for noise in (0.6, 1.0, 1.5, 2.5):
    rows, labels = blobs(3, noise=noise)
    model = AveragedPerceptron(epochs=20, seed=0).fit(rows, labels)
    print(f"  noise sd {noise:<4} train accuracy {model.score(rows, labels):.3f}")

print()
print("XOR: one straight line cannot separate it, so accuracy stays at chance")
xor_rows = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
xor_labels = [-1, 1, 1, -1]
for epochs in (10, 100, 1000):
    model = Perceptron(epochs=epochs, seed=0).fit(xor_rows, xor_labels)
    print(f"  {epochs:<5} epochs  accuracy {model.score(xor_rows, xor_labels):.2f}  updates {model.updates}  weights {[round(w, 2) for w in model.weights]} bias {model.bias:.2f}")
