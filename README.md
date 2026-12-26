# perceptron-from-scratch

The perceptron and its averaged variant, written out with the update rule visible. On a mistake the
weight vector moves by `learning_rate * y * x` and the bias by `learning_rate * y`; if the data is
linearly separable that stops after a finite number of updates, and if it is not, it never stops. The
averaged perceptron keeps a running mean of the weight vectors instead of the last one, which is usually
the better classifier for the same number of updates.

## Layout

```
perceptron/model.py    Perceptron and AveragedPerceptron: fit, predict, score, deterministic shuffling
tests/test_model.py    separable data, the averaged variant, XOR failing, seeds, validation
demo.py                two Gaussian blobs, rising noise, and XOR at three epoch counts
```

## Run it

```
python3 -m pytest -q
python3 demo.py
```

## Real output

```
two overlapping Gaussian blobs, 200 training rows, 200 fresh rows
  perceptron train 1.000  test 0.980  updates 19
  averaged   train 0.995  test 0.980  updates 19

the same data with more noise: the line has to give up accuracy
  noise sd 0.6  train accuracy 1.000
  noise sd 1.0  train accuracy 0.990
  noise sd 1.5  train accuracy 0.950
  noise sd 2.5  train accuracy 0.860

XOR: one straight line cannot separate it, so accuracy stays at chance
  10    epochs  accuracy 0.50  updates 40  weights [0.0, 0.0] bias 0.00
  100   epochs  accuracy 0.50  updates 341  weights [-1.0, -1.0] bias -1.00
  1000  epochs  accuracy 0.50  updates 3329  weights [0.0, 0.0] bias -1.00
```

Tests:

```
......                                                                   [100%]
6 passed in 0.01s
```

## What the numbers say

- On the two overlapping blobs it needs 19 updates and gets 0.980 on 200 fresh rows, with train accuracy
  0.995 to 1.000. That is the expected shape: the perceptron finds *a* separating line, not the best one,
  so it sits right at the boundary and generalises slightly worse than it fits.
- The averaged variant lands in the same place here (0.980 test). With one clean linear boundary and few
  updates there is nothing for averaging to fix, which is the honest result rather than a win to report.
- Accuracy falls as the classes overlap more: 1.000 at sd 0.6 down to 0.860 at sd 2.5. No line can do
  better, and the model does not pretend otherwise.
- XOR stays at chance accuracy no matter how long it trains: 0.50 at 10, 100 and 1000 epochs, with the
  weights swinging and never settling. That is the classic demonstration, and it is in the test suite so
  the failure is asserted rather than hoped for.

## Limits

- Binary labels only, and only -1/1. No multiclass, no kernel, no margin.
- No regularisation and no learning-rate schedule; the rate is constant, which is why the weights on XOR
  keep oscillating instead of shrinking.
- Convergence is only guaranteed when the data is linearly separable. On real data the epoch cap is what
  stops training, so `updates` is the number that tells you whether it converged.
- Deterministic shuffling comes from `random.Random(seed)` and Python's Mersenne Twister; the same seed
  reproduces a run, a different Python version is not guaranteed to.
