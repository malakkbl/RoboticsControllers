"""A small multilayer perceptron with hand-written gradients and Adam, in numpy (PyTorch is not a dependency of this repository)."""
import numpy as np


class MLP:
    def __init__(self, rng, sizes, leak=0.0, out_scale=1.0):
        self.W = [rng.normal(0, np.sqrt(2 / a), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]
        self.W[-1] *= out_scale
        self.leak = leak
        self.params = self.W + self.b
        self.m, self.v, self.t = [0 * p for p in self.params], [0 * p for p in self.params], 0

    def __call__(self, x):
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            x = x @ W + b
            if i < len(self.W) - 1:
                x = np.where(x > 0, x, self.leak * x)
        return x

    def forward(self, x):
        cache = []
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            y = x @ W + b
            s = np.where(y > 0, 1.0, self.leak) if i < len(self.W) - 1 else None
            cache.append((x, s))
            x = y if s is None else y * s
        return x, cache

    def backward(self, cache, g):
        """g = dLoss/d(output). Returns the gradients of all parameters and dLoss/d(input)."""
        gW, gb = [None] * len(self.W), [None] * len(self.W)
        for i in reversed(range(len(self.W))):
            x, s = cache[i]
            if s is not None:
                g = g * s
            gW[i], gb[i] = x.T @ g, g.sum(0)
            g = g @ self.W[i].T
        return gW + gb, g

    def adam(self, grads, lr):
        self.t += 1
        for p, g, m, v in zip(self.params, grads, self.m, self.v):
            m += 0.1 * (g - m)
            v += 0.001 * (g * g - v)
            p -= lr * (m / (1 - 0.9 ** self.t)) / (np.sqrt(v / (1 - 0.999 ** self.t)) + 1e-8)

    def copy_from(self, other, rate=1.0):
        for p, q in zip(self.params, other.params):
            p += rate * (q - p)

    def to_list(self):
        return {"W": [w.tolist() for w in self.W], "b": [b.tolist() for b in self.b], "leak": self.leak}

    @classmethod
    def from_list(cls, d):
        n = cls.__new__(cls)
        n.W, n.b, n.leak = [np.array(w) for w in d["W"]], [np.array(b) for b in d["b"]], d["leak"]
        n.params = n.W + n.b
        return n
