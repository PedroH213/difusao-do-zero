import numpy as np


def time_embedding(t, width=16):
    frequencies = np.exp(-np.log(10000) * np.arange(width // 2) / (width // 2))
    angles = np.asarray(t).reshape(-1, 1) * frequencies[None, :]
    return np.concatenate((np.sin(angles), np.cos(angles)), axis=1).astype(np.float32)


class MLP:
    def __init__(self, sizes=(18, 128, 128, 128, 2), seed=0, dtype=np.float32):
        rng = np.random.default_rng(seed)
        self.params = {}
        self.layers = len(sizes) - 1
        for i, (a, b) in enumerate(zip(sizes, sizes[1:])):
            self.params[f'W{i}'] = (rng.standard_normal((a, b)) * np.sqrt(2 / a)).astype(dtype)
            self.params[f'b{i}'] = np.zeros(b, dtype=dtype)

    def forward(self, x):
        cache = []
        for i in range(self.layers):
            z = x @ self.params[f'W{i}'] + self.params[f'b{i}']
            cache.append((x, z))
            x = np.maximum(z, 0) if i < self.layers - 1 else z
        return x, cache

    def backward(self, derivative, cache):
        grads = {}
        for i in reversed(range(self.layers)):
            x, z = cache[i]
            if i < self.layers - 1:
                derivative = derivative * (z > 0)
            grads[f'W{i}'] = x.T @ derivative
            grads[f'b{i}'] = derivative.sum(axis=0)
            derivative = derivative @ self.params[f'W{i}'].T
        return grads


class Adam:
    def __init__(self, params, lr=0.001):
        self.lr = lr
        self.step = 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def update(self, params, grads):
        self.step += 1
        for k in params:
            g = grads[k]
            self.m[k] = 0.9 * self.m[k] + 0.1 * g
            self.v[k] = 0.999 * self.v[k] + 0.001 * g * g
            m = self.m[k] / (1 - 0.9 ** self.step)
            v = self.v[k] / (1 - 0.999 ** self.step)
            params[k] -= self.lr * m / (np.sqrt(v) + 1e-8)
