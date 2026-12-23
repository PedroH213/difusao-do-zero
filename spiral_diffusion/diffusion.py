import numpy as np


class Diffusion:
    def __init__(self, steps=100, schedule='linear'):
        self.steps = steps
        if schedule == 'linear':
            beta = np.linspace(0.0001, 0.1, steps)
        elif schedule == 'cosine':
            t = np.arange(steps + 1, dtype=np.float64) / steps
            abar = np.cos((t + 0.008) / 1.008 * np.pi / 2) ** 2
            abar /= abar[0]
            beta = np.clip(1 - abar[1:] / abar[:-1], 0.0001, 0.999)
        else:
            raise ValueError('Unknown schedule')
        self.beta = beta.astype(np.float32)
        self.alpha = 1 - self.beta
        self.abar = np.cumprod(self.alpha)

    def corrupt(self, x, t, noise):
        a = self.abar[t, None]
        return np.sqrt(a) * x + np.sqrt(1 - a) * noise

    def sample(self, model, n, seed=0, record=False):
        from .network import time_embedding
        rng = np.random.default_rng(seed)
        x = rng.standard_normal((n, 2)).astype(np.float32)
        frames = [x.copy()] if record else []
        for t in range(self.steps - 1, -1, -1):
            emb = time_embedding(np.full(n, t))
            eps, _ = model.forward(np.concatenate((x, emb), axis=1))
            x = (x - self.beta[t] / np.sqrt(1 - self.abar[t]) * eps) / np.sqrt(self.alpha[t])
            if t > 0:
                x += np.sqrt(self.beta[t]) * rng.standard_normal(x.shape).astype(np.float32)
            if record:
                frames.append(x.copy())
        return (x, frames) if record else x


def chamfer(a, b):
    """Média simétrica das distâncias euclidianas ao vizinho mais próximo."""
    def directed(x, y):
        total = 0.0
        for chunk in np.array_split(x, max(1, (len(x) + 127) // 128)):
            d = ((chunk[:, None, :] - y[None, :, :]) ** 2).sum(axis=2)
            total += np.sqrt(d.min(axis=1)).sum()
        return float(total / len(x))
    return (directed(a, b) + directed(b, a)) / 2
