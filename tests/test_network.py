import unittest
import numpy as np
from spiral_diffusion.network import MLP, Adam, time_embedding
from spiral_diffusion.diffusion import Diffusion, chamfer
from spiral_diffusion.data import spiral


class NetworkTests(unittest.TestCase):
    def test_gradients(self):
        rng = np.random.default_rng(4)
        net = MLP((3, 5, 4, 2), seed=5, dtype=np.float64)
        x = rng.normal(size=(4, 3))
        target = rng.normal(size=(4, 2))
        pred, cache = net.forward(x)
        grads = net.backward(2 * (pred - target) / pred.size, cache)
        h = 1e-6
        for key, param in net.params.items():
            for index in np.ndindex(param.shape):
                old = param[index]
                param[index] = old + h
                plus = np.mean((net.forward(x)[0] - target) ** 2)
                param[index] = old - h
                minus = np.mean((net.forward(x)[0] - target) ** 2)
                param[index] = old
                self.assertAlmostEqual((plus - minus) / (2 * h), grads[key][index], places=6)

    def test_simple_regression(self):
        x = np.array([[-1.], [0.], [1.], [2.]], dtype=np.float32)
        y = 2 * x + 1
        net = MLP((1, 16, 1), seed=2)
        opt = Adam(net.params, lr=0.01)
        for _ in range(500):
            pred, cache = net.forward(x)
            opt.update(net.params, net.backward(2 * (pred - y) / y.size, cache))
        self.assertLess(np.mean((net.forward(x)[0] - y) ** 2), 0.01)

    def test_diffusion(self):
        x = spiral()
        self.assertEqual(x.shape, (5000, 2))
        self.assertLessEqual(np.max(np.abs(x)), 1)
        self.assertEqual(time_embedding([0, 1]).shape, (2, 16))
        for schedule in ('linear', 'cosine'):
            d = Diffusion(schedule=schedule)
            self.assertTrue(np.all(np.diff(d.abar) < 0))
            self.assertEqual(d.corrupt(x[:2], np.array([0, 99]), np.zeros((2, 2))).shape, (2, 2))
        self.assertEqual(chamfer(x[:10], x[:10]), 0)


if __name__ == '__main__':
    unittest.main()
