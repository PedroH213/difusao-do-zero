import argparse
import json
from pathlib import Path
import numpy as np
from .data import spiral
from .network import MLP, Adam, time_embedding
from .diffusion import Diffusion, chamfer


def train(schedule, seed, epochs, output, batch=256):
    rng = np.random.default_rng(seed)
    data = spiral(5000, seed=42)
    net = MLP(seed=seed)
    opt = Adam(net.params)
    diffusion = Diffusion(schedule=schedule)
    losses, snapshots = [], []
    checkpoints = sorted(set([1, max(1, epochs // 3), max(1, 2 * epochs // 3), epochs]))
    for epoch in range(1, epochs + 1):
        total = 0.0
        for indices in np.array_split(rng.permutation(len(data)), (len(data) + batch - 1) // batch):
            x = data[indices]
            t = rng.integers(0, diffusion.steps, size=len(x))
            noise = rng.standard_normal(x.shape).astype(np.float32)
            xt = diffusion.corrupt(x, t, noise)
            pred, cache = net.forward(np.concatenate((xt, time_embedding(t)), axis=1))
            error = pred - noise
            total += float(np.mean(error ** 2)) * len(x)
            grads = net.backward(2 * error / error.size, cache)
            opt.update(net.params, grads)
        losses.append(total / len(data))
        if epoch in checkpoints:
            samples, frames = diffusion.sample(net, 500, seed=seed + 100, record=True)
            snapshots.append({'epoch': epoch, 'chamfer': chamfer(samples, data),
                              'frames': np.round(np.asarray(frames)[:, :250], 4).tolist()})
            print(f'{schedule} seed={seed} epoch={epoch} loss={losses[-1]:.5f} chamfer={snapshots[-1]["chamfer"]:.5f}', flush=True)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    result = {'schedule': schedule, 'seed': seed, 'loss': losses, 'snapshots': snapshots,
              'real': np.round(data[::10], 4).tolist()}
    (output / f'{schedule}-{seed}.json').write_text(json.dumps(result, separators=(',', ':')), encoding='utf-8')
    np.savez_compressed(output / f'{schedule}-{seed}.npz', **net.params)
    return snapshots[-1]['chamfer']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=1500)
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    parser.add_argument('--schedules', nargs='+', choices=['linear', 'cosine'], default=['linear', 'cosine'])
    parser.add_argument('--output', default='web/data')
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('--epochs must be positive')
    results = []
    for schedule in args.schedules:
        for seed in args.seeds:
            score = train(schedule, seed, args.epochs, args.output)
            results.append({'schedule': schedule, 'seed': seed, 'chamfer': score})
    Path(args.output, 'results.json').write_text(json.dumps(results, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
