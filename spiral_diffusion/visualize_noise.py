import json
from pathlib import Path
import numpy as np
from .data import spiral
from .diffusion import Diffusion


def main():
    x = spiral(5000, 42)[::20]
    noise = np.random.default_rng(123).standard_normal(x.shape).astype(np.float32)
    data = {}
    for schedule in ('linear', 'cosine'):
        diffusion = Diffusion(schedule=schedule)
        data[schedule] = {
            'beta': diffusion.beta.tolist(), 'abar': diffusion.abar.tolist(),
            'frames': [np.round(diffusion.corrupt(x, np.full(len(x), t), noise), 4).tolist()
                       for t in range(diffusion.steps)]
        }
    path = Path('web/data/noise.json')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, separators=(',', ':')), encoding='utf-8')


if __name__ == '__main__':
    main()
