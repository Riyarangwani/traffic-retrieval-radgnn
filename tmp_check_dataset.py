import numpy as np

x = np.load('data/METR-LA/data.npz')['data'][..., 0]
print('Zero values:', (x == 0).sum(), 'of', x.size)
print('Minimum:', x.min())
print('Quantiles:', np.quantile(x, [0, 0.01, 0.05, 0.5]))
