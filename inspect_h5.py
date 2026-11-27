import h5py
from pathlib import Path

for rel in ["raw/METR-LA/metr-la.h5", "raw/PEMS-BAY/pems-bay.h5", "raw/PEMS-BAY/pems-bay-meta.h5"]:
    path = Path(rel)
    print(f"FILE: {path}")
    with h5py.File(path, 'r') as f:
        print('keys:', list(f.keys()))
        for key in list(f.keys())[:8]:
            obj = f[key]
            print(' ', key, type(obj).__name__, getattr(obj, 'shape', None), getattr(obj, 'dtype', None))
        print()
