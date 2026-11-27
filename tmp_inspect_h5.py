import h5py
from pathlib import Path

for path_str in ["raw/METR-LA/metr-la.h5", "raw/PEMS-BAY/pems-bay.h5"]:
    path = Path(path_str)
    print(f"FILE: {path}")
    with h5py.File(path, "r") as f:
        print("keys:", list(f.keys()))
        for key in list(f.keys())[:10]:
            obj = f[key]
            print(" -", key, type(obj).__name__, getattr(obj, "shape", None), getattr(obj, "dtype", None))
            if hasattr(obj, "attrs"):
                print("   attrs:", list(obj.attrs.keys()))
        print()
