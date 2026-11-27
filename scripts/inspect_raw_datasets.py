from pathlib import Path
import pickle
import h5py
import pandas as pd
import numpy as np


def describe_h5_node(node, prefix=""):
    if isinstance(node, h5py.Dataset):
        try:
            arr = node[()]
        except Exception as exc:
            print(prefix + f"{node.name}: dataset error {exc}")
            return
        print(prefix + f"{node.name}: dataset shape={getattr(arr, 'shape', None)} dtype={getattr(arr, 'dtype', None)}")
        if hasattr(arr, "shape") and len(arr.shape) >= 1:
            if arr.shape[0] > 0:
                sample = arr[0]
                if hasattr(sample, "shape") and len(sample.shape) > 0:
                    print(prefix + f"  sample0 type={type(sample)} shape={getattr(sample, 'shape', None)}")
                else:
                    print(prefix + f"  sample0={sample}")
    elif isinstance(node, h5py.Group):
        print(prefix + f"{node.name}: group")
        for key in node.keys():
            describe_h5_node(node[key], prefix + "  ")
    else:
        print(prefix + f"{node.name}: {type(node)}")


for name, traffic_path, adj_path in [
    ("METR-LA", Path("raw/METR-LA/metr-la.h5"), Path("raw/METR-LA/adj_mx.pkl")),
    ("PEMS-BAY", Path("raw/PEMS-BAY/pems-bay.h5"), Path("raw/PEMS-BAY/adj_mx.pkl")),
]:
    print(f"=== {name} ===")
    print("traffic exists", traffic_path.exists())
    print("adj exists", adj_path.exists())
    if traffic_path.exists():
        try:
            df = pd.read_hdf(traffic_path)
            print("read_hdf ->", type(df), df.shape)
            print("columns type", type(df.columns), "first 10", list(df.columns[:10]))
            print("index type", type(df.index), "first 3", list(df.index[:3]))
            print("head\n", df.head(2))
        except Exception as exc:
            print("read_hdf failed:", exc)
            with h5py.File(traffic_path, "r") as f:
                print("h5 root keys:", list(f.keys())[:20])
                for key in f.keys():
                    describe_h5_node(f[key])
    if adj_path.exists():
        with adj_path.open("rb") as fh:
            try:
                obj = pickle.load(fh)
            except UnicodeDecodeError:
                fh.seek(0)
                obj = pickle.load(fh, encoding="latin1")
        print("pickle type", type(obj))
        if isinstance(obj, tuple):
            sensor_ids, mapping, adj = obj
            print("sensor_ids len", len(sensor_ids), "first 10", list(sensor_ids[:10]))
            print("adj shape", np.asarray(adj).shape)
            print("mapping len", len(mapping))
        elif isinstance(obj, list):
            print("list length", len(obj))
            if len(obj) > 0:
                print("first item type", type(obj[0]), "repr", repr(obj[0])[:300])
                if isinstance(obj[0], list):
                    print("first sublist len", len(obj[0]))
        else:
            print(type(obj), repr(obj)[:500])
    print()
