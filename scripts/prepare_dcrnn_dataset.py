"""Convert trusted DCRNN-format traffic files into this project's NPZ format.

The DCRNN benchmark distributions commonly contain a traffic HDF5 file (for
example ``metr-la.h5``) and an ``adj_mx.pkl`` graph file. Only use files from a
trusted source: pickle files can execute code when loaded.

Example:
  python scripts/prepare_dcrnn_dataset.py \
    --traffic-h5 raw/METR-LA/metr-la.h5 \
    --adj-pickle raw/METR-LA/adj_mx.pkl \
    --output data/METR-LA
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import h5py  # type: ignore
except ImportError:  # pragma: no cover - optional dependency for HDF5 support
    h5py = None


def load_adjacency(path: Path) -> tuple[list[str], np.ndarray]:
    # Pickle is inherently unsafe for untrusted input. DCRNN's official graph
    # file contains (sensor_ids, sensor_id_to_ind, adjacency_matrix).
    with path.open("rb") as handle:
        try:
            sensor_ids, _, adjacency = pickle.load(handle)
        except UnicodeDecodeError:
            handle.seek(0)
            sensor_ids, _, adjacency = pickle.load(handle, encoding="latin1")
    return [str(sensor) for sensor in sensor_ids], np.asarray(adjacency, dtype=np.float32)


def load_traffic_frame(path: Path) -> pd.DataFrame:
    try:
        return pd.read_hdf(path)
    except Exception:
        if h5py is None:
            raise

    with h5py.File(path, "r") as handle:
        if "df" in handle and isinstance(handle["df"], h5py.Group):
            group = handle["df"]
            if "block0_values" in group:
                values = np.asarray(group["block0_values"][()])
                if values.ndim == 1:
                    values = values[:, None]
                if values.ndim != 2:
                    raise ValueError(f"Unsupported array shape {values.shape} in HDF5 file {path}")
                columns = [c.decode("utf-8") if isinstance(c, (bytes, np.bytes_)) else str(c) for c in np.asarray(group["block0_items"][()]).tolist()]
                index_values = np.asarray(group["axis1"][()])
                index = pd.to_datetime(index_values)
                return pd.DataFrame(values, index=index, columns=columns)

        if "speed" in handle and isinstance(handle["speed"], h5py.Group):
            group = handle["speed"]
            if "block0_values" in group:
                values = np.asarray(group["block0_values"][()])
                if values.ndim == 1:
                    values = values[:, None]
                if values.ndim != 2:
                    raise ValueError(f"Unsupported array shape {values.shape} in HDF5 file {path}")
                columns = [str(c) for c in np.asarray(group["block0_items"][()]).tolist()]
                index_values = np.asarray(group["axis1"][()])
                index = pd.to_datetime(index_values)
                return pd.DataFrame(values, index=index, columns=columns)

        data = None
        for _, item in handle.items():
            if isinstance(item, h5py.Dataset):
                candidate = item[()]
                if isinstance(candidate, np.ndarray) and candidate.ndim >= 2:
                    data = candidate
                    break
            elif hasattr(item, "keys"):
                for _, nested in item.items():
                    if isinstance(nested, h5py.Dataset):
                        candidate = nested[()]
                        if isinstance(candidate, np.ndarray) and candidate.ndim >= 2:
                            data = candidate
                            break
                if data is not None:
                    break
        if data is None:
            raise ValueError(f"Unable to infer a tabular matrix from HDF5 file {path}")
        if data.ndim == 1:
            data = data[:, None]
        if data.ndim == 2:
            return pd.DataFrame(data)
        raise ValueError(f"Unsupported array shape {data.shape} in HDF5 file {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traffic-h5", required=True)
    parser.add_argument("--adj-pickle", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--add-time-of-day",
        action="store_true",
        help="Add a normalized [0, 1) time-of-day feature alongside traffic speed.",
    )
    args = parser.parse_args()
    traffic_h5, adj_pickle, output = Path(args.traffic_h5), Path(args.adj_pickle), Path(args.output)
    if not traffic_h5.is_file() or not adj_pickle.is_file():
        raise FileNotFoundError("Both --traffic-h5 and --adj-pickle must exist")

    frame = load_traffic_frame(traffic_h5)
    sensor_ids, adjacency = load_adjacency(adj_pickle)
    columns = [str(column) for column in frame.columns]
    frame.columns = columns
    missing_sensors = set(sensor_ids) - set(columns)
    if missing_sensors:
        raise ValueError(f"traffic file lacks {len(missing_sensors)} sensors found in graph file")
    frame = frame.loc[:, sensor_ids]
    missing_before = int(frame.isna().sum().sum())
    # Linear interpolation uses only neighbouring observations; endpoint gaps are
    # filled with the nearest available reading. Record this choice in the paper.
    frame = frame.interpolate(limit_direction="both").ffill().bfill()
    if frame.isna().any().any():
        raise ValueError("missing values remain after imputation")

    speed = frame.to_numpy(dtype=np.float32)
    features = [speed[..., None]]
    if args.add_time_of_day:
        index = pd.to_datetime(frame.index)
        minutes = index.hour * 60 + index.minute
        time_of_day = np.asarray(minutes, dtype=np.float32) / (24 * 60)
        features.append(np.broadcast_to(time_of_day[:, None, None], (len(frame), speed.shape[1], 1)).copy())
    data = np.concatenate(features, axis=-1)

    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "data.npz", data=data)
    np.savez_compressed(output / "adj.npz", adj=adjacency)
    metadata = {
        "traffic_source": str(traffic_h5),
        "graph_source": str(adj_pickle),
        "time_steps": int(data.shape[0]),
        "sensors": int(data.shape[1]),
        "features": int(data.shape[2]),
        "missing_values_before_imputation": missing_before,
        "imputation": "linear interpolation, then forward/backward fill",
        "time_of_day_feature": bool(args.add_time_of_day),
    }
    (output / "preprocessing.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))
    print(f"\nCreated {output / 'data.npz'} and {output / 'adj.npz'}")


if __name__ == "__main__":
    main()
