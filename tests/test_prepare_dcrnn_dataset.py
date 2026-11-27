import h5py
import numpy as np
import pandas as pd

from scripts.prepare_dcrnn_dataset import load_traffic_frame


def test_load_traffic_frame_reads_dcrnn_hdf5_layout(tmp_path):
    traffic_path = tmp_path / "traffic.h5"
    with h5py.File(traffic_path, "w") as handle:
        group = handle.create_group("df")
        group.create_dataset("axis0", data=np.array([b"sensor_a", b"sensor_b"], dtype="S"))
        group.create_dataset("axis1", data=np.array([1_700_000_000_000_000_000, 1_700_000_000_100_000_000], dtype=np.int64))
        group.create_dataset("block0_items", data=np.array([b"sensor_a", b"sensor_b"], dtype="S"))
        group.create_dataset("block0_values", data=np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64))

    frame = load_traffic_frame(traffic_path)

    assert isinstance(frame, pd.DataFrame)
    assert frame.shape == (2, 2)
    assert list(frame.columns) == ["sensor_a", "sensor_b"]
    assert frame.index[0].to_pydatetime().year >= 2023
