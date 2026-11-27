# Retrieval-Augmented Dynamic GNN for Traffic Forecasting

This repository is a reproducible research starter for the paper topic:

> **Retrieval-Augmented Dynamic Graph Neural Networks for Robust and Low-Latency Traffic Forecasting**

It implements a retrieval-aware traffic forecaster that combines a dynamic graph neural network with historical-pattern retrieval. The retriever uses FAISS when available and automatically falls back to exact NumPy search for small experiments.

## What is included

- leakage-safe chronological train/validation/test splits;
- a data loader for `data.npz` traffic tensors and `adj.npz` road graphs;
- a `FaissHistoricalRetriever` that retrieves only **training-period** examples and excludes a training window from retrieving itself;
- a retrieval-aware dynamic GNN and a GRU baseline;
- accuracy, latency, throughput, and memory reporting;
- ablation flags for retrieval and dynamic adjacency;
- a synthetic-data generator so the full pipeline can be smoke-tested before downloading a public dataset.

## Quick start

Python 3.10+ is recommended.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .

# Create a small, artificial dataset and run a smoke test.
python scripts/generate_synthetic.py --output data/synthetic
python -m traffic_retrieval.train --data-dir data/synthetic --epochs 3 --batch-size 16 --device cpu
```

For a real experiment, place files in `data/METR-LA/` (or another dataset directory):

```text
data/METR-LA/
  data.npz  # key: data, shape [time, nodes, features]
  adj.npz   # key: adj, shape [nodes, nodes]
```

If you download the common DCRNN-format `*.h5` traffic file and trusted
`adj_mx.pkl` graph file, convert them with:

```powershell
python scripts/prepare_dcrnn_dataset.py --traffic-h5 raw/METR-LA/metr-la.h5 --adj-pickle raw/METR-LA/adj_mx.pkl --output data/METR-LA --add-time-of-day
```

The first feature is treated as the traffic target (normally speed). Extra features, such as time-of-day, weather, or event indicators, are supported.

```powershell
python -m traffic_retrieval.train --data-dir data/METR-LA --epochs 50 --history 12 --horizon 12 --k 8 --device cuda
```

Results are written to `runs/<timestamp>/metrics.json` and `runs/<timestamp>/predictions.npz`.
Run `python scripts/analyze_results.py --runs runs/<run-name>` to generate per-horizon and congestion-condition metrics for the paper tables.

## Reproducible paper protocol

1. Run the same protocol on at least two public datasets, such as METR-LA and PEMS-BAY.
2. Compare against historical average, GRU, and published graph-forecasting baselines implemented from their official codebases.
3. Run each model with at least three random seeds and report mean ± standard deviation.
4. Report MAE, RMSE, MAPE, latency, throughput, and peak memory.
5. Run the ablations below; do not claim retrieval helps unless its benefit is supported by these results.

```powershell
# Main model
python -m traffic_retrieval.train --data-dir data/METR-LA --run-name main

# Retrieval ablation
python -m traffic_retrieval.train --data-dir data/METR-LA --disable-retrieval --run-name no_retrieval

# Dynamic-graph ablation
python -m traffic_retrieval.train --data-dir data/METR-LA --disable-dynamic-graph --run-name static_graph

# GRU baseline
python -m traffic_retrieval.train --data-dir data/METR-LA --model gru --run-name gru
```

## Important research-integrity notes

- This code is a starter implementation, not evidence that the proposed method is novel or superior.
- Do a literature review before finalizing the claimed novelty; dynamic GNN traffic models and retrieval methods already exist.
- Do not copy results from this repository into a paper. Replace every result in the abstract and manuscript with the measurements from your own completed experiments.
- Do not submit the same manuscript to more than one venue at once.

## Suggested paper tables

- **Table 1:** Dataset properties and split dates.
- **Table 2:** MAE/RMSE/MAPE at 15, 30, and 60-minute horizons.
- **Table 3:** Latency, throughput, and peak memory.
- **Table 4:** Retrieval, dynamic-graph, and `k` ablations.
- **Figure 1:** Architecture diagram.
- **Figure 2:** Accuracy versus latency trade-off.
- **Figure 3:** A congestion-event case study with retrieved historical periods.
