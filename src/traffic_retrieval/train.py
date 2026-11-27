"""Train and evaluate a retrieval-augmented traffic forecasting model."""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import psutil
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .data import load_traffic_data, make_splits, normalized_adjacency
from .metrics import traffic_metrics
from .model import GRUBaseline, RetrievalAugmentedDynamicGNN
from .retrieval import FaissHistoricalRetriever


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--history", type=int, default=12)
    parser.add_argument("--horizon", type=int, default=12)
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--model", choices=["rag_dgnn", "gru"], default="rag_dgnn")
    parser.add_argument("--disable-retrieval", action="store_true")
    parser.add_argument("--disable-dynamic-graph", action="store_true")
    parser.add_argument("--run-name", default=None)
    return parser.parse_args()


def dataset_arrays(dataset) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Materialize train windows once to construct the immutable retrieval index."""
    x, y, times = [], [], []
    for item in dataset:
        x.append(item["x"].numpy())
        y.append(item["y"].numpy())
        times.append(item["time"].item())
    return np.stack(x), np.stack(y), np.asarray(times)


@torch.no_grad()
def evaluate(model, loader, retriever, device, scaler) -> tuple[dict[str, float], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    predictions, targets, histories, times = [], [], [], []
    retrieval_elapsed, model_elapsed, examples = 0.0, 0.0, 0
    for batch in loader:
        x = batch["x"].to(device)
        if retriever is not None:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            started = time.perf_counter()
            retrieved, scores = retriever.query(batch["x"], batch["time"])
            retrieved, scores = retrieved.to(device), scores.to(device)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            retrieval_elapsed += time.perf_counter() - started
        else:
            retrieved = scores = None
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        pred = model(x, retrieved, scores)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        model_elapsed += time.perf_counter() - started
        examples += x.size(0)
        predictions.append(pred.cpu().numpy())
        targets.append(batch["y"].numpy())
        histories.append(batch["x"][..., 0].numpy())
        times.append(batch["time"].numpy())
    prediction = scaler.inverse_target(np.concatenate(predictions))
    target = scaler.inverse_target(np.concatenate(targets))
    history_speed = scaler.inverse_target(np.concatenate(histories))
    metrics = traffic_metrics(prediction, target)
    total_elapsed = retrieval_elapsed + model_elapsed
    metrics["latency_ms_per_example"] = 1000 * total_elapsed / examples
    metrics["retrieval_ms_per_example"] = 1000 * retrieval_elapsed / examples
    metrics["model_forward_ms_per_example"] = 1000 * model_elapsed / examples
    metrics["throughput_examples_per_second"] = examples / total_elapsed
    metrics["process_rss_mb"] = psutil.Process().memory_info().rss / (1024**2)
    if device.type == "cuda":
        metrics["peak_gpu_memory_mb"] = torch.cuda.max_memory_allocated(device) / (1024**2)
    return metrics, prediction, target, history_speed, np.concatenate(times)


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")

    raw_data, raw_adjacency = load_traffic_data(args.data_dir)
    train_set, val_set, test_set, scaler = make_splits(raw_data, args.history, args.horizon)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False)

    retriever = None
    if not args.disable_retrieval and args.model == "rag_dgnn":
        train_x, train_y, train_times = dataset_arrays(train_set)
        retriever = FaissHistoricalRetriever(k=args.k).fit(train_x, train_y, train_times)

    adjacency = torch.from_numpy(normalized_adjacency(raw_adjacency)).to(device)
    if args.model == "gru":
        model = GRUBaseline(raw_data.shape[-1], args.horizon, args.hidden_dim).to(device)
    else:
        model = RetrievalAugmentedDynamicGNN(
            num_nodes=raw_data.shape[1], input_dim=raw_data.shape[-1], horizon=args.horizon,
            base_adjacency=adjacency, hidden_dim=args.hidden_dim,
            use_retrieval=not args.disable_retrieval,
            use_dynamic_graph=not args.disable_dynamic_graph,
        ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    loss_function = nn.HuberLoss()
    best_state, best_val = None, float("inf")

    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for batch in tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs}", leave=False):
            x, y = batch["x"].to(device), batch["y"].to(device)
            if retriever is not None:
                retrieved, scores = retriever.query(batch["x"], batch["time"])
                retrieved, scores = retrieved.to(device), scores.to(device)
            else:
                retrieved = scores = None
            optimizer.zero_grad(set_to_none=True)
            loss = loss_function(model(x, retrieved, scores), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            losses.append(float(loss.item()))
        val_metrics, _, _, _, _ = evaluate(model, val_loader, retriever, device, scaler)
        print(f"epoch={epoch} train_loss={np.mean(losses):.5f} val_mae={val_metrics['mae']:.5f}")
        if val_metrics["mae"] < best_val:
            best_val = val_metrics["mae"]
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    test_metrics, prediction, target, history_speed, test_times = evaluate(model, test_loader, retriever, device, scaler)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = args.run_name or timestamp
    output_dir = Path("runs") / run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    train_end = int(raw_data.shape[0] * 0.7)
    metadata = {
        "arguments": vars(args),
        "best_validation_mae": best_val,
        "congestion_threshold_speed": float(np.quantile(raw_data[:train_end, :, 0], 0.25)),
        "test": test_metrics,
    }
    (output_dir / "metrics.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    np.savez_compressed(
        output_dir / "predictions.npz",
        prediction=prediction,
        target=target,
        history_speed=history_speed,
        time_index=test_times,
    )
    torch.save(model.state_dict(), output_dir / "model.pt")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
