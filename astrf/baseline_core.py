"""Archived baseline computations and training loop; see baseline_source.json."""

from __future__ import annotations

import argparse, csv, hashlib, json, math, random, sys, time

from dataclasses import asdict, dataclass

from pathlib import Path

import numpy as np

import torch

from torch import nn

from .edsr import EDSRBaselineRIS, channel_layout, back_to_contract

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()

def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)

def load_existing_lpan(repo: Path) -> nn.Module:
    if not (repo / "lpan" / "models.py").is_file():
        raise FileNotFoundError(f"Missing existing LPAN implementation in {repo}")
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from lpan.models import build_model
    model = build_model("lpan_progressive", domain="mobility")
    if model.protocol_metadata().get("source_fidelity") != "LPAN architecture with mobility channel adaptation":
        raise RuntimeError("LPAN model identity changed; inspect repository before running")
    return model

def lpan_batch(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    value = {key: tensor.to(device, non_blocking=True) for key, tensor in batch.items()}
    value["complex_layout_id"] = torch.zeros(
        value["obs_h"].shape[0], dtype=torch.long, device=device
    )
    if tuple(value["obs_time_index"][0].tolist()) != (0, 3):
        raise ValueError("LPAN requires canonical observed times q0/q3")
    return value

def model_output(model: nn.Module, method: str, x: torch.Tensor,
                 batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, ...]:
    if method == "lpan":
        output = model.forward_multiscale(batch)
    else:
        output = model(x)
    if method == "edsr":
        if not isinstance(output, torch.Tensor):
            raise ValueError("EDSR must return one tensor")
        return (output,)
    if not isinstance(output, (tuple, list)) or len(output) != 3:
        raise ValueError("Existing LPAN must return HR_2, HR_4, HR_8")
    return tuple(output)

def training_loss(method: str, output: tuple[torch.Tensor, ...], target: torch.Tensor,
                  batch: dict[str, torch.Tensor] | None = None) -> torch.Tensor:
    if method == "edsr":
        pred = output[-1].float()
        value = (pred - target).square().flatten(1).sum(1) / target.square().flatten(1).sum(1).clamp_min(1e-12)
        return value.mean() + 0.05 * torch.sqrt((pred - target).square() + 1e-5).mean()
    if batch is None:
        raise ValueError("LPAN loss requires canonical batch")
    from lpan.objectives import progressive_charbonnier_loss
    loss, _ = progressive_charbonnier_loss(output, batch)
    return loss

def evaluate(model: nn.Module, method: str, loader: object, device: torch.device) -> dict[str, object]:
    from prist_ris.metrics import PerQueryMetricAccumulator

    model.eval()
    acc = PerQueryMetricAccumulator(tuple(range(6)))
    with torch.inference_mode():
        for batch in loader:
            if method == "lpan":
                adapted = lpan_batch(batch, device)
                output = model_output(model, method, torch.empty(0), adapted)[-1]
                acc.update(output.float(), adapted["target_h"].float())
            else:
                x, target = channel_layout(batch, device)
                output = model_output(model, method, x, batch)[-1]
                acc.update(back_to_contract(output.float()), back_to_contract(target.float()))
    return acc.compute()

@dataclass(frozen=True)
class Case:
    method: str
    fraction: float
    seed: int
    manifest: str
    manifest_sha256: str
    indices_sha256: str
    train_count: int

    @property
    def name(self) -> str:
        return f"{self.method}_f{int(round(self.fraction * 100)):03d}_s{self.seed}"

def get_indices(path: Path, seed: int, fraction: float) -> list[int]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if int(payload.get("seed", -1)) != seed or payload.get("test_split_used") not in (None, False):
        raise ValueError(f"Seed/TEST mismatch in {path}")
    fractions = payload["fractions"]
    entry = fractions[f"{fraction:.2f}"]
    if isinstance(entry, dict):
        entry = entry["indices"]
    selected = [int(i) for i in entry]
    if len(selected) != round(20000 * fraction) or len(set(selected)) != len(selected) or any(i < 0 or i >= 20000 for i in selected):
        raise ValueError(f"Invalid TRAIN subset in {path} at {fraction:.2f}")
    return selected

def run_case(args: argparse.Namespace, case: Case, device: torch.device) -> None:
    from prist_ris.data import make_loader

    run_dir = args.output_root / "runs" / case.name
    run_dir.mkdir(parents=True, exist_ok=True)
    indices = get_indices(Path(case.manifest), case.seed, case.fraction)
    config = {**asdict(case), "epochs": args.epochs, "batch_size": args.batch_size,
              "lr": args.lr, "final_lr": args.final_lr, "source_hash": sha256(Path(__file__)),
              "lpan_repo_commit": args.lpan_commit if case.method == "lpan" else None,
              "lpan_model_sha256": sha256(args.lpan_repo / "lpan" / "models.py") if case.method == "lpan" else None,
              "lpan_objective_sha256": sha256(args.lpan_repo / "lpan" / "objectives.py") if case.method == "lpan" else None,
              "data_root": str(args.data_root), "source_root": str(args.source_root),
              "weight_decay": args.weight_decay, "grad_clip": args.grad_clip,
              "amp": args.amp if case.method == "edsr" else False,
              "early_stopping": args.early_stopping, "min_epochs": args.min_epochs,
              "patience": args.patience, "validation_batch_size": args.validation_batch_size,
              "workers": args.workers,
              "loss": "existing_lpan_progressive_charbonnier_fp32" if case.method == "lpan" else "sample_nmse_plus_0.05_charbonnier",
              "metric": "mean_per_sample_linear_nmse_then_10log10", "split": "validation"}
    config_path = run_dir / "config.json"
    if config_path.is_file() and json.loads(config_path.read_text()) != config:
        raise RuntimeError(f"Existing run configuration changed: {run_dir}")
    write_json(config_path, config)
    result_path = run_dir / "final_result.json"
    if result_path.is_file():
        if not (run_dir / "best_checkpoint.pth").is_file():
            raise RuntimeError(f"Completed run has no best checkpoint: {run_dir}")
        print(f"SKIP_COMPLETE {case.name}", flush=True)
        return
    torch.manual_seed(case.seed)
    random.seed(case.seed)
    np.random.seed(case.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(case.seed)
    model = (EDSRBaselineRIS() if case.method == "edsr" else load_existing_lpan(args.lpan_repo)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.999),
                                  weight_decay=args.weight_decay)
    use_amp = device.type == "cuda" and args.amp and case.method == "edsr"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    train = make_loader(args.data_root, "mobility", "train", batch_size=args.batch_size,
                        workers=args.workers, seed=case.seed, indices=indices, shuffle=True)
    val = make_loader(args.data_root, "mobility", "validation", batch_size=args.validation_batch_size,
                      workers=args.workers, seed=case.seed, shuffle=False)
    last = run_dir / "last_checkpoint.pth"
    start_epoch, best_linear, best_epoch = 0, float("inf"), 0
    stale_epochs = 0
    elapsed = 0.0
    if last.is_file():
        state = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        start_epoch = int(state["epoch"])
        best_linear, best_epoch = float(state["best_linear"]), int(state["best_epoch"])
        stale_epochs = int(state["stale_epochs"])
        elapsed = float(state["elapsed"])
        torch.set_rng_state(state["rng_cpu"])
        train.generator.set_state(state["rng_loader"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["rng_cuda"], device=device)
        print(f"RESUME {case.name} epoch={start_epoch}", flush=True)
    history_path = run_dir / "history.csv"
    if not history_path.exists():
        with history_path.open("w", newline="") as handle:
            csv.writer(handle).writerow(["epoch", "train_loss", "validation_nmse_linear", "validation_nmse_db", "lr", "elapsed_seconds"])
    print(f"START {case.name} train={len(indices)} params={sum(p.numel() for p in model.parameters())}", flush=True)
    completed_epoch = start_epoch
    already_stopped = (args.early_stopping and start_epoch > args.min_epochs
                       and stale_epochs >= args.patience)
    final_epoch = start_epoch if already_stopped else args.epochs
    for epoch in range(start_epoch + 1, final_epoch + 1):
        tick = time.monotonic()
        lr = args.final_lr + 0.5 * (args.lr - args.final_lr) * (1 + math.cos(math.pi * (epoch - 1) / args.epochs))
        for group in optimizer.param_groups:
            group["lr"] = lr
        model.train()
        total_loss = 0.0
        count = 0
        for batch in train:
            if case.method == "lpan":
                adapted = lpan_batch(batch, device)
                x, target = torch.empty(0), torch.empty(0)
                batch_count = len(adapted["obs_h"])
            else:
                x, target = channel_layout(batch, device)
                adapted = batch
                batch_count = len(x)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                output = model_output(model, case.method, x, adapted)
                loss = training_loss(case.method, output, target, adapted)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss in {case.name} epoch={epoch}")
            scaler.scale(loss).backward()
            if args.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.detach()) * batch_count
            count += batch_count
        diagnostics = evaluate(model, case.method, val, device)
        overall = diagnostics["overall"]
        linear = float(overall["nmse_linear"])
        elapsed += time.monotonic() - tick
        improved = linear < best_linear
        if improved:
            best_linear, best_epoch = linear, epoch
            stale_epochs = 0
            torch.save({"model": model.state_dict(), "epoch": epoch, "validation": diagnostics},
                       run_dir / "best_checkpoint.tmp")
            (run_dir / "best_checkpoint.tmp").replace(run_dir / "best_checkpoint.pth")
            write_json(run_dir / "best_validation.json", diagnostics)
        elif epoch > args.min_epochs:
            stale_epochs += 1
        else:
            stale_epochs = 0
        with history_path.open("a", newline="") as handle:
            csv.writer(handle).writerow([epoch, total_loss / count, linear, overall["nmse_db"], lr, elapsed])
        state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "scaler": scaler.state_dict(), "epoch": epoch, "best_linear": best_linear,
                 "best_epoch": best_epoch, "stale_epochs": stale_epochs, "elapsed": elapsed,
                 "rng_cpu": torch.get_rng_state(),
                 "rng_loader": train.generator.get_state(),
                 "rng_cuda": torch.cuda.get_rng_state(device=device) if device.type == "cuda" else None}
        torch.save(state, run_dir / "last_checkpoint.tmp")
        (run_dir / "last_checkpoint.tmp").replace(last)
        completed_epoch = epoch
        print(f"EPOCH {case.name} {epoch}/{args.epochs} loss={total_loss/count:.6f} val={overall['nmse_db']:.6f} best={10*math.log10(best_linear):.6f}", flush=True)
        if args.early_stopping and epoch > args.min_epochs and stale_epochs >= args.patience:
            print(f"EARLY_STOP {case.name} epoch={epoch} stale={stale_epochs}", flush=True)
            break
    best = json.loads((run_dir / "best_validation.json").read_text())
    write_json(result_path, {"status": "complete", "case": asdict(case), "best_epoch": best_epoch,
                             "epochs_completed": completed_epoch, "wall_clock_seconds": elapsed,
                             "parameters": sum(p.numel() for p in model.parameters()),
                             "best_validation_nmse_linear": best_linear,
                             "best_validation_nmse_db": 10 * math.log10(best_linear),
                             "best_validation": best, "test_split_used": False})
    print(f"RESULT {case.name} best={10*math.log10(best_linear):.6f} dB epoch={best_epoch}", flush=True)
