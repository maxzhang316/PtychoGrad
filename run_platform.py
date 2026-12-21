"""Prepare measurements, check gradients or run a PtychoGrad reconstruction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import yaml

from v8_common import VERSION, check_adam, check_archive, require_fresh, sha256


def load_config(path: str | Path) -> dict:
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"Configuration must be a YAML mapping: {path}")
    return config


def _resolve_path(value: str | Path, config_path: Path) -> Path:
    return (config_path.parent / Path(value).expanduser()).resolve()


# CLI name -> (field in reconstruction, default)
OPTIONS = {
    "epochs": ("iterations", 200),
    "batch_size": ("batch_size", 100),
    "modes": ("n_modes", 1),
    "probe_mode_init_power": ("probe_mode_init_power", 0.02),
    "probe_c10_a": ("probe_C10_angstrom", 0.0),
}


def resolve_options(config: dict, args: argparse.Namespace, config_path: Path) -> dict:
    """Resolve CLI overrides before saving the effective configuration."""
    recon, project = config["reconstruction"], config["project"]
    values = {}
    for name, (field, default) in OPTIONS.items():
        override = getattr(args, name)
        values[name] = recon[field] = override if override is not None else recon.get(field, default)
    values["seed"] = project["seed"] = args.seed if args.seed is not None else project.get("seed", 0)
    project["device"] = args.device or project.get("device", "auto")
    if project["device"] not in ("cpu", "cuda", "auto"):
        raise ValueError("project.device must be cpu, cuda or auto.")
    data, output = config["data"], config["output"]
    data["prepared_npz_path"] = str(_resolve_path(data["prepared_npz_path"], config_path))
    target = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else _resolve_path(output["reconstruction_dir"], config_path)
    )
    output["reconstruction_dir"] = str(target)
    check_adam(config)
    return values


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=f"PtychoGrad {VERSION} | 2D mixed-state electron ptychography")
    parser.add_argument("--version", action="version", version=VERSION)
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="Run finite-loss and gradient checks on small tensors")
    demo.add_argument("--config", help="Optional YAML with device settings (default CPU)")
    prepare = commands.add_parser("prepare", help="Convert raw measurements to a prepared NPZ")
    prepare.add_argument("--config", required=True, help="Raw-data YAML with source and scan settings")
    run = commands.add_parser("reconstruct", help="Fit object and probe with PtychoGrad")
    run.add_argument("--config", required=True, help="Path to the reconstruction YAML")
    run.add_argument("--show-settings", action="store_true", help="Print the run plan without loading data")
    run.add_argument("--device", choices=("cpu", "cuda", "auto"), help="Override project.device")
    run.add_argument("--output-dir", help="New or empty output directory")
    run.add_argument("--epochs", type=int, help="Number of complete passes through the input")
    run.add_argument("--batch-size", type=int, help="Patterns per mini-batch")
    run.add_argument("--modes", type=int, help="Number of probe modes")
    run.add_argument("--seed", type=int, help="Random seed")
    run.add_argument("--probe-mode-init-power", type=float, help="Secondary-mode initial power")
    run.add_argument("--probe-c10-a", type=float, help="Probe defocus in angstroms")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    config_path = Path(args.config).expanduser().resolve() if args.config else None
    digest = sha256(config_path) if config_path else None
    config = load_config(config_path) if config_path else {"project": {"device": "cpu"}}

    if args.command == "demo":
        from reconstruction import run_synthetic_demo

        run_synthetic_demo(config)
        return
    if args.command == "prepare":
        from experimental_data import prepare_experimental_data

        data = config["data"]
        for key in ("raw_path", "raw_mat_path", "source_path", "inspection_output_dir", "prepared_npz_path"):
            if data.get(key):
                data[key] = str(_resolve_path(data[key], config_path))
        result = prepare_experimental_data(config)
        print(f"PtychoGrad {VERSION} data preparation complete.", result)
        return

    params = resolve_options(config, args, config_path)
    plan = {
        "version": VERSION,
        "method": "adam",
        "device": config["project"]["device"],
        "parameters": params,
        "input": config["data"]["prepared_npz_path"],
        "output": config["output"]["reconstruction_dir"],
        "python": sys.executable,
        "config": str(config_path),
        "config_sha256": digest,
    }
    print(json.dumps(plan, indent=2), flush=True)
    if args.show_settings:
        return
    require_fresh(plan["output"])
    check_archive(plan["input"])
    from reconstruction import run_reconstruction

    launch = {
        "config": str(config_path),
        "config_sha256": digest,
        "argv": sys.argv if argv is None else list(argv),
    }
    result = run_reconstruction(config, launch=launch)
    print(f"PtychoGrad {VERSION} reconstruction complete.")
    for key, value in result.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
