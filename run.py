from __future__ import annotations

import argparse

from core.config import get_config
from core.util import sanitize_output_tag


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser("3D Pennes FDM/PINN/PINNMamba/PPIM runner")
    parser.add_argument("--model", required=True, choices=["FDM", "PINN", "PINNMamba", "PPIM"])
    parser.add_argument("--time", type=int, required=True, help="Final simulation time in seconds")
    parser.add_argument("--num_iters", type=int, default=None)
    parser.add_argument("--output_tag", type=str, default=None)
    return parser


def build_config(args: argparse.Namespace) -> dict:
    config = get_config(time_s=args.time)
    config["model_name"] = args.model
    if args.num_iters is not None:
        config["num_iters"] = int(args.num_iters)
    if args.output_tag is not None:
        output_tag = sanitize_output_tag(args.output_tag)
        config["output_tag"] = output_tag
    return config


def main() -> None:
    args = build_parser().parse_args()
    config = build_config(args)

    if args.model == "FDM":
        from reference.FDM import run_fdm_experiment

        run_fdm_experiment(config=config, model_name="FDM")
        return

    from core.train import run_experiment

    run_experiment(model_name=args.model, config=config)


if __name__ == "__main__":
    main()
