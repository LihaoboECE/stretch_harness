"""Offline model process. All coordinates and lengths are in metres."""

import argparse
import json
import os
from pathlib import Path
import random
import sys

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--samples", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--planner", choices=("graspmoe", "diffusion"), default="graspmoe")
    args = parser.parse_args()
    repo = Path(os.environ["STRETCH_RESOURCES"]) / "GraspGenX"
    weights = args.weights.resolve(strict=True)
    # The upstream import hook otherwise downloads assets into the checkout.
    os.environ["GRASPGENX_CHECKPOINT_DIR"] = str(weights.parent)
    os.environ["GRASPGENX_GRIPPER_CFG_DIR"] = str(repo / "assets")
    sys.path.insert(0, str(repo))
    import torch
    from graspgenx.grasp_server import GraspGenXSampler
    from graspgenx.samplers import run_planner_on_object
    from graspgenx.utils.checkpoint_io import load_model_cfg

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    cfg = load_model_cfg(weights / "gen", weights / "dis")
    calibration = args.episode if args.serve else args.episode / "sg3.json"
    params = json.loads(calibration.read_text())
    sampler = GraspGenXSampler.from_sweep_volume(cfg, params)
    def infer(episode):
        # Preserve per-query reproducibility even after previous requests.
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        with np.load(episode / "observation.npz") as capture:
            points = capture["target_xyz_map"]
        with torch.inference_mode():
            poses, scores, branches, _ = run_planner_on_object(
                points, sampler, planner=args.planner, num_grasps=args.samples,
                moe_obb_density="dense-topandside"
            )
        order = np.argsort(-scores, kind="stable")
        np.savez_compressed(episode / "candidates.npz", poses=poses[order],
                            scores=scores[order], branches=np.asarray(branches)[order])


    if not args.serve:
        return infer(args.episode)
    for line in sys.stdin:
        try:
            infer(Path(json.loads(line)["directory"]))
            result = {}
        except Exception as exc:
            result = {"error": str(exc)}
        print("@@RESULT " + json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
