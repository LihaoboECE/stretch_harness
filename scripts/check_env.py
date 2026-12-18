"""Read-only local checks. Source stretch_benchmark/env.sh before running."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

from stretch_benchmark.world import ASSETS, HERE, STRETCH, catalogue


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kitchen", action="store_true", help="Check RoboCasa kitchen files too")
    parser.add_argument("--run", action="store_true", help="Check the GPU, panel and SAM3 imports")
    parser.add_argument("--grasp", action="store_true", help="Also check optional GraspGenX resources")
    args = parser.parse_args()
    resources = Path(os.environ["STRETCH_RESOURCES"])
    ai = resources / "stretch_ai/src/stretch"
    models = STRETCH / "stretch_mujoco/models"
    print("Python:", sys.executable)
    print("Tasks:", len(catalogue()))
    errors = []

    def check(label, ok, hint):
        print("OK " if ok else "!! ", label, "-", hint)
        if not ok:
            errors.append(label)

    def file(path):
        check(path.name, path.is_file() and path.stat().st_size > 0, path)

    file(models / "stretch.xml")
    check("robot meshes", (models / "assets").is_dir(), models / "assets")
    for relative, symbol in (("motion/constants.py", "GRIPPER_CLOSE_RATE_RAD_S"),
                             ("mapping/voxel/voxel_dynamem.py", "self.unpadded_obstacles")):
        path = ai / relative
        check(symbol, path.is_file() and symbol in path.read_text(encoding="utf8"),
              f"{path} (patches/stretch-ai.patch)")
    if args.kitchen:
        import xml.etree.ElementTree as ET
        paths = {ASSETS / el.get("file") for xml in (HERE / "objects").glob("*.xml")
                 for el in ET.parse(xml).findall("asset/*[@file]")}
        for name in ("fridges/modern", "toasters/vintage"):
            xml = ASSETS / "fixtures" / name / "model.xml"
            file(xml)
            if xml.is_file():
                paths.update(xml.parent / el.get("file") for el in ET.parse(xml).findall("asset/*[@file]"))
        missing = sorted(p for p in paths if not p.is_file())
        check("RoboCasa", bool(paths) and not missing,
              f"{len(missing)}/{len(paths)} missing under {ASSETS}")
        for path in missing[:3]:
            print("   ", path)
    if args.run:
        file(Path(os.getenv("ROBOT_URDF_DIR") or ai / "config/urdf") / "stretch.urdf")
        if os.getenv("SAM3_DIR"):
            file(Path(os.environ["SAM3_DIR"]) / "sam3.pt")
        else:
            check("SAM3_DIR", False, "Set SAM3_DIR in gpu.env")
        configured = os.getenv("BLENDER_BIN")
        blender = shutil.which(configured) if configured else (
            shutil.which("blender") or shutil.which("/mnt/d/blender/blender.exe"))
        check("Blender", bool(blender), blender or "Set BLENDER_BIN")
    try:
        import mujoco
        if args.run:
            import stretch_benchmark.episode
            import stretch3_harness.mapping
            import stretch3_harness.capture
            from sam3.model_builder import build_sam3_image_model
            from sam3.model.sam3_image_processor import Sam3Processor
            from rpent.planner.base import build_api_model
            from pydantic_ai.models.anthropic import AnthropicModel
            from pydantic_ai.models.openai import OpenAIChatModel
            import torch
            check("CUDA", torch.cuda.is_available(), torch.__version__)
        from stretch_benchmark.robot import BenchmarkRobot
        check("MuJoCo / Stretch imports", True, mujoco.__version__)
    except Exception as exc:
        check("main environment", False, f"{type(exc).__name__}: {exc}")
    if args.grasp:
        runtime = resources / "graspgenx_sim"
        weights = Path(os.getenv("GRASPGENX_WEIGHTS") or runtime / "weights/release")
        file(resources / "GraspGenX/graspgenx/grasp_server.py")
        for part in ("gen", "dis"):
            file(weights / part / "config.yaml")
            check(part, any((weights / part).glob("*.pth")), weights / part)
        python = os.getenv("GRASPGENX_PYTHON") or str(Path.home() / "anaconda3/envs/Evo1/bin/python")
        if shutil.which(python):
            result = subprocess.run([python, "-c",
                "import torch, diffusers, trimesh, omegaconf, addict; "
                "raise SystemExit(0 if torch.cuda.is_available() else 1)"],
                env=dict(os.environ, PYTHONPATH=str(runtime / ".model_deps")))
            check("GraspGenX imports / CUDA", result.returncode == 0, python)
        else:
            check("GRASPGENX_PYTHON", False, python)
    if errors:
        raise SystemExit("See docs/INSTALL.md. Failed: " + ", ".join(errors))


if __name__ == "__main__":
    main()
