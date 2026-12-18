import argparse
import json
from pathlib import Path

from .world import build, catalogue


def main():
    from .reference import plan
    tasks = catalogue()
    parser = argparse.ArgumentParser(description="Stretch benchmark")
    sub = parser.add_subparsers(dest="cmd", required=True)
    listing = sub.add_parser("list")
    listing.add_argument("--suite", choices=("all", "original", "curriculum"), default="all")
    sub.add_parser("check-order", help="Run the T41/T50 physical scoring regressions")
    sub.add_parser("check-curriculum", help="Run curriculum scoring and scene regressions without a VLM")
    for name in ("plan", "check", "run", "preview"):
        p = sub.add_parser(name)
        p.add_argument("task", choices=[*tasks, "all", "original", "curriculum"] if name in ("plan", "check") else tasks)
        p.add_argument("--split", choices=("fixed", "train", "test"), default="fixed")
        p.add_argument("--variant", type=int, choices=range(10), default=0)
        if name == "check":
            p.add_argument("--all-variants", action="store_true", help="Check all ten train/test positions")
        if name == "plan":
            p.add_argument("--out", type=Path)
        if name == "preview":
            p.add_argument("--out", type=Path, required=True, help="Save the external and initial head views to PNG")
        if name == "run":
            p.add_argument("--rounds", type=int, default=200)
            p.add_argument("--panel-port", type=int, default=18766)
            p.add_argument("--skydive", action="store_true",
                           help="Use the local browser as the operator. Keep delegated wrist planning.")
            p.add_argument("--viewer", action="store_true")
            p.add_argument("--no-startup-scan", action="store_true",
                           help="Initialize the map from one forward view without turning the base.")
    args = parser.parse_args()
    if args.cmd == "check-order":
        import unittest
        unittest.main(module="stretch_benchmark.test_order", argv=["check-order"])
        return
    if args.cmd == "check-curriculum":
        import unittest
        unittest.main(module="stretch_benchmark.test_curriculum", argv=["check-curriculum"])
        return
    if args.cmd == "list":
        for t in tasks.values():
            if args.suite == "all" or (("curriculum" in t) == (args.suite == "curriculum")):
                print(t["id"], t["instruction"])
        return
    if args.task in ("all", "original", "curriculum"):
        selection = [t for t in tasks.values() if args.task == "all" or
                     (("curriculum" in t) == (args.task == "curriculum"))]
    else:
        selection = [tasks[args.task]]
    if args.split != "fixed" or args.variant or getattr(args, "all_variants", False):
        if any("curriculum" not in t for t in selection):
            parser.error("split/variant options apply only to curriculum tasks")
        if args.split == "fixed":
            parser.error("variants require --split train or --split test")
        from .curriculum import materialize
        variants = range(10) if getattr(args, "all_variants", False) else [args.variant]
        selection = [materialize(t, args.split, v) for t in selection for v in variants]
    if args.cmd == "run":
        if args.rounds < 1:
            parser.error("rounds must be positive")
        if not 1 <= args.panel_port <= 65535:
            parser.error("panel-port must be between 1 and 65535")
        from .episode import run
        run(selection[0], args.rounds, args.panel_port, args.viewer,
            startup_scan=not args.no_startup_scan, skydive=args.skydive)
        return
    if args.cmd == "preview":
        if "curriculum" not in selection[0]:
            parser.error("preview currently supports curriculum tasks")
        import mujoco
        from PIL import Image
        from .curriculum import HEAD_PAN
        from .robot import BenchmarkRobot
        model = mujoco.MjModel.from_xml_string(build(selection[0]))
        robot = BenchmarkRobot(model)
        robot.set_joint("head_pan", HEAD_PAN)
        robot.set_joint("head_tilt", -.6)
        robot.advance(round(4/model.opt.timestep))
        canvas = Image.new("RGB", (1280, 480))
        with mujoco.Renderer(model, height=480, width=640) as renderer:
            for i, camera in enumerate(("training_view", "d435i_camera_rgb")):
                renderer.update_scene(robot.data, camera=camera)
                frame = Image.fromarray(renderer.render())
                if i == 1:
                    frame = frame.transpose(Image.Transpose.ROTATE_270)
                    frame.thumbnail((640, 480))
                canvas.paste(frame, (i*640+(640-frame.width)//2, (480-frame.height)//2))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(args.out)
        print(args.out)
        return
    if args.cmd == "check":
        import mujoco
        from .robot import BenchmarkRobot
        from .judge import create_judge
        failures = []
        for t in selection:
            try:
                model = mujoco.MjModel.from_xml_string(build(t))
                robot = BenchmarkRobot(model)
                judge = create_judge(t, model, robot.data)
                for _ in range(25):
                    if getattr(judge, "per_physics_step", False):
                        robot.advance(round(.02/model.opt.timestep), observer=judge.sample)
                    else:
                        robot.advance(round(.02/model.opt.timestep))
                        judge.sample(robot.data)
                if judge.started or judge.damaged or judge.done:
                    raise ValueError(f"non-idle reset: {judge.events}")
                if getattr(judge, "violations", set()):
                    raise ValueError(f"idle constraint violations: {judge.events}")
                print(t["id"], t.get("curriculum", {}).get("split", ""),
                      t.get("curriculum", {}).get("variant", ""), "OK", flush=True)
            except Exception as exc:
                failures.append(f"{t['id']}: {exc}")
                print(failures[-1], flush=True)
        if failures:
            raise SystemExit("\n".join(failures))
        return
    plans = [plan(t) for t in selection]
    result = json.dumps(plans if args.task in ("all", "original", "curriculum") else plans[0], ensure_ascii=False, indent=2)
    if args.out:
        args.out.write_text(result+"\n", encoding="utf8")
    else:
        print(result)


if __name__ == "__main__":
    main()
