"""Replay successful C12 wrist decisions with real snapshot IK and Blender, without an API or robot."""
import argparse
import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from pydantic_ai.messages import ModelResponse, ToolCallPart

from stretch_benchmark.blender_workspace import BlenderSession, SnapshotRobot, find_blender
from stretch_benchmark.dual_agent import outer_profile, request
from stretch_benchmark.wrist_search import WristPlanner, INNER


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def calls(log):
    return [ToolCallPart(p["tool_name"], p["args"]) for p in load(log)["response"]["parts"]
            if p.get("tool_name")]


async def replay(run, work, blender):
    """Use the observed cloud and recorded tool calls, never the simulated ground truth."""
    folder = run / "blender/round_002"
    requests = sorted((run / "blender/vlm_io").glob("*/*/request.json"))
    parts = load(requests[0])["messages"][0]["parts"]
    # The rendering policy changed since the original two-preview recordings.
    def unchanged_prompt(prompt):
        prefix, rest = prompt.split("Compare alternatives in one batch.")
        return prefix, rest.split("Use inspect(candidate=...)")[1]
    assert unchanged_prompt(parts[0]["content"]) == unchanged_prompt(INNER)
    def field(name):
        return json.loads(next(x[len(name):] for x in parts[1]["content"] if isinstance(x, str) and x.startswith(name)))
    state = field("Start ")
    brief = field("Operator brief ")
    original = load(folder / "j001_current/analysis.json")
    state["gripper_pose_map"] = original["end_pose"]
    state["joint_angles"]["gripper_rad"] = original["free_gripper_rad"]
    # As in episode.py, only the robot mount calibration is read at reset.
    import mujoco
    from stretch_benchmark.robot import BenchmarkRobot
    from stretch_benchmark.kinematics import arm_geometry
    from stretch_benchmark.world import build
    model = mujoco.MjModel.from_xml_string(build(load(run / "task.json")))
    mounts = arm_geometry(model, BenchmarkRobot(model).data)
    robot = SnapshotRobot(state, mounts)
    work.mkdir()
    profile = outer_profile(wrist_search=True)
    with patch("stretch_benchmark.dual_agent.RecordingModel", return_value=object()):
        planner = WristPlanner(None, work, robot, blender, profile)
    planner.human_task = field("Task constraints and human updates ")
    planner.map_file.parent.mkdir()
    name = brief["target"]
    with np.load(folder / "j001_current/geometry.npz") as z:
        assert not len(z["other"])
        np.savez(planner.map_file, geometry_points=z["scene"], geometry_rgb=z["scene_rgb"],
                 semantic_points=z["target"], semantic_rgb=z["target_rgb"],
                 semantic_labels=np.repeat(name, len(z["target"])), used_names=[name],
                 semantic_voxel_sizes_m=[original["voxel_m"]])
    current = dict(text=state, images=dict(head_rgb=b"head", wrist_rgb=b"wrist"))
    replies = iter([calls(p.with_name("response.json")) for p in requests])

    async def ask(messages, *, tools, model=None):
        selected = next(replies) if model else [ToolCallPart("control_wrist", brief)]
        assert all(c.tool_name in tools for c in selected)
        return ModelResponse(parts=selected), selected

    async def refresh(target):
        current["remeasurement"] = dict(target=target, verified=True)

    async def no_predictor(*args):
        # Optional GraspGen-X timed out in the recorded 14:21 trial.
        raise asyncio.TimeoutError

    planner.generate_grasps = no_predictor
    try:
        _, actions = await planner.plan(ask, request(profile.system_prompt, ["Replay"]), current, 2, refresh=refresh)
        assert len(actions) == 1, planner.notice
        expected = next(json.loads(line)["arguments"] for line in (run / "calls.jsonl").read_text().splitlines()
                        if json.loads(line)["tool"] == "move_gripper")
        assert actions[0].tool_name == "move_gripper" and actions[0].args_as_dict() == expected
        source = next(folder.glob("*batch.json"))
        before, after = load(source), load(planner.folder / source.name)
        assert len(before) == len(after)
        feasible = [row for row in after if "rejected" not in row]
        rendered = [row["preview_id"] for row in feasible if "preview_id" in row]
        assert len(set(rendered)) == len(rendered) == min(4, len(feasible))
        assert planner.review["preview_id"] in rendered
        for ident in rendered:
            assert (planner.folder / ident / "views.png").stat().st_size > 0
        print("Rendered", rendered)
        for old, new in zip(before, after, strict=True):
            for key in ("candidate", "parameters", "action", "observed_patches", "pad_closures"):
                assert old.get(key) == new.get(key), (key, old.get(key), new.get(key))
        print("PASS", run.name, len(after), "trials, selected", planner.review["preview_id"])
    finally:
        await planner.close()


async def main(root):
    with TemporaryDirectory(dir=Path.cwd()) as tmp:
        work = Path(tmp)
        blender = BlenderSession(find_blender(), work)
        try:
            for stamp in ("141614", "142159", "142708"):
                run = next(root.glob(f"C12-01-20261216-{stamp}-*"))
                await replay(run, work / stamp, blender)
        finally:
            blender.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    asyncio.run(main(parser.parse_args().runs))
