"""C12 planner boundary tests with no external service, robot or renderer."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, Mock, patch

import numpy as np
from pydantic_ai.messages import ModelResponse, ToolCallPart

from stretch3_harness.loop import VlmLoop
from stretch_benchmark.blender_workspace import diverse_previews, motion_trace
from stretch_benchmark.dual_agent import outer_profile
from stretch_benchmark.path_search import expand
from stretch_benchmark.wrist_search import WristPlanner


def call(tool, **args):
    return ModelResponse(parts=[ToolCallPart(tool, args)])


BRIEF = dict(goal="Pick up", target="sponge", evidence="Mapped top and sides")
PREVIEW = call("preview_move", waypoints=[dict(z=.8)], search=[
    dict(waypoints=[1], field="z", values=[.8, .81, .82])])


def choose(ident="j001_01_3", scope="progress", tool="run_segment"):
    return call(tool, preview_id=ident, reason="Clear", scope=scope, verify="Look at the sponge")


class WristTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.outer, self.inner = [Mock(system="test", model_name="test", request=AsyncMock()) for _ in range(2)]
        profile = outer_profile(wrist_search=True)
        with patch("stretch_benchmark.dual_agent.RecordingModel", return_value=self.inner), \
                patch("stretch_benchmark.dual_agent.robot_model"):
            self.planner = WristPlanner(None, self.root, Mock(), None, profile)
        self.addAsyncCleanup(self.planner.close)
        for name in ("wrist_search.SnapshotRobot", "dual_agent.check_start"):
            p = patch("stretch_benchmark." + name)
            p.start()
            self.addCleanup(p.stop)
        self.planner.map_file.parent.mkdir()
        np.savez(self.planner.map_file, semantic_labels=["sponge"], semantic_points=[[.1, 0., .8]],
                 geometry_points=[[.1, 0., .7]])
        self.work = Mock()
        self.work.current.return_value = (dict(target_points=1), b"initial")
        self.work.trial.return_value = dict(pads={})
        self.planner.workspace = Mock(return_value=self.work)

        def batch(prefix, actions, **kwargs):
            data = [dict(candidate=f"{prefix}_{i}", action=a, pads={}, min_gap_m=.02, travel_m=.1) for i, a in enumerate(actions, 1)]
            indices = diverse_previews([[a["arguments"]["waypoints"][0]["z"]] for a in actions])
            for i in indices:
                data[i]["preview_id"] = data[i]["candidate"]
            return data, {data[i]["candidate"]: (data[i], b"render") for i in indices}

        self.work.batch.side_effect = batch
        self.ok = iter([True, True, False])
        self.measurements = []

        def snapshot(target=None):
            state = dict(gripper_pose_map=dict(x=.1, y=0., z=.8, roll=0., pitch=0., yaw=0.),
                         base_pose=[0., 0., 0.], joint_angles=dict(gripper_rad=.12), measured_open_fraction=.5)
            frame = dict(text=state, images=dict(head_rgb=b"head", wrist_rgb=b"wrist"))
            if target is not None:
                self.measurements.append(target)
                frame["remeasurement"] = dict(target=target, verified=next(self.ok, False))
            return frame

        self.execute = Mock(return_value=dict(text=dict(target_reached=True, completed_waypoints=1), images=[]))
        self.loop = VlmLoop(self.outer, snapshot, None, execute=self.execute, profile=profile, planner=self.planner)
        self.outer.request.side_effect = [call("control_wrist", **BRIEF), call("birdseye")]
        self.inner.request.side_effect = [PREVIEW, choose()]

    async def test_after_lift_unverified_target_returns_to_owner(self):
        await self.loop.step(["Lift the sponge"])
        self.execute.assert_called_once_with("move_gripper", dict(waypoints=[dict(z=.82)], command_head=False))
        self.assertEqual(self.measurements, ["sponge", "sponge"])
        self.assertTrue(self.planner.job.authorized)
        await self.loop.step([])
        self.assertEqual(self.measurements, ["sponge"] * 3)
        self.assertEqual(self.execute.call_args.args[0], "birdseye")
        self.assertEqual(self.inner.request.await_count, 2)
        self.assertIsNone(self.planner.job)

    async def test_unconfirmed_before_dispatch_prevents_motion(self):
        self.ok = iter([True, False])
        await self.loop.step(["Lift"])
        self.execute.assert_not_called()
        self.assertIsNone(self.planner.job)

    async def test_virtual_plan_cannot_run_segment(self):
        self.outer.request.side_effect = [call("plan_wrist_path", **BRIEF), call("execute_wrist_path", job=1)]
        self.inner.request.side_effect = [PREVIEW, choose(), choose(scope="complete", tool="propose")]
        await self.loop.step(["Plan and lift"])
        self.assertEqual(self.inner.request.await_count, 3)
        self.execute.assert_called_once_with("move_gripper", dict(waypoints=[dict(z=.82)]))
        self.assertEqual(self.measurements, ["sponge"])

    async def test_refresh_invalidates_render_ids(self):
        self.ok = iter([True, True, True])
        self.inner.request.side_effect = [PREVIEW, call("refresh_wrist", reason="New depth"),
                                          PREVIEW, choose(), choose("j002_01_3", "complete")]
        await self.loop.step(["Lift"])
        self.assertEqual(self.inner.request.await_count, 5)
        self.assertEqual(self.loop.tool_history[0]["planner_review"]["preview_id"], "j002_01_3")
        self.execute.assert_called_once()

    async def test_unrendered_middle_id_is_not_dispatched(self):
        grid = call("preview_move", waypoints=[dict(z=.8)], search=[
            dict(waypoints=[1], field="z", values=[.80, .801, .83, .86, .89])])
        self.inner.request.side_effect = [grid, choose("j001_01_2"),
                                          call("report_limit", geometry="Uncertain", alternative="Look closer")]
        await self.loop.step(["Lift"])
        self.execute.assert_not_called()

    async def test_all_four_previews_reach_model(self):
        grid = call("preview_move", waypoints=[dict(z=.8)], search=[
            dict(waypoints=[1], field="z", values=[.80, .81, .82, .83])])
        self.inner.request.side_effect = [grid, choose("j001_01_2", "complete")]
        await self.loop.step(["Lift"])
        prompt = self.inner.request.await_args.args[0][0].parts[1].content
        ids = [item for item in prompt if isinstance(item, str) and item.startswith("j001_")]
        self.assertEqual(ids, [f"j001_01_{i}" for i in range(1, 5)])
        for ident in ids:
            self.assertEqual(prompt[prompt.index(ident) + 1].data, b"render")
        self.execute.assert_called_once_with("move_gripper", dict(waypoints=[dict(z=.81)], command_head=False))

    def test_linked_search_is_bounded(self):
        state = dict(gripper_pose_map=dict(x=.1))
        args = dict(waypoints=[dict(x=.3), dict(z=.5)])
        axes = [dict(field="x", waypoints=[1, 2], mode="offset", values=[0., .1])]
        with self.assertRaises(ValueError):
            expand(args, axes, state, 1)
        path, params = expand(args, axes, state, 2)[1]
        self.assertEqual(params, {"1.x": .4, "2.x": .4})
        self.assertEqual(path["waypoints"][1]["x"], .4)
        self.assertNotIn("x", args["waypoints"][1])


class RemeasureTests(unittest.TestCase):
    def setUp(self):
        from stretch3_harness.gpu import MapService
        self.service = MapService.__new__(MapService)
        self.service.round_frames = {"head": object(), "wrist": object()}
        self.service.round_panoramas = {}
        self.service.round_capture_ns = {"head": 1, "wrist": 2}
        self.service.viewer = None
        self.service.world = Mock(carry=None, unverified=set())
        self.service.world.semantic.centers = {"sponge": np.zeros(3)}

    @patch("stretch3_harness.scene_compare.repair_object")
    @patch("stretch3_harness.scene_compare.compare_object")
    def test_reconcile_only_confirmed_target(self, compare, repair):
        view = dict(mask="matched", valid=40, exposed=0, nearer=0)
        compare.return_value = (dict(report=dict(views={"head": view})), {})
        measured = self.service.remeasure("sponge", {})
        self.assertTrue(measured["verified"])
        repair.assert_called_once_with(self.service.world, "sponge", {}, "reconcile")
        view.update(mask="unconfirmed", exposed=40)
        self.assertFalse(self.service.remeasure("sponge", {})["verified"])
        self.assertEqual(repair.call_count, 1)

    def test_tracked_target_is_not_fused_as_stationary(self):
        self.service.world.carry = Mock(attached=False, report={"status": "candidate"})
        self.service.world.carry.name = "sponge"
        measured = self.service.remeasure("sponge", {})
        self.assertFalse(measured["verified"])
        self.assertNotIn("fusion", measured)


class PreviewSelectionTests(unittest.TestCase):
    def test_small_batches_are_complete(self):
        for n in range(5):
            self.assertEqual(diverse_previews([[i] for i in range(n)]), tuple(range(n)))

    def test_maximum_minimum_separation_and_order(self):
        traces = [[.01], [3], [0], [1], [2], [1.001]]
        self.assertEqual(diverse_previews(traces), (1, 2, 3, 4))
        self.assertEqual(diverse_previews([[0]] * 6), (0, 1, 2, 3))

    def test_trajectory_orientation_and_closing_are_visible(self):
        path = np.repeat(np.eye(4)[None], 3, axis=0)
        path[:, 0, 3] = [0, .1, .2]
        pads = [np.zeros((3, 3)), np.zeros((3, 3))]
        straight = motion_trace(path, pads)
        detour = path.copy()
        detour[1, 1, 3] = .03
        rotated = path.copy()
        rotated[1, :2, :2] = [[0, -1], [1, 0]]
        closing = [pad.copy() for pad in pads]
        closing[0][1, 1], closing[1][1, 1] = -.02, .02
        variant = path.copy()
        variant[1, 0, 3] = .17
        np.testing.assert_allclose(motion_trace(variant, pads), straight, atol=1e-10)
        traces = [straight, straight, motion_trace(detour, pads),
                  motion_trace(rotated, pads), motion_trace(path, closing)]
        self.assertEqual(diverse_previews(traces), (0, 2, 3, 4))
