"""Exercise both planner boundaries without a GPU, a model provider or Blender."""
import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event, get_ident
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import AsyncMock, Mock, patch

import numpy as np
from pydantic_ai import BinaryContent
from pydantic_ai.messages import ModelResponse, ToolCallPart
from scipy.spatial.transform import Rotation

from stretch3_harness.loop import VlmLoop
from stretch_benchmark.dual_agent import BlenderPlanner, outer_profile, major_change, visible_change, execution_record
from stretch_benchmark.blender_workspace import Workspace, distance, samples, pose_frame, read_snapshot
from stretch_benchmark.lookahead import Lookahead


def reply(tool, /, **args):
    return ModelResponse(parts=[ToolCallPart(tool, args)])


def consult():
    return reply("consult_blender", target="box", evidence="Marked corner", goal="Touch gently",
                 focus_m=[.1, -.5, .8])


def propose(ident="j001_01_1", scope="complete", **extra):
    return reply("propose", scope=scope, preview_id=ident, reason="Clear", verify="Check wrist view", **extra)


def batch(*responses):
    return ModelResponse(parts=[part for r in responses for part in r.parts])


def names(request):
    return {x.name for x in request.args[2].function_tools}


def parts(request):
    return request.args[0][0].parts[1].content


class DualAgentTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.outer = Mock(system="test", model_name="test", request=AsyncMock())
        self.inner = Mock(system="test", model_name="test", request=AsyncMock())
        self.execute = Mock(return_value=dict(text=dict(target_reached=True, completed_waypoints=1), images=[]))
        profile = outer_profile()
        self.state = dict(gripper_pose_map=dict(x=.1, y=-.5, z=.8, roll=0., pitch=0., yaw=0.),
                          base_pose=[0., 0., 0.], joint_angles=dict(gripper_rad=.12), measured_open_fraction=.46)
        self.frame = dict(text=self.state, images=dict(head_rgb=b"head", wrist_rgb=b"wrist"))
        self.snapshot = Mock(side_effect=lambda: self.frame.copy())
        with patch("stretch_benchmark.dual_agent.RecordingModel", return_value=self.inner), \
                patch("stretch_benchmark.dual_agent.robot_model"):
            self.planner = BlenderPlanner(self.outer, self.root, Mock(), Path("blender"), profile)
        self.addAsyncCleanup(self.planner.close)
        self.loop = VlmLoop(self.outer, self.snapshot, None, execute=self.execute, profile=profile, planner=self.planner)
        self.planner.map_file.parent.mkdir()
        self.save()
        for name in ("Workspace", "SnapshotRobot", "check_start"):
            p = patch("stretch_benchmark.dual_agent." + name)
            setattr(self, name, p.start())
            self.addCleanup(p.stop)
        self.work = self.Workspace.return_value
        self.work.current.return_value = (dict(target_points=10), b"measured")
        self.work.trial.return_value = dict(pads={})
        self.work.preview.return_value = ({}, b"view")
        def render(key, actions, **kwargs):
            records = [dict(preview_id=f"{key}_{i}", action=a) for i, a in enumerate(actions, 1)]
            return records, {r["preview_id"]: (dict(r, pads={}), b"path") for r in records}
        self.work.batch.side_effect = render
        self.steps = [dict(z=.87)]
        self.preview = reply("preview_move", waypoints=self.steps)
        self.inner.request.side_effect = [self.preview, propose()]
        self.outer.request.side_effect = [consult(), reply("yield_plan")]

    def save(self, x=.1, label="box"):
        np.savez(self.planner.map_file, semantic_labels=[label], semantic_points=[[x, -.5, .8]],
                 geometry_points=np.array([[0., 0., .7]]))

    async def step(self, *human):
        await asyncio.wait_for(self.loop.step(list(human)), 3)

    async def test_delegated_motion_has_one_owner_no_approval_or_replay(self):
        self.outer.request.side_effect = [consult(), reply("yield_plan"), reply("birdseye")]
        await self.step("touch")
        self.execute.assert_called_once_with("move_gripper", dict(waypoints=self.steps))
        self.assertEqual(self.snapshot.call_count, 2)
        self.assertEqual(self.outer.request.await_count, 2)
        self.assertEqual(self.loop.tool_history[0]["planner_review"]["preview_id"], "j001_01_1")
        self.assertIsNone(self.planner.job)
        self.assertNotIn("execute_proposal", names(self.outer.request.await_args))
        self.assertNotIn("consult_blender", names(self.outer.request.await_args))
        await self.step()
        self.assertEqual(self.execute.call_count, 2)
        self.execute.assert_called_with("birdseye", {})
        self.assertTrue(self.loop.tool_history[0]["calls"][0]["outcome"]["target_reached"])

    async def test_no_background_render_or_inner_call_for_simple_full_motion(self):
        steps = [dict(z=.82, open_fraction=1), dict(x=.24), dict(open_fraction=.5), dict(z=.88)]
        self.outer.request.side_effect = [reply("move_gripper", waypoints=steps)]
        await self.step()
        self.execute.assert_called_once_with("move_gripper", dict(waypoints=steps))
        self.inner.request.assert_not_called()
        self.Workspace.assert_not_called()
        self.check_start.assert_called_once()
        prompt = parts(self.outer.request.await_args)
        self.assertEqual([p.data for p in prompt if isinstance(p, BinaryContent)], [b"head", b"wrist"])
        self.assertNotIn("Past VLM replies", str(prompt))
        self.assertNotIn("Argument examples", str(self.outer.request.await_args.args[0]))

    async def test_parallel_work_crosses_rounds_and_uses_updated_map(self):
        began, release = asyncio.Event(), asyncio.Event()
        async def inner(*_):
            if self.inner.request.await_count == 1:
                began.set()
                await release.wait()
                return self.preview
            return propose()
        async def owner(*_):
            if self.outer.request.await_count == 1:
                return consult()
            if self.outer.request.await_count == 3:
                return reply("yield_plan")
            await began.wait()
            return batch(reply("query_object", name="tray"), reply("birdseye"))
        self.outer.request.side_effect = owner
        self.inner.request.side_effect = inner
        await self.step()
        self.assertEqual([c.args[0] for c in self.execute.call_args_list], ["query_object", "birdseye"])
        self.assertFalse(self.planner.job.task.done())
        self.save(.105)
        release.set()
        await self.planner.job.task
        await self.step()
        self.assertEqual(self.outer.request.await_count, 3)
        self.assertIn('"state": "ready"', str(parts(self.outer.request.await_args)))
        self.assertAlmostEqual(self.Workspace.call_args_list[1].args[2]["semantic_points"][0, 0], .105)
        self.execute.assert_called_with("move_gripper", dict(waypoints=self.steps))
        self.assertIsNone(self.planner.job)

    async def test_delegation_and_independent_observation_same_reply(self):
        self.outer.request.side_effect = [batch(consult(), reply("birdseye")), reply("yield_plan")]
        await self.step()
        self.execute.assert_called_once_with("birdseye", {})
        await self.planner.job.task
        await self.step()
        self.assertEqual(self.outer.request.await_count, 2)
        self.assertEqual(self.execute.call_count, 2)
        self.assertEqual(self.inner.request.await_count, 2)

    async def test_robot_io_does_not_block_inner_inference(self):
        ready = Event()
        threads = []
        def observe(*_):
            threads.append(get_ident())
            if not ready.wait(timeout=1):
                raise RuntimeError("Inner planning was blocked by the observation")
            return dict(text={}, images=[])
        async def inner(*_):
            ready.set()
            return reply("report_limit", geometry="joint limit", alternative="move base")
        self.inner.request.side_effect = inner
        self.outer.request.side_effect = [batch(consult(), reply("birdseye"), reply("query_object"))]
        self.execute.side_effect = observe
        with ThreadPoolExecutor(max_workers=1) as executor:
            self.loop.io_executor = executor
            await self.step()
        self.assertEqual(len(threads), 2)
        self.assertEqual(len(set(threads)), 1)
        self.assertNotIn(get_ident(), threads)
        self.assertTrue(ready.is_set())
        self.assertFalse(self.loop.previous_errors)

    async def test_measuring_requested_detail_resumes_same_task(self):
        self.inner.request.side_effect = [
            reply("need_observation", missing="Measure edge", tool="back_project", path_change="Set depth"),
            self.preview, propose("j002_01_1")]
        self.outer.request.side_effect = [consult(), reply("yield_plan"),
            reply("back_project", row=2, col=3, camera="wrist"), reply("yield_plan")]
        self.execute.return_value = dict(text=dict(point_xyz=[.25, -.5, .8]), images=[b"overlay"])
        await self.step()
        self.execute.assert_not_called()
        await self.step()
        self.assertIn("Measure edge", str(parts(self.outer.request.await_args)))
        await self.step()
        self.assertIn("point_xyz", str(parts(self.inner.request.await_args)))
        self.assertNotIn("overlay", str(parts(self.outer.request.await_args)))
        self.assertEqual(self.loop.tool_history[-1]["planner_review"]["job"], 1)
        self.execute.assert_called_with("move_gripper", dict(waypoints=self.steps))

    async def test_measure_support_for_grasp_and_resume_without_sending_cloud(self):
        self.inner.request.side_effect = [
            reply("need_observation", missing="Counter clearance", tool="observe3d",
                  name="box", path_change="Raise approach"), self.preview, propose("j002_01_1")]
        self.outer.request.side_effect = [consult(), reply("yield_plan"),
            reply("observe3d", name="box", hold=False), reply("observe3d", name="counter", hold=False),
            reply("yield_plan")]
        self.execute.return_value = dict(text=dict(points_xyz=[[.2, -.5, .78]]), images=[])
        await self.step()
        await self.step()
        self.assertIsNotNone(self.planner.job.detail)
        await self.step()
        self.assertIn("yield_plan", names(self.outer.request.await_args))
        self.assertIsNotNone(self.planner.job.detail)
        await self.step()
        prompt = str(parts(self.inner.request.await_args))
        self.assertIn("bounds_m", prompt)
        self.assertIn("counter", prompt)
        self.assertNotIn("points_xyz", prompt)
        self.assertEqual(self.loop.tool_history[-1]["planner_review"]["job"], 1)
        self.execute.assert_called_with("move_gripper", dict(waypoints=self.steps))

    async def test_advisory_detail_can_resume_without_measurement(self):
        self.inner.request.side_effect = [
            reply("need_observation", missing="Recheck table", tool="observe3d",
                  name="box", path_change="Avoid rim"), self.preview, propose("j002_01_1")]
        self.outer.request.side_effect = [consult(), reply("yield_plan"), reply("yield_plan")]
        await self.step()
        await self.step()
        self.execute.assert_called_once_with("move_gripper", dict(waypoints=self.steps))
        self.assertIn("Recheck table", str(parts(self.inner.request.await_args)))

    async def test_repeated_detail_requires_real_data_before_resuming(self):
        missing = reply("need_observation", missing="Oblique clearance", tool="observe3d",
                        name="counter cup approach corridor", path_change="Raise approach")
        self.inner.request.side_effect = [missing, missing, self.preview, propose("j003_01_1")]
        self.outer.request.side_effect = [consult(), reply("yield_plan"), reply("yield_plan"),
            reply("yield_plan"), reply("refresh_map", name="box"),
            reply("back_project", row=10, col=5, camera="head"), reply("yield_plan")]
        self.execute.side_effect = [dict(text=dict(updated=False, center=[1,2,3]), images=[]),
            dict(text=dict(point_xyz=[1.86, 1.94, .84]), images=[]), self.execute.return_value]
        await self.step()
        await self.step()
        self.assertEqual(self.planner.job.evidence, [])
        self.assertNotIn("Recent measured results", str(parts(self.inner.request.await_args)))
        await self.step()
        self.assertNotIn("yield_plan", names(self.outer.request.await_args))
        self.assertEqual(self.inner.request.await_count, 2)
        self.assertEqual(self.planner.job.evidence, [])
        await self.step()
        self.assertNotIn("yield_plan", names(self.outer.request.await_args))
        await self.step()
        self.assertIn("yield_plan", names(self.outer.request.await_args))
        self.assertIn("point_xyz", str(parts(self.inner.request.await_args)))
        self.assertEqual(self.execute.call_args.args[0], "move_gripper")

    async def test_resume_has_old_trial_as_hint_only(self):
        self.inner.request.side_effect = [self.preview, reply("need_observation", missing="Depth at j001_01_1",
            tool="back_project", path_change="Raise approach"), self.preview, propose("j002_01_1")]
        self.outer.request.side_effect = [consult(), reply("yield_plan"),
            reply("back_project", row=10, col=5, camera="head"), reply("yield_plan")]
        self.execute.side_effect = [dict(text=dict(point_xyz=[.2, -.5, .8]), images=[]), self.execute.return_value]
        await self.step()
        await self.step()
        await self.step()
        resumed = self.inner.request.await_args_list[2]
        self.assertNotIn("propose", names(resumed))
        self.assertIn("Previous trial only", str(parts(resumed)))
        self.assertIn('"z": 0.87', str(parts(resumed)))
        self.assertIn("point_xyz", str(parts(resumed)))

    def enable_lookahead(self):
        self.drafter = Mock(system="test", model_name="test", request=AsyncMock(return_value=reply("save_next_step", step="Go to shelf",
                                  verify="Check load", base_goal=[1., 2., .5])))
        self.route = Mock(return_value=[[i/20, i/10, .5] for i in range(1, 21)])
        (self.root / "lookahead").mkdir()
        with patch("stretch_benchmark.lookahead.RecordingModel", return_value=self.drafter):
            self.planner.ahead = Lookahead(self.outer, self.root, self.route,
                self.planner.external["move_gripper"]["schema"]["properties"]["waypoints"])

    async def test_lookahead_overlaps_wrist_and_delivers_sampled_route_once(self):
        self.enable_lookahead()
        self.planner.ahead.remember(0, "sam3", {}, dict(objects=[dict(name="open shelf", center=[1., 1., .7])]))
        self.planner.ahead.remember_map(0, dict(text=dict(waypoint_map_xy={"P1":[1,2]}), images=[b"nav"]))
        started = asyncio.Event()
        async def investigate(*args):
            started.set()
            await asyncio.shield(self.planner.ahead.task)
            return self.preview if self.inner.request.await_count == 1 else propose()
        async def draft(*args):
            await started.wait()
            return self.drafter.request.return_value
        self.inner.request.side_effect = investigate
        self.drafter.request.side_effect = draft
        self.outer.request.side_effect = [consult(), reply("yield_plan"), reply("birdseye"),
                                          reply("refresh_map")]
        await self.step("Take the box to shelf")
        self.route.assert_called_once_with([0., 0., 0.], [1., 2., .5])
        self.assertEqual(names(self.drafter.request.await_args), {"save_next_step"})
        self.assertIn("P1", str(parts(self.drafter.request.await_args)))
        self.assertIn("open shelf", str(parts(self.drafter.request.await_args)))
        self.assertNotIn("Go to shelf", str(parts(self.outer.request.await_args)))
        self.execute.assert_called_once_with("move_gripper", dict(waypoints=self.steps))
        saved = json.loads((self.root / "lookahead/round_001.json").read_text())
        self.assertEqual(saved["base_path"], self.route.return_value)
        await self.step()
        prompt = str(parts(self.outer.request.await_args))
        self.assertIn("Go to shelf", prompt)
        self.assertIn("base_path_samples", prompt)
        self.assertNotIn("[0.1, 0.2, 0.5]", prompt)
        await self.step()
        self.assertNotIn("Go to shelf", str(parts(self.outer.request.await_args)))
        self.drafter.request.assert_awaited_once()

    async def test_slow_draft_never_blocks_motion_and_new_input_discards_it(self):
        self.enable_lookahead()
        async def slow(*args):
            await asyncio.Event().wait()
        self.drafter.request.side_effect = slow
        self.outer.request.side_effect = [consult(), reply("yield_plan"), reply("birdseye")]
        await self.step()
        task = self.planner.ahead.task
        self.assertFalse(task.done())
        self.execute.assert_called_once()
        await self.step("Stop and observe")
        await asyncio.gather(task, return_exceptions=True)
        self.assertTrue(task.cancelled())
        self.assertIsNone(self.planner.ahead.task)

    async def test_failed_move_discards_draft(self):
        self.enable_lookahead()
        self.execute.return_value["text"].update(target_reached=False, failed_waypoint=1, status="off_target")
        await self.step()
        self.assertIsNone(self.planner.ahead.task)

    async def test_base_drift_removes_wrist_draft_and_lost_load_discards_all(self):
        self.enable_lookahead()
        self.drafter.request.return_value = reply("save_next_step", step="Raise", verify="Check",
                                                 wrist_waypoints=[dict(z=.96)])
        await self.step()
        await self.planner.ahead.task
        self.state["base_pose"][0] = .05
        text = self.planner.ahead.take(self.state)
        self.assertNotIn("wrist_waypoints", text)
        self.assertIn("Base moved", text)
        self.outer.request.side_effect = [consult(), reply("yield_plan")]
        self.inner.request.side_effect = [self.preview, propose("j002_01_1")]
        await self.step()
        await self.planner.ahead.task
        self.state["grasp_tracking"] = dict(status="lost")
        self.assertIsNone(self.planner.ahead.take(self.state))
        self.assertIsNone(self.planner.ahead.task)

    async def test_pickup_draft_with_unreachable_goal_preserves_failure(self):
        self.enable_lookahead()
        self.setup_pickup()
        self.route.side_effect = RuntimeError("blocked")
        await self.step()
        await self.planner.ahead.task
        text = self.planner.ahead.take(self.state)
        self.assertIn("blocked", text)
        self.assertNotIn("base_goal", text)
        self.inner.request.assert_not_called()

    async def test_observation_does_not_erase_grasp_reference(self):
        self.outer.request.side_effect = [reply("graspgenx_pick", name="box"),
            reply("refresh_map", name="box"), consult(), reply("yield_plan")]
        self.execute.return_value["text"] = dict(status="plan_ready",
            waypoints_map={"approach":[.1,-.5,.8,0,0,1.5]}, proposed_actions=[])
        await self.step()
        self.state["held_observe"] = dict(name="box", updated_cameras=["head"])
        self.execute.return_value["text"] = dict(updated=True)
        await self.step()
        self.assertIn("GraspGen-X approach reference", str(parts(self.outer.request.await_args)))
        await self.step()
        self.assertIn('"yaw": 1.5', str(parts(self.inner.request.await_args)))
        self.assertIsNone(self.planner.grasp_candidate)

    def setup_pickup(self):
        self.outer.request.side_effect = [reply("graspgenx_pick", name="box", lift_m=.08)]
        self.execute.side_effect = [dict(text=dict(status="plan_ready", waypoints_map=dict(
            approach=[.1,-.5,.8,0.,0.,0.])), images=[]),
            dict(text=dict(status="completed", target_reached=True, completed_waypoints=4), images=[])]
        self.work.target = np.array([[.1, -.5, .8]])
        self.work.load_name = ""
        self.work.cloud = dict(scene=np.array([[0., 0., .7]]), other=np.zeros((0, 3)))
        self.work.directory = self.root
        def trial(action):
            steps = action["arguments"]["waypoints"]
            return dict(action=action, end_pose={}, travel_m=.1,
                        pads={k:dict(sampled_min_map_gap_m=.02) for k in ("left", "right")},
                        contact_fit=dict(closing=len(steps)>2, alignment="near_center",
                            contact_span_ratio=.98, signed_gaps_m=[0.,0.], pad_edge_margin_m=.005,
                            cost_m=.01, contact_hint=dict(xyz_m=[.1,-.5,.8], open_fraction=.45)))
        self.work.trial.side_effect = trial

    async def test_authorized_pickup_is_one_checked_move_without_inner_model(self):
        self.setup_pickup()
        await self.step()
        self.assertEqual([c.args[0] for c in self.execute.call_args_list], ["graspgenx_pick","move_gripper"])
        steps = self.execute.call_args.args[1]["waypoints"]
        self.assertEqual(steps[-2], {"open_fraction":.45})
        self.assertAlmostEqual(steps[-1]["z"], .88)
        self.assertEqual(self.outer.request.await_count, 1)
        self.inner.request.assert_not_called()
        self.assertEqual(self.work.trial.call_count, 3)
        self.assertEqual(self.loop.tool_history[-1]["calls"][-1]["outcome"]["status"], "completed")
        self.assertIsNone(self.planner.job)

    async def test_authorized_pickup_rechecks_target(self):
        self.setup_pickup()
        def refreshed():
            if self.snapshot.call_count > 1:
                self.save(.25)
            return self.frame.copy()
        self.snapshot.side_effect = refreshed
        await self.step()
        self.assertEqual(self.execute.call_count, 1)
        self.assertIn("displaced", str(self.planner.notice))

    async def test_same_round_segmentation_requires_requested_instance(self):
        self.setup_pickup()
        self.outer.request.side_effect = [batch(reply("sam3", camera="head", name="box", prompt="box"),
            reply("graspgenx_pick", name="box", lift_m=.08))]
        self.execute.side_effect = [dict(text=dict(objects=[dict(name="other")]), images=[])]
        await self.step()
        self.assertEqual(self.execute.call_count, 1)
        self.assertEqual(self.loop.tool_history[-1]["calls"][-1]["status"], "not_executed")
        self.work.trial.assert_not_called()

    async def test_operator_input_preempts_generated_pickup(self):
        self.setup_pickup()
        self.loop.pending_input = Mock(side_effect=[False, False, True])
        await self.step()
        self.assertEqual(self.execute.call_count, 1)
        self.assertIn("Human input", str(self.planner.notice))

    async def test_unverified_closure_never_sends_pickup(self):
        self.setup_pickup()
        self.work.trial.side_effect = lambda action: {}
        await self.step()
        self.assertEqual(self.execute.call_count, 1)
        self.assertIn("No pickup", str(self.planner.notice))
        self.assertIsNone(self.planner.job)

    async def test_fresh_pad_obstruction_stops_pickup(self):
        self.setup_pickup()
        trial = self.work.trial.side_effect
        def obstacle(action):
            info = trial(action)
            if self.work.trial.call_count == 3:
                info["pads"]["left"]["sampled_min_map_gap_m"] = .0005
            return info
        self.work.trial.side_effect = obstacle
        await self.step()
        self.assertEqual(self.execute.call_count, 1)
        self.assertIn("clearance", str(self.planner.notice))
        self.assertIsNone(self.planner.job)

    async def test_failed_seed_does_not_block_second_candidate(self):
        self.setup_pickup()
        trial = self.work.trial.side_effect
        def first_fails(action):
            if self.work.trial.call_count == 1:
                raise ValueError("Unreachable")
            return trial(action)
        self.work.trial.side_effect = first_fails
        self.execute.side_effect = [
            dict(text=dict(status="plan_ready", waypoints_map=dict(approach=[.12,-.5,.8,0,0,0]),
                           alternatives=[dict(waypoints_map=dict(approach=[.1,-.5,.8,0,0,0]))]), images=[]),
            dict(text=dict(status="completed",target_reached=True), images=[])]
        await self.step()
        self.assertEqual(self.loop.tool_history[-1]["planner_review"]["preview_id"], "j001_00_2")
        self.assertEqual(self.execute.call_count, 2)
        self.work.render_trial.assert_called_once()

    def test_rotation_search_preserves_goal_and_commands(self):
        w = Workspace.__new__(Workspace)
        w.start = self.state["gripper_pose_map"]
        w.robot_opening = .46
        steps = [dict(z=.91), dict(y=-.48, pitch=0., open_fraction=1.),
                 dict(y=-.82, z=.84), dict(open_fraction=.5)]
        original = dict(tool="move_gripper", arguments=dict(waypoints=steps))
        variants = list(w.rotation_variants(original, 2))
        self.assertEqual(len(variants), 3)
        for v in variants:
            new = v["arguments"]["waypoints"]
            self.assertLess(new[1]["y"], -.48)
            self.assertEqual(new[2]["y"], -.82)
            self.assertEqual(new[3], steps[3])
        self.assertEqual(steps[1]["y"], -.48)
        steps[1]["open_fraction"] = .3
        self.assertEqual(list(w.rotation_variants(original, 2)), [])

    def test_retry_only_transient_map_open_failures(self):
        with patch("stretch_benchmark.blender_workspace.sleep") as wait, \
                patch("stretch_benchmark.blender_workspace.np.load",
                      side_effect=[FileNotFoundError(), PermissionError(), np.load(self.planner.map_file)]):
            self.assertEqual(read_snapshot(self.planner.map_file)["semantic_labels"].tolist(), ["box"])
            self.assertEqual(wait.call_count, 2)
        with patch("stretch_benchmark.blender_workspace.sleep"), self.assertRaises(FileNotFoundError):
            read_snapshot(self.root / "missing.npz")

    def test_nearest_point_identifies_height_of_small_pad_gap(self):
        from scipy.spatial import cKDTree
        w = Workspace.__new__(Workspace)
        w.other = np.array([[.01, 0., .78], [.01132, 0., .877]])
        w.other_tree = cKDTree(w.other)
        pad = np.eye(4)
        pad[2, 3] = .877
        gap, point = w.nearest_map_point(pad, np.full(3, .01))
        self.assertAlmostEqual(gap, .00132)
        self.assertAlmostEqual(point[2], .877)

    async def test_partial_continues_only_from_successful_measurement(self):
        self.inner.request.side_effect = [self.preview, propose(scope="progress"),
            reply("preview_move", waypoints=[dict(x=.3)]), propose("j002_01_1")]
        self.outer.request.side_effect = [consult(), reply("yield_plan"), reply("yield_plan")]
        await self.step()
        self.state["gripper_pose_map"]["z"] = .87
        await self.step()
        self.assertIn("completed", str(parts(self.inner.request.await_args)))
        self.execute.assert_called_with("move_gripper", dict(waypoints=[dict(x=.3)]))
        self.assertEqual(self.execute.call_count, 2)
        self.assertIsNone(self.planner.job)

    async def test_failed_partial_never_continues(self):
        self.inner.request.side_effect = [self.preview, propose(scope="progress")]
        self.execute.return_value["text"].update(target_reached=False, failed_waypoint=1, status="off_target")
        await self.step()
        self.assertIsNone(self.planner.job)

    async def start_ready(self, *after):
        self.outer.request.side_effect = [batch(consult(), reply("birdseye")), *after, reply("yield_plan")]
        await self.step()
        await self.planner.job.task
        self.execute.reset_mock()

    async def test_ready_plan_does_not_preempt_independent_work(self):
        await self.start_ready(reply("look_at", pan=0, tilt=-.5), reply("query_object", name="tray"))
        for _ in range(2):
            await self.step()
            self.assertIsNotNone(self.planner.job.ready)
            self.assertNotIn("consult_blender", names(self.outer.request.await_args))
            self.assertIn('"state": "ready"', str(parts(self.outer.request.await_args)))
            self.work.trial.assert_not_called()
        await self.step()
        self.assertEqual([c.args[0] for c in self.execute.call_args_list],
                         ["look_at", "query_object", "move_gripper"])
        self.assertEqual(self.inner.request.await_count, 2)
        self.work.trial.assert_called_once()
        self.assertIsNone(self.planner.job)

    async def test_delayed_plan_rechecked_after_preparation(self):
        await self.start_ready(reply("query_object", name="tray"))
        await self.step()
        self.save(.24)
        await self.step()
        self.execute.assert_called_once_with("query_object", dict(name="tray"))
        self.assertIn("displaced", str(self.planner.notice))
        self.assertIsNone(self.planner.job)

    async def test_direct_wrist_move_drops_queued_plan(self):
        await self.start_ready(reply("move_gripper", waypoints=[dict(pitch=.2)]))
        await self.step()
        self.assertIsNone(self.planner.job)
        self.execute.assert_called_once_with("move_gripper", dict(waypoints=[dict(pitch=.2)]))

    async def test_moved_target_blocks_ready_result(self):
        await self.start_ready()
        self.save(.2)
        await self.step()
        self.execute.assert_not_called()
        self.assertIn("displaced", str(self.planner.notice))
        self.assertIsNone(self.planner.job)

    async def test_removed_target_blocks_ready_result(self):
        await self.start_ready()
        self.save(label="other")
        await self.step()
        self.execute.assert_not_called()
        self.assertIn("removed", str(self.planner.notice))

    async def test_fresh_view_can_invalidate_before_dispatch(self):
        stale = dict(self.frame, text=dict(self.state, possibly_missing_objects=dict(head=[dict(name="box")])))
        self.snapshot.side_effect = [self.frame.copy(), stale]
        await self.step()
        self.execute.assert_not_called()
        self.assertIsNone(self.planner.job)

    async def test_changed_start_rejects_selected_path(self):
        self.check_start.side_effect = ValueError("Robot moved")
        await self.step()
        self.execute.assert_not_called()
        self.assertIn("Robot moved", str(self.planner.notice))

    async def test_new_obstacle_blocks_previously_clear_sweep(self):
        await self.start_ready()
        self.planner.job.task.result()["trial"]["pads"] = dict(left=dict(sampled_min_map_gap_m=.03))
        self.work.trial.return_value = dict(pads=dict(left=dict(sampled_min_map_gap_m=.001)))
        await self.step()
        self.execute.assert_not_called()
        self.assertIn("obstruction", str(self.planner.notice))

    async def test_operator_overrides_pending_work(self):
        await self.start_ready(reply("refresh_map"))
        await self.step("Stay still")
        self.execute.assert_called_once_with("refresh_map", {})
        self.assertIsNone(self.planner.job)

    async def test_interrupt_arriving_during_plan_is_preserved(self):
        self.loop.human_input = Mock(side_effect=[[], ["stop"]])
        self.loop.pending_input = Mock(side_effect=[True, False])
        self.outer.request.side_effect = [consult(), reply("yield_plan"), reply("birdseye")]
        await self.step()
        self.execute.assert_not_called()
        await self.step()
        self.assertIn("stop", str(parts(self.outer.request.await_args)))
        self.execute.assert_called_once_with("birdseye", {})

    async def test_navigation_cancels_inflight_plan(self):
        started, stopped = asyncio.Event(), asyncio.Event()
        async def pending(*_):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                stopped.set()
        self.inner.request.side_effect = pending
        self.outer.request.side_effect = [batch(consult(), reply("birdseye")), reply("navigate_to", x=0, y=1, yaw=0)]
        await self.step()
        await asyncio.wait_for(started.wait(), 1)
        await self.step()
        self.assertTrue(stopped.is_set())
        self.assertIsNone(self.planner.job)
        self.execute.assert_called_with("navigate_to", dict(x=0, y=1, yaw=0))

    async def test_no_unknown_target_or_unregistered_motion(self):
        self.save(label="other")
        self.outer.request.side_effect = [consult(), reply("execute_proposal", proposal_id="fake"), reply("birdseye")]
        await self.step()
        self.inner.request.assert_not_called()
        self.execute.assert_called_once_with("birdseye", {})

    async def test_target_update_precedes_delegation(self):
        update = reply("refresh_map", name="box")
        self.outer.request.side_effect = [batch(update, consult()), update]
        await self.step()
        self.execute.assert_called_once_with("refresh_map", dict(name="box"))
        self.assertIsNone(self.planner.job)
        self.inner.request.assert_not_called()

    async def test_static_read_is_not_repeated_until_view_changes(self):
        read = reply("back_project", camera="head", row=1, col=2)
        self.outer.request.side_effect = [read, read, reply("look_at", pan=0, tilt=-.5), read]
        for _ in range(3):
            await self.step()
        self.assertEqual([c.args[0] for c in self.execute.call_args_list], ["back_project", "look_at", "back_project"])

    async def test_cancel_plan_discards_task_and_releases_controls(self):
        self.outer.request.side_effect = [consult(), reply("cancel_plan", reason="Object moved"),
                                          reply("move_gripper", waypoints=[dict(pitch=.3)])]
        await self.step()
        self.assertIsNone(self.planner.job)
        self.execute.assert_not_called()
        await self.step()
        self.execute.assert_called_once_with("move_gripper", dict(waypoints=[dict(pitch=.3)]))

    async def test_inspect_is_virtual_and_only_selected_path_runs(self):
        self.inner.request.side_effect = [self.preview, reply("inspect", center=[0., 0., .8], span=.6,
                                          azimuth=35, elevation=30), propose()]
        await self.step()
        self.work.preview.assert_called_once()
        self.execute.assert_called_once_with("move_gripper", dict(waypoints=self.steps))

    async def test_repeated_trial_reuses_rendered_id(self):
        self.inner.request.side_effect = [self.preview, self.preview, propose()]
        await self.step()
        self.work.batch.assert_called_once()
        self.execute.assert_called_once_with("move_gripper", dict(waypoints=self.steps))

    async def test_inner_cannot_execute_or_select_missing_id(self):
        self.inner.request.side_effect = [reply("move_gripper", waypoints=self.steps), self.preview,
                                          propose("wrong"), reply("report_limit", geometry="blocked", alternative="turn")]
        await self.step()
        self.execute.assert_not_called()
        self.assertNotIn("move_gripper", names(self.inner.request.await_args))
        self.assertIn("rendered ID", str(parts(self.inner.request.await_args)))
        self.assertIsNone(self.planner.job)

    async def test_batch_estimates_and_rendered_choice(self):
        path = [dict(z=.83), dict(x=.21), dict(open_fraction=.4)]
        self.inner.request.side_effect = [batch(self.preview, reply("preview_move", waypoints=path,
            goal_progress=1, remaining_decisions=0)), propose("j001_01_2")]
        await self.step()
        self.execute.assert_called_once_with("move_gripper", dict(waypoints=path))
        self.assertEqual(self.work.batch.call_args.kwargs["estimates"][1]["goal_progress"], 1)
        self.assertEqual([p.data for p in parts(self.inner.request.await_args) if isinstance(p, BinaryContent)],
                         [b"path", b"path"])
        self.assertTrue(self.inner.request.await_args.args[1]["parallel_tool_calls"])

    async def test_ik_failure_can_offer_a_rechecked_prefix(self):
        action = dict(tool="move_gripper", arguments=dict(waypoints=self.steps))
        partial = dict(action=action, pads={})
        self.work.batch.side_effect = [([dict(rejected="unreachable", failed_waypoint=2)], {}),
                                       ([], {"j001_01_partial_1": (partial, b"path")})]
        self.inner.request.side_effect = [reply("preview_move", waypoints=self.steps + [dict(x=.3)]),
                                          propose("j001_01_partial_1")]
        await self.step()
        self.work.batch.assert_called_with("j001_01_partial", [action])
        self.execute.assert_called_once_with("move_gripper", action["arguments"])

    async def test_closure_requires_views(self):
        self.frame["images"].pop("head_rgb")
        self.outer.request.side_effect = [reply("move_gripper", waypoints=[dict(open_fraction=.9),
                                          dict(open_fraction=.4)]), reply("birdseye")]
        await self.step()
        self.execute.assert_called_once_with("birdseye", {})

    async def test_grasp_reference_is_target_specific_and_private(self):
        self.outer.request.side_effect = [reply("graspgenx_pick", name="box"), consult(), reply("yield_plan")]
        self.execute.return_value["text"] = dict(status="plan_ready", proposed_actions=["reference ONLY"])
        await self.step()
        await self.step()
        self.assertIn("reference ONLY", str(parts(self.inner.request.await_args)))
        self.assertNotIn("reference ONLY", str(parts(self.outer.request.await_args)))
        self.assertIsNone(self.planner.grasp_candidate)

    async def test_navigation_preserves_load(self):
        self.state["grasp_tracking"] = dict(name="cup", status="moving_with_gripper")
        self.outer.request.side_effect = [reply("delete_object", name="cup"),
            reply("navigate_to", x=0, y=1, yaw=0, stow_arm=True), reply("navigate_to", x=0, y=1, yaw=0)]
        await self.step()
        self.execute.assert_called_once_with("navigate_to", dict(x=0, y=1, yaw=0, carrying=True))

    async def test_planner_timeout_does_not_dispatch(self):
        self.inner.request.side_effect = asyncio.TimeoutError
        await self.step()
        self.assertEqual(self.inner.request.await_count, 2)
        self.execute.assert_not_called()
        self.assertIsNone(self.planner.job)

    async def test_outer_retry_once_and_cancel_propagates(self):
        self.outer.request.side_effect = [TimeoutError, reply("birdseye"), asyncio.CancelledError]
        await self.step()
        self.execute.assert_called_once_with("birdseye", {})
        with self.assertRaises(asyncio.CancelledError):
            await self.step()
        self.assertEqual(self.outer.request.await_count, 3)

    def test_axis_rotation_detected_without_rejecting_added_detail(self):
        cloud = np.zeros((30, 3))
        cloud[:, 2] = np.linspace(-.08, .08, 30)
        self.assertIn("orientation", major_change(cloud, cloud[:, [2, 1, 0]]))
        self.assertIsNone(major_change(cloud, np.vstack((cloud, cloud + .04))))
        self.assertIsNone(major_change(cloud, cloud + .001))
        depth = dict(valid_pixels=40, live_minus_map_m_p10_50_90=[.08, .09, .1])
        current = dict(text={}, map_depth=dict(head=dict(box=depth)))
        self.assertTrue(visible_change(current, "box"))
        depth["live_minus_map_m_p10_50_90"] = [-.3, -.2, 0.]
        self.assertIsNone(visible_change(current, "box"))

    def test_endpoint_error_remains_available(self):
        pose = self.state["gripper_pose_map"]
        record = execution_record(dict(tool="move_gripper", status="executed", arguments=dict(waypoints=self.steps),
            outcome=dict(start_pose_map=pose, measured_pose_map=dict(pose, z=.88))))
        self.assertAlmostEqual(record["measured_minus_target"]["z"], .01)

    def test_sampled_pad_distance_in_rotated_frame(self):
        pose = dict(x=0, y=0, z=0, roll=0, pitch=0, yaw=np.pi / 2)
        start, end = pose_frame(pose), pose_frame(dict(pose, x=.2))
        path = list(samples([start, end]))
        points = np.array([[.1, .03, 0]])
        gaps = [distance(points, t, [.02, .01, .01]) for t in path]
        self.assertEqual(min(gaps), .01)
        self.assertGreater(gaps[0], .09)
        self.assertIsNone(distance([], start, [.02, .01, .01]))

    def test_start_check_handles_wrapped_angles_and_rejects_drift(self):
        w = Workspace.__new__(Workspace)
        w.robot, w.angle, w.base = Mock(), .1, [0, 0, np.pi]
        w.start = dict(x=0, y=0, z=.8, roll=0, pitch=0, yaw=np.pi)
        w.robot.client.get_base_pose.return_value = [0, 0, -np.pi]
        w.robot.client.get_joint_positions.return_value = [.1] * 11
        w.robot.grasp_pose_map.return_value = ([0, 0, .8], Rotation.from_euler("z", -np.pi))
        w.check_start()
        w.robot.client.get_base_pose.return_value = [.1, 0, -np.pi]
        with self.assertRaisesRegex(ValueError, "moved"):
            w.check_start()
