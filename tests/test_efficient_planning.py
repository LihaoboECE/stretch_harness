"""Regression tests for compact VLM inputs and reusable local planning processes."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from stretch3_harness.compact_context import compact, history
from stretch3_harness.worker import Worker
from stretch_benchmark.blender_workspace import Workspace, ranking_cost


class EfficiencyTest(unittest.TestCase):
    def test_progress_with_comparable_risk_beats_short_travel(self):
        short = dict(travel_m=.04719, pads={})
        long = dict(travel_m=.29201, pads={})
        self.assertLess(ranking_cost(long, dict(min_gap_m=0)),
                        ranking_cost(short, dict(min_gap_m=0, shorter_prefix=True)))
        complete = dict(min_gap_m=.04, remaining_decisions=0, goal_progress=1)
        partial = dict(min_gap_m=.04, remaining_decisions=1, goal_progress=.5)
        self.assertLess(ranking_cost(long, complete), ranking_cost(short, partial))
        self.assertGreater(ranking_cost(long, dict(complete, min_gap_m=0)), ranking_cost(short, partial))
        shallow = dict(long, contact_fit=dict(closing=True, cost_m=.03))
        self.assertGreater(ranking_cost(shallow, complete), ranking_cost(short, partial))

    def test_worker_reuse_failure_recovery_and_shutdown(self):
        program = """import sys,json
for line in sys.stdin:
    print('@@RESULT '+line.strip(),flush=True)
"""
        worker = Worker([sys.executable, "-u", "-c", program], timeout=5)
        self.addCleanup(worker.close)
        first = worker.request({"n": 1})
        second = worker.request({"n": 2})
        self.assertTrue(first["cold"])
        self.assertFalse(second["cold"])
        self.assertEqual(second["pid"], first["pid"])
        self.assertEqual(second["n"], 2)
        with self.assertRaisesRegex(ValueError, "bad"):
            worker.request({"error": "bad"})
        self.assertTrue(worker.request({})["cold"])
        child = worker.process
        worker.close()
        self.assertIsNotNone(child.poll())

    def test_cloud_and_history_preserve_source(self):
        observation = {"held_observe": {"name": "cup", "points_xyz": [[1., 2., 3.]] * 700}}
        report = compact(observation)["held_observe"]
        self.assertNotIn("points_xyz", report)
        self.assertEqual(report["point_count"], 700)
        self.assertEqual(report["bounds_m"][0], [1, 2, 3])
        self.assertEqual(len(observation["held_observe"]["points_xyz"]), 700)
        entries = [dict(round=i, calls=[dict(tool="back_project", arguments=dict(col=i),
                   status="executed", outcome=dict(point_xyz=[1.,2.,3.]))]) for i in range(1,101)]
        before = json.dumps(entries)
        reduced = history(entries)
        self.assertEqual(reduced[0]["through_round"], 95)
        self.assertEqual([row["round"] for row in reduced[1:]], [96, 97, 98, 99, 100])
        self.assertEqual(len(reduced[0]["old_measurements"]), 12)
        self.assertEqual(json.dumps(entries), before)

    def test_rank_before_render_independent_candidates(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            file = root/"cloud.npz"
            np.savez(file, semantic_labels=np.array(["cup"]), semantic_rgb=np.zeros((1,3)),
                     semantic_points=np.array([[.8,0,1]]), geometry_points=np.array([[0.,1.,1.]]),
                     geometry_rgb=np.zeros((1,3)), used_names=["cup"], semantic_voxel_sizes_m=[.01])
            pose = dict(x=0., y=0., z=1., roll=0., pitch=0., yaw=0.)
            state = dict(gripper_pose_map=pose, joint_angles=dict(gripper_rad=0.), base_pose=[0,0,0])
            robot = Mock()
            robot.model.GRIPPER_CLOSED, robot.model.GRIPPER_OPEN = -.3, .6
            robot.client.get_joint_positions.return_value = [0.]
            def solve(**goal):
                if goal["z"] > 2:
                    raise ValueError("unreachable")
                return [0.], None
            robot._grasp_joint_target.side_effect = solve
            meshes = {"palm": (np.zeros((3,3)), np.array([[0,1,2]]))}
            with patch("stretch_benchmark.blender_workspace.body_to_grasp_center"), \
                    patch("stretch_benchmark.blender_workspace.hand", return_value=(
                        meshes, {"pad": (np.eye(4), np.ones(3)*.01)})), \
                    patch.object(Workspace, "check_start"), patch.object(Workspace, "draw", return_value=b"x"):
                w = Workspace(None, root, file, state, robot, Mock(), "cup")
                def move(**wp):
                    return dict(tool="move_gripper", arguments=dict(waypoints=[wp]))
                opening = move(open_fraction=1)
                reports, previews = w.batch("test", [move(z=4), move(x=.5), move(x=.45),
                                                       opening, opening])
                self.assertIn("unreachable", reports[0]["rejected"])
                self.assertEqual(reports[0]["failed_waypoint"], 1)
                self.assertIn("Duplicate", reports[-1]["rejected"])
                self.assertEqual(set(previews), {"test_3", "test_4"})
                self.assertEqual(previews["test_4"][0]["end_pose"]["x"], 0.)
                self.assertAlmostEqual(previews["test_4"][0]["free_gripper_rad"], .6)
                self.assertEqual(previews["test_3"][0]["free_gripper_rad"], 0.)
                self.assertEqual(w.start["x"], 0.)
                self.assertEqual(w.angle, 0.)
                self.assertEqual(w.draw.call_count, 2)
                solves = robot._grasp_joint_target.call_count
                same = dict(tool="move_gripper", arguments=dict(waypoints=[dict(x=.45)], command_head=True))
                self.assertEqual(w.preview("again", same)[0]["preview_id"], "test_3")
                _, repeated = w.batch("again", [same, opening, move(z=4)])
                self.assertEqual(set(repeated), {"test_3", "test_4"})
                self.assertEqual(w.draw.call_count, 2)
                alternate = dict(azimuth=20, elevation=60)
                self.assertEqual(w.preview("orbit", same, alternate)[0]["view"]["azimuth"], 20)
                self.assertEqual(w.preview("orbit2", same, alternate)[0]["preview_id"], "orbit")
                self.assertEqual(w.preview("original", same)[0]["view"]["azimuth"], -45)
                self.assertEqual(w.draw.call_count, 3)
                self.assertEqual(robot._grasp_joint_target.call_count, solves)
                path = dict(tool="move_gripper", arguments=dict(waypoints=[
                    dict(x=.1, open_fraction=.5), dict(open_fraction=1), dict(z=1.1)]))
                w.set_comparison(dict(issues=dict(missing=[[.045, 0., 1.]], extra=[[.9, .9, 1.]],
                    foreground=[[0., 0., 1.], [.045, 0., 1.], [.08, 0., 1.]])))
                self.assertEqual(w.preview("fresh", same)[0]["preview_id"], "fresh")
                self.assertEqual(w.issue_trees["unknown_foreground"].n, 1)
                self.assertEqual(w.current()[0]["pads"]["pad"]["closing_envelope_m"], {"possible_hand": 0.})
                robot._grasp_joint_target.reset_mock()
                info, _ = w.analyze(w.start, w.angle, path)
                self.assertEqual(robot._grasp_joint_target.call_count, 2)
                self.assertEqual(info["pads"]["pad"]["nearby_discrepancy_m"],
                                 {"target_missing": 0., "possible_hand": 0., "unknown_foreground": 0.})
                np.testing.assert_allclose(info["waypoint_gripper_rad"], [.15, .6, .6])
                self.assertEqual(info["end_pose"], dict(pose, x=.1, z=1.1))
                self.assertEqual(info["path_centers_m"][1], info["path_centers_m"][2])
                extended = dict(tool="move_gripper", arguments=dict(waypoints=[dict(x=.45), dict(x=.5)]))
                bad = dict(tool="move_gripper", arguments=dict(waypoints=[dict(x=.5), dict(z=4)]))
                ranked, _ = w.batch("compare", [move(x=.45), extended, move(x=.5), bad])
                self.assertTrue(ranked[0]["shorter_prefix"])
                self.assertLess(ranked[1]["ranking_cost"], ranked[0]["ranking_cost"])
                self.assertNotIn("shorter_prefix", ranked[2])
                self.assertEqual(ranked[3]["failed_waypoint"], 2)
