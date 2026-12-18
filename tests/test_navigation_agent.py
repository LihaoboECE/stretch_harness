"""Offline route decisions, collision checks and simulation watchdog."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Lock
from time import monotonic
import unittest
from unittest.mock import Mock, patch

import mujoco
import numpy as np

from stretch_benchmark.dual_agent import outer_profile
from stretch_benchmark.drive import braking_path, path, segment, wrap
from stretch_benchmark.navigation import Drive, Navigator, direct_route, plan_route, sweep_issue
from stretch_benchmark.navigation_space import Scene
from stretch_benchmark.navigation_arm import arm_clearance, arm_state, check_adjustment, grip_state, hand_points, move_arm
from stretch_benchmark.navigation_view import hand_path
from stretch_benchmark.robot import BaseController, BenchmarkRobot
from stretch_benchmark.drive import Follower
from stretch_benchmark.world import build, catalogue


def snapshot(points=()):
    known = np.ones((120,120), bool)
    return dict(base=np.zeros(3), step=.05, origin=np.array([-3., -3.]), known=known,
                occupied=~known, raw=~known, padding=0, points=np.array(points).reshape(-1,3),
                rgb=np.zeros((len(points),3), np.uint8), stamp=monotonic())


def blocked_scene(i, j):
    data = snapshot()
    data["occupied"][i, j] = data["raw"][i, j] = True
    return Scene(data)


class NavigationTest(unittest.TestCase):
    def test_t01_slowdown_does_not_project_beyond_the_station(self):
        scene = blocked_scene(75, 42)  # island starts at x=.75, y=-.90
        pose = np.array([.42541, -.76561, 2.61576])
        v, w = -.0683, -.01259
        coast = pose + .65 * np.array([v*np.cos(pose[2]), v*np.sin(pose[2]), w])
        self.assertIsNotNone(scene.check(coast[None]))
        path = braking_path(pose, v, w)
        self.assertIsNone(scene.check(path))
        self.assertGreater(np.linalg.norm(path[-1,:2] - pose[:2]), v*v/(2*.12))
        self.assertIsNotNone(blocked_scene(74,42).check(path))

    def test_direct_prefers_fewer_turns_unless_the_floor_blocks_that_sweep(self):
        goal = np.array([-.8, 0., 0.])
        _, trial = direct_route(np.zeros(3), goal, Scene(snapshot()), False)
        self.assertTrue(trial["reverse"])
        self.assertEqual(trial["turn_rad"], 0.)
        _, trial = direct_route(np.zeros(3), goal, blocked_scene(39,60), False)
        self.assertFalse(trial["clear"])

    def test_arm_height_is_local_to_each_link_and_turn(self):
        poses = np.array([[0., 0., yaw] for yaw in np.linspace(0, np.pi/2, 90)])
        scene = Scene(snapshot([[.5, 0., .954], [.25, 0., .9]]))
        scene.arm_boxes = [
            ("link_arm_l0", np.array([0., -.5, 1.]), np.eye(3), np.full(3,.03)),
            ("rubber_tip_left", np.array([0., -.25, .8]), np.eye(3), np.full(3,.025))]
        self.assertNotIn("near_ahead", arm_clearance(scene, poses))
        close = Scene(snapshot([[.5, 0., .956]]))
        close.arm_boxes = scene.arm_boxes
        hit = arm_clearance(close, poses)["near_ahead"]
        self.assertEqual((hit["part"], hit["bottom_m"]), ("link_arm_l0", .97))
        self.assertIsNone(close.check(poses))

    def test_finger_sweep_keeps_unmasked_obstacles_even_with_deflection(self):
        scene = Scene(snapshot([[0.,-.43,1.],[.3,-.43,1.]]))
        scene.grip_active = True
        scene.hand = np.array([[0.,-.4,1.], [0.,-.43,1.], [0.,-.37,1.], [-.2,-.4,1.]])
        scene.arm_boxes = [("rubber_tip_left", scene.hand[1], np.eye(3), np.full(3,.02))]
        poses = np.array([[x, 0., 0.] for x in np.linspace(0.,.5,50)])
        report = arm_clearance(scene, poses)
        self.assertTrue(report["near_at_start"])
        self.assertEqual(report["near_ahead"]["xyz_m"], [.3,-.43,1.])
        self.assertNotIn("near_ahead", arm_clearance(scene, poses[:20]))

    def test_retracted_upright_transport_can_swing_inward(self):
        # R16 T01 measured retracted posture and expanded cup bounds, clear floor.
        model = mujoco.MjModel.from_xml_string(build(catalogue()["T01"]))
        sim = BenchmarkRobot(model)
        sim.action(dict(step=1, travel_arm=dict(lift=.566, arm=.0022, wrist_yaw=.012,
                                               wrist_pitch=0., wrist_roll=.004)))
        sim.advance(round(5/model.opt.timestep))
        scene = Scene(dict(snapshot(), base=sim.base()))
        self.assertIsNone(check_adjustment(sim, Lock(), scene, "wrist_yaw", 1.5, Event()))
        before = sim.state()["ee_pose"][:3,3]
        sim.action(dict(step=2, travel_arm=dict(wrist_yaw=1.5)))
        sim.advance(round(4/model.opt.timestep))
        after = sim.state()["ee_pose"][:3,3]
        self.assertGreater(after[1] - before[1], .12)
        self.assertAlmostEqual(after[2], before[2], delta=.005)

    def test_stationary_transport_adjustment_checks_body_and_obstacles(self):
        model = mujoco.MjModel.from_xml_string(build(catalogue()["T01"]))
        sim = BenchmarkRobot(model)
        sim.action(dict(step=1, travel_arm=dict(lift=.7, arm=.2, wrist_yaw=0., wrist_pitch=0., wrist_roll=0.)))
        sim.advance(round(5/model.opt.timestep))
        qpos = sim.data.qpos.copy()
        hand = hand_points(sim, sim.base())
        projected = hand_path(hand, sim.base()[None])[0]
        np.testing.assert_allclose(projected[0], sim.state()["ee_pose"][:3, 3], atol=1e-6)
        # An actual fingertip, not the empty space between the fingers.
        xyz = (sim.map_from_world @ np.r_[sim.data.body("rubber_tip_left").xpos, 1.])[:3]
        data = dict(snapshot(), base=sim.base())
        self.assertEqual(set(arm_state(sim)), {"arm","lift","wrist_yaw"})
        self.assertIsNone(check_adjustment(sim, Lock(), Scene(data), "wrist_yaw", 1.3, Event()))
        self.assertIsNone(check_adjustment(sim, Lock(), Scene(data), "arm", .05, Event()))
        with self.assertRaises(ValueError):
            check_adjustment(sim, Lock(), Scene(data), "wrist_pitch", .1, Event())
        with self.assertRaises(ValueError):
            check_adjustment(sim, Lock(), Scene(data), "lift", 3., Event())
        data["points"] = np.array([xyz + [0.,0.,.18]])
        issue = check_adjustment(sim, Lock(), Scene(data), "lift", 1.05, Event())
        self.assertTrue(0 < issue["fraction"] < 1, issue)
        np.testing.assert_array_equal(sim.data.qpos, qpos)
        sim.goal = True
        with self.assertRaisesRegex(ValueError, "Stop"):
            check_adjustment(sim, Lock(), Scene(data), "wrist_yaw", .4, Event())

    def test_deflection_does_not_hide_stationary_finger_obstacles(self):
        sim = BenchmarkRobot(mujoco.MjModel.from_xml_string(build(catalogue()["T01"])))
        sim.gripper.command(.024)
        sim.gripper.command(.060)  # back off while still squeezing
        self.assertFalse(sim.gripper.hold_enabled)
        slide = sim.data.joint("joint_gripper_slide").qpos
        slide[0] = sim.gripper.control[0]
        self.assertFalse(grip_state(sim))
        slide[0] += .002
        self.assertTrue(grip_state(sim))
        start = arm_state(sim)["lift"]["current"]
        def boxes(model, data, transform):
            z = data.joint("joint_lift").qpos[0]
            return [(part, np.array([0., .04, z]), np.eye(3), np.full(3,.01))]
        def test_point(y, dz, active=True):
            scene = Scene(snapshot([[sim.base()[0], sim.base()[1]+y, start+dz]]))
            scene.grip_active = active
            scene.hand = np.array([[0.,0.,start],[0.,.04,start],[0.,-.04,start],[-.2,0.,start]])
            return check_adjustment(sim, Lock(), scene, "lift", start+.12, Event())
        with patch("stretch_benchmark.navigation_arm.robot_boxes", side_effect=boxes):
            part = "rubber_tip_left"
            self.assertIsNotNone(test_point(.03, .012))
            self.assertIsNotNone(test_point(.03, .012, False))
            self.assertIsNotNone(test_point(.052, .012))
            self.assertIsNotNone(test_point(.03, .075))
            part = "link_wrist_yaw"
            self.assertIsNotNone(test_point(.03, .012))

    def test_escape_only_releases_existing_obstructions(self):
        model = mujoco.MjModel.from_xml_string(build(catalogue()["T01"]))
        sim = BenchmarkRobot(model)
        start = arm_state(sim)["lift"]["current"]
        # Isolate the per-point test with a single box translating at lift height.
        def boxes(model, data, transform):
            z = data.joint("joint_lift").qpos[0]
            return [("rubber_tip_left", np.array([0., 0., z]), np.eye(3), np.full(3, .02))]
        def shift(dz, *offsets):
            points = [[*sim.base()[:2], start + offset] for offset in offsets]
            scene = Scene(snapshot(points))
            return check_adjustment(sim, Lock(), scene, "lift", start+dz, Event())
        with patch("stretch_benchmark.navigation_arm.robot_boxes", side_effect=boxes):
            self.assertIsNone(shift(-.02, .022))
            self.assertIsNone(shift(-.02, .018))
            self.assertIn("endpoint", shift(-.005, .022)["reason"])
            self.assertEqual(shift(.02, .022)["reason"], "moving deeper")
            self.assertEqual(shift(-.02, .022, -.022)["reason"], "moving deeper")
            self.assertEqual(shift(-.05, .022, -.06)["reason"], "new proximity")
            stop = Event()
            stop.set()
            with self.assertRaises(InterruptedError):
                check_adjustment(sim, Lock(), Scene(snapshot()), "lift", start-.02, stop)

    def test_hand_sweep_includes_turn_and_preserves_pad_heights(self):
        hand = np.array([[0., -.4, .67], [-.08, -.4, .66], [.08, -.4, .68], [0., -.2, .67]])
        _, poses = path(np.zeros(3), np.array([0., 0., np.pi/2]), [])
        trace = hand_path(hand, poses)
        np.testing.assert_allclose(trace[0], hand)
        np.testing.assert_allclose(trace[-1, 1:3, :2], [[.4,-.08], [.4,.08]])
        np.testing.assert_allclose(trace[:, 1, 2], .66)
        np.testing.assert_allclose(trace[:, 2, 2], .68)
        self.assertGreater(trace[len(trace)//2, 0, 0], .25)

    def test_arm_actuation_leaves_fingers_and_base_untouched(self):
        robot = Mock()
        robot.client.send_action.return_value = dict(step=1)
        robot._wait.return_value = dict(target_reached=True)
        self.assertTrue(move_arm(robot, "wrist_yaw", 1.))
        robot.client.send_action.assert_called_once_with(dict(travel_arm=dict(wrist_yaw=1.)))

    def test_turn_inside_30mm_does_not_steer_back_to_xy(self):
        ctrl = BaseController()
        for offset in (.007, .026, .0299):
            pose = np.array([offset, 0., 0.])
            goal = np.array([0., 0., np.pi/4])
            ctrl.update_pose_feedback(pose)
            ctrl.update_goal(goal)
            speed, turn = ctrl.compute_control()
            self.assertEqual(speed, 0.)
            self.assertGreater(turn, 0.)
            curve, samples = path(pose, goal, [])
            self.assertEqual(len(curve), 1)
            self.assertTrue(np.allclose(samples[:, :2], pose[:2]))
        ctrl.update_pose_feedback(np.array([.031, 0., 0.]))
        ctrl.update_goal(np.zeros(3))
        self.assertLess(ctrl.compute_control()[0], 0.)

    def test_agent_chooses_distance_and_approximate_stop(self):
        goal = np.array([2., 0., 1.2])
        end, curve, samples, final = segment(np.zeros(3), goal, [], False, flexible=True, stop_short_m=.2)
        self.assertTrue(final)
        self.assertAlmostEqual(end[0], 1.8, delta=.02)
        np.testing.assert_allclose(samples[:,2], 0.)
        end, _, _, final = segment(np.zeros(3), goal, [[.4,.1]], True)
        self.assertFalse(final)
        np.testing.assert_allclose(end[:2], [.4, .1])
        self.assertAlmostEqual(wrap(end[2]-np.pi), np.arctan2(.1, .4))
        _, _, samples, final = segment(np.zeros(3), goal, [], False)
        self.assertTrue(final)
        np.testing.assert_allclose(samples[-1], goal)

    def test_only_destination_exposed(self):
        p = outer_profile()
        self.assertNotIn("move_base", p.tools)
        schema = p.tools["navigate_to"]["schema"]
        self.assertEqual(set(schema["properties"]), {"x","y","yaw","intent","flexible","carrying"})
        self.assertEqual(set(schema["required"]), {"x","y","yaw"})

    def test_speed_changes_and_relaxed_stop_reach_controller(self):
        curve, _ = path(np.zeros(3), np.array([.5,0.,1.2]), [])
        ctrl = BaseController()
        ctrl.update_goal(np.array([.5,0.,1.2]))
        ctrl.follower = Follower(curve, False, True)
        ctrl.update_pose_feedback(np.zeros(3))
        ctrl.speed_limit = .035
        self.assertAlmostEqual(ctrl.compute_control()[0], .035)
        ctrl.speed_limit = .08
        self.assertAlmostEqual(ctrl.compute_control()[0], .08)
        for x in np.arange(.02, .48, .02):
            ctrl.update_pose_feedback(np.array([x,0.,0.]))
            ctrl.compute_control()
        ctrl.update_pose_feedback(np.array([.47,0.,0.]))
        self.assertEqual(ctrl.compute_control(), (0.,0.))
        self.assertTrue(ctrl.is_done())
        ctrl.update_goal(np.array([.5,0.,1.2]))
        ctrl.follower = Follower(curve, False)
        ctrl.follower.index = len(curve)-2
        self.assertGreater(ctrl.compute_control()[0], 0.)
        self.assertFalse(ctrl.is_done())

    def test_turn_ignores_cloud_and_legacy_payload_fields(self):
        data = snapshot([[0.,0.,1.36],[.48,-.48,.93]])
        data.update(name="cup", attached=True, load=np.array([[0.,-.68,.9]]),
                    semantic=data["points"], grasp_status="candidate")
        samples = np.array([[0.,0.,a] for a in np.linspace(0, np.pi/2, 24)])
        self.assertIsNone(Scene(data).check(samples))
        self.assertNotIn("report_grasp", outer_profile().tools)

    def test_floor_sweep_includes_rotation_and_unknown_cells(self):
        poses = np.array([[0.,0.,0.],[0.,0.,np.pi/2]])
        scene = blocked_scene(60, 54)
        hit = scene.check(poses)
        self.assertEqual((hit["blocked"], hit["sample"]), ("occupied floor", 1))
        scene.known[60,54] = False
        self.assertEqual(scene.check(poses)["blocked"], "unknown floor")

    def test_smooth_path_and_invalid_control_points(self):
        curve, sweep = path([0.,0.,0.], [1.,1.,0.], [[1.,0.]])
        self.assertLess(abs(np.diff(curve[:,2])).max(), .1)
        self.assertLess(np.linalg.norm(np.diff(sweep[:,:2], axis=0), axis=1).max(), .019)
        self.assertLess(max(abs(wrap(a)) for a in np.diff(sweep[:,2])), .019)
        self.assertTrue(((curve[:,0]<1) & (curve[:,1]>0)).any())
        with self.assertRaises(ValueError):
            path([0.,0.,0.], [1.,0.,0.], [[np.nan,0.]])

    def test_watchdog_brakes_when_monitor_disappears(self):
        model = mujoco.MjModel.from_xml_string(build(catalogue()["T01"]))
        robot = BenchmarkRobot(model)
        g = [.35,0.,0.]
        curve, _ = path(robot.base(), g, [])
        robot.action(dict(step=1, xyt=g, route=curve.tolist(), reverse=False))
        robot.advance(round(.4/model.opt.timestep))
        self.assertTrue(robot.goal)
        robot.advance(round(.6/model.opt.timestep))
        self.assertFalse(robot.goal)
        np.testing.assert_array_equal(robot.base_command, [0.,0.])
        self.assertLess(robot.base()[0], .12)

    def test_measured_monitor_stops_for_new_obstacle(self):
        robot = Mock(held_target=None)
        robot.navigation_pose.return_value = np.zeros(3)
        nav = Navigator.__new__(Navigator)
        nav.simulation = Mock(goal=True, route_deadline=2., base_command=np.zeros(2))
        nav.simulation.controller.is_done.return_value = False
        nav.lock = Lock()
        nav.file = Mock()
        nav.period = 1.
        data = snapshot()
        data["occupied"][65,60] = True
        nav.scene = Mock(return_value=(np.zeros(3),Scene(data)))
        goal = np.array([1.,0.,0.])
        curve, sweep = path(np.zeros(3), goal, [])
        drive = Drive(goal, curve, sweep, True, dict(reverse=False))
        result = nav.follow(robot, drive, Scene(snapshot()), Event())
        self.assertEqual(result["blocked"], "occupied floor")
        robot.client.send_action.assert_called_with(dict(stop_joints=["base"]))



def extended(points):
    scene = Scene(snapshot(points))
    scene.arm_boxes = [("link_wrist", np.array([0., -.55, .8]), np.eye(3), np.array([.04, .04, .04]))]
    return scene


class PlannerTest(unittest.TestCase):
    goal = np.array([1.6, 0., 0.])

    def test_direct_drive_no_model_or_arm_change(self):
        with TemporaryDirectory() as d:
            nav = Navigator(Path(d), None, None)
            scene = extended([[1., 1., .5]])
            nav.scene = Mock(return_value=(scene.base, scene))
            maps, robot = Mock(), Mock()
            maps.call.return_value = dict(period=1., file="navigation.npz")
            robot.navigation_pose.return_value = self.goal
            nav.follow = Mock(return_value=dict(completed=True, final=True))
            out = nav.run(1, robot, maps, dict(x=1.6, y=0., yaw=0., carrying=True))
            self.assertTrue(out["text"]["arrived"])
            nav.follow.assert_called_once()
            self.assertLess(nav.follow.call_args.args[1].speed, .10)
            maps.call.assert_called_with("navigation_watch", active=False)

    def test_look_once_at_unknown_floor_and_replan(self):
        with TemporaryDirectory() as d:
            nav = Navigator(Path(d), None, None)
            initial = extended([[1., 1., .5]])
            initial.known[75, :] = False
            clear = extended([[1., 1., .5]])
            for observed in (initial, clear):
                maps, robot = Mock(), Mock()
                maps.call.return_value = dict(period=1., file="navigation.npz")
                nav.scene = Mock(side_effect=[(s.base, s) for s in (initial, observed, observed)])
                robot.navigation_pose.return_value = self.goal
                nav.follow = Mock(return_value=dict(completed=True, final=True))
                out = nav.run(1, robot, maps, dict(x=1.6, y=0., yaw=0.))
                self.assertEqual(out["text"]["arrived"], observed is clear)
                robot.aim_at_object.assert_called_once()
                self.assertEqual(nav.follow.call_count, int(observed is clear))

    def test_live_recheck_blocks_new_arm_obstacle(self):
        with TemporaryDirectory() as d:
            nav = Navigator(Path(d), None, None)
            before = extended([[1., 1., .5]])
            after = extended([[.8, -.55, .8]])
            nav.scene = Mock(side_effect=[(s.base, s) for s in (before, after)])
            maps, robot = Mock(), Mock()
            maps.call.return_value = dict(period=1., file="navigation.npz")
            robot.navigation_pose.return_value = before.base
            nav.follow = Mock()
            out = nav.run(1, robot, maps, dict(x=1.6, y=0., yaw=0.))
            self.assertIn("link_wrist", out["text"]["reason"])
            nav.follow.assert_not_called()
            maps.call.assert_called_with("navigation_watch", active=False)

    def test_panoramic_scan_stops_on_first_unsafe_turn(self):
        with TemporaryDirectory() as d:
            nav = Navigator(Path(d), None, None)
            blocked = extended([[.21, -.51, .8]])
            nav.scene = Mock(return_value=(blocked.base, blocked))
            robot, maps = Mock(), Mock()
            robot.look_at.return_value = dict(target_reached=True)
            robot.navigation_pose.return_value = blocked.base
            maps.call.return_value = dict(period=1., file="navigation.npz")
            nav.follow = Mock()
            out = nav.scan(2, robot, maps)["text"]
            self.assertEqual(out["views_mapped"], 0)
            self.assertIn("link_wrist", out["reason"])
            nav.follow.assert_not_called()
            robot.prepare_navigation.assert_not_called()

    def test_bypass_blocked_corridor(self):
        scene = extended([[1., 1., .2]])
        scene.blocked[74:79, 55:65] = True
        route, issue = plan_route(scene.base, self.goal, scene, Event())
        self.assertIsNone(issue)
        self.assertTrue(route.options["via"])
        self.assertIsNone(sweep_issue(scene, route.samples))
        np.testing.assert_allclose(route.samples[-1], self.goal, atol=1e-6)

    def test_unknown_wall_is_not_traversed(self):
        scene = extended([])
        scene.known[75, :] = False
        route, issue = plan_route(scene.base, self.goal, scene, Event())
        self.assertIsNone(route)
        self.assertIn("unknown", issue["blocked"])

    def test_arm_only_obstruction_changes_route(self):
        # Both forward and reverse sweeps intersect a wrist-height shelf.
        scene = extended([[.8, -.55, .8], [.8, .55, .8]])
        route, issue = plan_route(scene.base, self.goal, scene, Event())
        self.assertIsNone(issue)
        self.assertTrue(route.options["via"])
        self.assertIsNone(sweep_issue(scene, route.samples))

    def test_turn_arm_collision_no_drive(self):
        scene = extended([[.39, -.39, .8]])
        route, issue = plan_route(scene.base, np.array([0., 0., np.pi/2]), scene, Event())
        self.assertIsNone(route)
        self.assertEqual(issue["part"], "link_wrist")

    def test_clear_above_low_object(self):
        scene = extended([[.8, -.55, .55]])
        route, issue = plan_route(scene.base, self.goal, scene, Event())
        self.assertFalse(route.options["via"])
        self.assertIsNone(issue)

    def test_cancel_before_search(self):
        stop = Event()
        stop.set()
        scene = extended([])
        with self.assertRaises(InterruptedError):
            plan_route(scene.base, self.goal, scene, stop)
