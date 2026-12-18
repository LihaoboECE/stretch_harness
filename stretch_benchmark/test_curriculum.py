"""Scoring regressions with controlled MuJoCo poses and explicit contact records.

These isolate the acceptance contract; `check curriculum` separately settles the
real Stretch scenes. Neither is a claim about policy success.
"""

from copy import deepcopy
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from .curriculum import (TABLE_Z, TOUCH_VARIANT_VERSION, build, catalogue, contact_patch,
                         dimensions, materialize)
from .curriculum_judge import CurriculumJudge


class Episode:
    def __init__(self, task_id):
        self.task = catalogue()[task_id] if isinstance(task_id, str) else task_id
        self.c = self.task["curriculum"]
        size = dimensions(self.c["shape"])
        geom = (f'type="cylinder" size="{size[0]} {size[2]}"' if self.c["shape"] == "bottle"
                else f'type="box" size="{size[0]} {size[1]} {size[2]}"')
        obstacles = "".join(f'<geom name="obstacle_{i}" type="box" size=".02 .02 .02" pos="2 2 2"/>'
                            for i in range(len(self.c.get("obstacles", []))))
        self.model = mujoco.MjModel.from_xml_string(f'''<mujoco><worldbody>
            <geom name="training_table" type="box" size="1 1 .025" pos="0 -.7 {TABLE_Z-.025}"/>
            <body name="target" pos="{self.c['start'][0]} {self.c['start'][1]} {TABLE_Z+size[2]-.0001}"><freejoint/>
                <geom name="target_collision" {geom} mass=".12"/></body>
            <body name="base_link" pos="0 1 1"><geom name="palm" size=".02"/>
                <body name="link_gripper_finger_left"><geom name="left_finger" size=".01"/>
                    <body name="rubber_tip_left"><geom name="left_pad" size=".01"/></body></body>
                <body name="link_gripper_finger_right"><geom name="right_finger" size=".01"/>
                    <body name="rubber_tip_right"><geom name="right_pad" size=".01"/></body></body>
            </body>{obstacles}</worldbody></mujoco>''')
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)
        self.judge = CurriculumJudge(self.task, self.model, self.data)

    def pose(self, position, quat=None):
        self.data.qpos[:3] = position
        if quat is not None:
            self.data.qpos[3:7] = quat
        mujoco.mj_forward(self.model, self.data)

    def contact(self, part="left_pad", local=None):
        if local is None:
            local = [0, dimensions(self.c["shape"])[1], 0]
        body = self.data.body("target")
        point = body.xpos+body.xmat.reshape(3, 3) @ np.array(local)
        return SimpleNamespace(geom1=self.model.geom("target_collision").id,
                               geom2=self.model.geom(part).id, dist=-.0001, pos=point)

    def sample(self, contacts=(), seconds=.02):
        self.data.time += seconds
        records = list(self.data.contact)+list(contacts)
        self.judge.sample(SimpleNamespace(time=self.data.time, body=self.data.body,
                                         qvel=self.data.qvel, contact=records))

    def wait(self, contacts=(), steps=28):
        for _ in range(steps):
            self.sample(contacts)

    def goal(self, quat=None):
        if quat is not None:
            self.pose(self.data.qpos[:3], quat)
        rotation = self.data.body("target").xmat.reshape(3, 3)
        lower, _ = self.judge.bounds(np.zeros(3), rotation)
        self.pose([*self.c["destination"], TABLE_Z-lower[2]-.0001])

    def lift(self):
        self.pose([*self.c["start"], .98])
        self.sample([self.contact("left_pad"), self.contact("right_pad")])


class CurriculumTests(unittest.TestCase):
    def test_catalogue_and_disjoint_splits(self):
        tasks = catalogue()
        self.assertEqual(len(tasks), 26)
        for task in tasks.values():
            positions = {tuple(materialize(task, split, i)["curriculum"]["start"])
                         for split in ("train", "test") for i in range(10)}
            self.assertEqual(len(positions), 20)
            self.assertNotIn(tuple(task["curriculum"]["start"]), positions)
            self.assertEqual(materialize(task, "test", 3), materialize(task, "test", 3))

    def test_touch_then_withdraw(self):
        e = Episode("C11-03")
        e.wait([e.contact()], steps=7)
        self.assertFalse(e.judge.report()["success"])
        e.wait()
        self.assertTrue(e.judge.report()["success"])

    def test_touch_variants_cover_five_faces_and_distinct_in_face_positions(self):
        for number in range(1, 6):
            task = catalogue()[f"C11-{number:02d}"]
            self.assertNotIn("face", task["curriculum"]["touch"])
            signatures = set()
            for split in ("train", "test"):
                faces = []
                for variant in range(10):
                    c = materialize(task, split, variant)["curriculum"]
                    rule = c["touch"]
                    self.assertEqual(c["version"], TOUCH_VARIANT_VERSION)
                    faces.append(rule["face"])
                    signatures.add((rule["face"], *rule["offset"]))
                    center, axis, _, half = contact_patch(c["shape"], rule)
                    size = dimensions(c["shape"])
                    self.assertAlmostEqual(abs(center[axis]), size[axis])
                    for i in range(3):
                        if i != axis:
                            self.assertLessEqual(abs(center[i])+half[i], size[i])
                self.assertEqual(set(faces), {"near", "top", "far", "x_positive", "x_negative"})
                self.assertTrue(all(faces.count(face) == 2 for face in set(faces)))
            self.assertEqual(len(signatures), 20)

    def test_touch_variant_marker_and_contact_judge_agree(self):
        task = catalogue()["C11-05"]
        for variant in range(10):
            current = materialize(task, "train", variant)
            rule = current["curriculum"]["touch"]
            center, axis, sign, half = contact_patch("box", rule)
            visual = ET.fromstring(build(current)).find(".//geom[@name='contact_patch']")
            visible_center = np.fromstring(visual.get("pos"), sep=" ")
            surface_center = visible_center.copy()
            surface_center[axis] -= sign * .0002
            np.testing.assert_allclose(surface_center, center, atol=1e-9)
            np.testing.assert_allclose(np.fromstring(visual.get("size"), sep=" "), half)
            self.assertEqual(visual.get("contype"), "0")
            outside = list(center)
            tangent = next(i for i in range(3) if i != axis)
            outside[tangent] += rule["width"]/2 + .001
            other_face = list(center)
            other_face[axis] *= -1
            for label, point, success in (("inside", center, True), ("outside", outside, False),
                                          ("opposite_face", other_face, False)):
                with self.subTest(variant=variant, contact=label):
                    e = Episode(current)
                    e.wait([e.contact(local=point)], steps=7)
                    e.wait()
                    self.assertEqual(e.judge.report()["success"], success)
                    self.assertEqual("wrong_contact" in e.judge.violations, not success)
            e = Episode(current)
            angle = .3
            rotation = np.array([[math.cos(angle), -math.sin(angle), 0],
                                 [math.sin(angle), math.cos(angle), 0], [0, 0, 1]])
            position = np.array([.1, -.7, .8])
            self.assertTrue(e.judge.allowed(e.model.body("rubber_tip_left").id,
                position + rotation @ center, position, rotation, rule))

    def test_proximity_is_not_contact(self):
        e = Episode("C11-03")
        contact = e.contact()
        contact.dist = .0001
        e.wait([contact])
        e.wait()
        self.assertEqual(e.judge.touch_seconds, 0)
        self.assertFalse(e.judge.report()["success"])

    def test_wrong_part_and_wrong_region(self):
        for part, local in (("right_pad", None), ("left_finger", None), ("left_pad", [.02, .025, 0])):
            with self.subTest(part=part, local=local):
                e = Episode("C11-05")
                e.sample([e.contact(part, local)])
                e.wait([e.contact()], steps=7)
                e.wait()
                self.assertIn("wrong_contact", e.judge.violations)
                self.assertFalse(e.judge.report()["success"])

    def test_displacement_and_rotation_cannot_be_undone(self):
        for translation, quat in (([.006, 0, 0], [1, 0, 0, 0]),
                                  ([0, 0, 0], [math.cos(.04), 0, 0, math.sin(.04)])):
            e = Episode("C11-01")
            initial = e.data.qpos[:3].copy()
            e.pose(initial+translation, quat)
            e.sample()
            e.pose(initial, [1, 0, 0, 0])
            e.wait([e.contact()], steps=7)
            e.wait()
            self.assertIn("object_disturbed", e.judge.violations)
            self.assertFalse(e.judge.report()["success"])

    def test_free_transfer_needs_no_lift(self):
        e = Episode("C12-01")
        e.goal()
        e.wait()
        self.assertFalse(e.judge.lifted)
        self.assertTrue(e.judge.report()["success"])

    def test_held_or_unstable_object_is_not_complete(self):
        e = Episode("C12-01")
        e.goal()
        e.wait([e.contact()])
        self.assertFalse(e.judge.report()["success"])
        e.data.qvel[0] = .04
        e.wait()
        self.assertFalse(e.judge.report()["success"])
        e.data.qvel[:] = 0
        e.wait()
        self.assertTrue(e.judge.report()["success"])

    def test_entire_object_must_fit(self):
        e = Episode("C12-03")
        e.goal()
        p = e.data.qpos[:3].copy()
        p[0] += .02  # Center inside; edge outside.
        e.pose(p)
        e.wait()
        self.assertFalse(e.judge.report()["checks"]["position"])

    def test_axial_symmetry_and_directed_cap(self):
        e = Episode("C13-02")
        e.goal([0, 0, 0, 1])  # Spin around bottle axis is allowed.
        e.wait()
        self.assertTrue(e.judge.report()["success"])
        e = Episode("C13-04")
        e.goal([math.sqrt(.5), 0, -math.sqrt(.5), 0])
        e.wait()
        self.assertFalse(e.judge.report()["checks"]["final_orientation"])
        e.goal([math.sqrt(.5), 0, math.sqrt(.5), 0])
        e.wait()
        self.assertTrue(e.judge.report()["success"])

    def test_push_contact_and_support_are_process_constraints(self):
        for violation in ("wrong_contact", "lift"):
            e = Episode("C14-03")
            if violation == "wrong_contact":
                e.sample([e.contact("right_pad")])
            else:
                e.lift()
            e.goal()
            e.wait()
            self.assertFalse(e.judge.report()["checks"]["method"])
            self.assertFalse(e.judge.report()["success"])
        e = Episode("C14-03")
        e.sample([e.contact()])
        e.goal()
        e.wait()
        self.assertTrue(e.judge.report()["success"])

    def test_grasp_requires_both_pads_in_band_during_flight(self):
        for mode in ("correct", "single", "outside_band"):
            e = Episode("C14-04")
            e.pose([0, -.65, .98])
            contacts = [e.contact()]
            if mode != "single":
                contacts.append(e.contact("right_pad", [0, -.025, .04 if mode == "outside_band" else 0]))
            e.sample(contacts)
            e.goal()
            e.wait()
            self.assertEqual(e.judge.report()["success"], mode == "correct")

    def test_waypoint_is_required(self):
        for visit in (False, True):
            e = Episode("C15-01")
            e.lift()
            if visit:
                e.pose(e.c["waypoints"][0][:3])
                e.sample([e.contact()])
            e.goal()
            e.wait()
            self.assertEqual(e.judge.report()["success"], visit)

    def test_bad_flight_orientation_remains_a_failure(self):
        e = Episode("C15-02")
        e.pose([0, -.65, .98], [math.sqrt(.5), 0, math.sqrt(.5), 0])
        e.sample([e.contact()])
        e.goal([1, 0, 0, 0])
        e.wait()
        self.assertTrue(e.judge.report()["checks"]["position"])
        self.assertFalse(e.judge.report()["success"])
        self.assertIn("flight_orientation", e.judge.violations)

    def test_lifting_then_pushing_or_dropping_is_not_airborne_transport(self):
        for mode in ("land_before_goal", "drop"):
            e = Episode("C15-02")
            initial = e.data.qpos[:3].copy()
            e.lift()
            if mode == "land_before_goal":
                e.pose(initial)
            e.sample()
            e.goal()
            e.wait()
            self.assertFalse(e.judge.report()["checks"]["transport"])
            self.assertFalse(e.judge.report()["success"])

    def test_path_violation_remains_a_failure(self):
        for y in (-.65, -.85):
            e = Episode("C15-03")
            e.pose([.08, y, .96])
            e.sample([e.contact()])
            e.goal()
            e.wait()
            self.assertEqual(e.judge.report()["success"], y == -.65)

    def test_robot_and_object_obstacle_contacts(self):
        for name in ("target_collision", "palm"):
            e = Episode("C15-04")
            c = SimpleNamespace(geom1=e.model.geom(name).id, geom2=e.model.geom("obstacle_0").id,
                                pos=np.array([0, 0, 0]), dist=-.001)
            e.sample([c])
            e.lift()
            e.pose(e.c["waypoints"][0][:3])
            e.sample([e.contact()])
            e.goal()
            e.wait()
            self.assertIn("obstacle_contact", e.judge.violations)
            self.assertFalse(e.judge.report()["success"])

    def test_waypoint_order(self):
        e = Episode("C15-05")
        e.lift()
        for i in (1, 0, 1):
            e.pose(e.c["waypoints"][i][:3])
            e.sample([e.contact()])
        e.goal()
        e.wait()
        self.assertIn("waypoint_order", e.judge.violations)
        self.assertFalse(e.judge.report()["success"])

    def test_waypoint_attitude(self):
        e = Episode("C15-06")
        e.lift()
        e.pose(e.c["waypoints"][0][:3])
        e.sample([e.contact()])
        self.assertEqual(e.judge.next_waypoint, 0)
        e.pose(e.c["waypoints"][0][:3], [math.cos(math.pi/12), 0, math.sin(math.pi/12), 0])
        e.sample([e.contact()])
        self.assertEqual(e.judge.next_waypoint, 1)
        e.pose(e.c["waypoints"][1][:3], [1, 0, 0, 0])
        e.sample([e.contact()])
        e.goal()
        e.wait()
        self.assertTrue(e.judge.report()["success"])

    def test_test_scenes_keep_all_geometry_on_table(self):
        for task in catalogue().values():
            for split in ("train", "test"):
                for variant in range(10):
                    c = materialize(task, split, variant)["curriculum"]
                    for point, extent in ((c["start"], dimensions(c["shape"])[:2]),
                                          (c["destination"], c["goal_half"])):
                        self.assertTrue(np.all(np.array(point)-extent >= [-.47, -1.07]))
                        self.assertTrue(np.all(np.array(point)+extent <= [.67, -.47]))


if __name__ == "__main__":
    unittest.main()
