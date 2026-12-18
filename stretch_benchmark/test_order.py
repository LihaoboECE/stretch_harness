"""Exercise the physical judge with controlled MjData observations, without a policy."""

from types import SimpleNamespace
import unittest

import mujoco
import numpy as np

from .robot import BenchmarkRobot
from .judge import Judge
from .world import build, catalogue, ZONES


class PhysicalOrderFixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.task = catalogue()[cls.task_id]
        cls.model = mujoco.MjModel.from_xml_string(build(cls.task))
        cls.robot = BenchmarkRobot(cls.model)

    def evaluate(self, order, early=None, held_only=False):
        model = self.model
        data = mujoco.MjData(model)
        data.qpos[:] = self.robot.data.qpos
        mujoco.mj_forward(model, data)
        judge = Judge(self.task, model, data)
        finger_geom = next(i for i,b in enumerate(model.geom_bodyid) if b in judge.fingers)

        def move(item, xyz):
            addr = model.jnt_qposadr[model.body(item).jntadr[0]]
            data.qpos[addr:addr+3] = xyz
            mujoco.mj_forward(model, data)

        def sample(item=None):
            data.time += .02
            contacts = list(data.contact)
            if item:
                contacts.append(SimpleNamespace(geom1=model.body(item).geomadr[0],
                                                geom2=finger_geom, dist=0.))
            judge.sample(SimpleNamespace(body=data.body, qvel=data.qvel, time=data.time, contact=contacts))

        if early:
            sample(early)
        for k in order:
            obj = judge.items[k]
            start = judge.initial[k]
            move(k, start+[0.,0.,.10])
            sample(k)
            x,y,_,_,z,_ = ZONES[obj["goal"]]
            # Two objects share the table. Keep their collision hulls apart.
            offset = -.2 if k in ("croissant_1","milk_1") else 0.
            dx = .16 if obj["goal"] == "blue" and obj["category"] == "spray" else 0.
            bottom = (judge.vertices[k] @ data.body(k).xmat.reshape(3,3).T)[:,2].min()
            move(k, [x+dx,y+offset,z-bottom-.0006])
            for _ in range(20):
                sample(k if held_only else None)
        return judge.report()

class OrderTest(PhysicalOrderFixture):
    task_id = "T41"

    def test_same_stage_permutations(self):
        order = ["can_1","water_bottle_1","croissant_1","coffee_cup_1"]
        self.assertEqual(self.evaluate(order)["score"], 100.)

    def test_early_pick_or_touch_cannot_be_repaired(self):
        order = ["water_bottle_1","can_1","coffee_cup_1","croissant_1"]
        for result in (self.evaluate(order, early="coffee_cup_1"), self.evaluate(order[::-1])):
            self.assertEqual(result["final_fraction"], 1.)
            self.assertEqual(result["score"], 70.)
            self.assertFalse(result["success"])

    def test_contact_with_gripper_does_not_count_as_release(self):
        self.assertEqual(self.evaluate(["water_bottle_1"], held_only=True)["placed"], [])


class ThreeStageTest(PhysicalOrderFixture):
    task_id = "T50"

    def test_boundaries_are_scored_independently(self):
        order = ["can_1","water_bottle_1","spray_1","sponge_1","coffee_cup_1","milk_1"]
        self.assertTrue(self.evaluate(order)["success"])
        self.assertEqual(self.evaluate(order, early="sponge_1")["score"], 85.)
        self.assertEqual(self.evaluate(order, early="milk_1")["score"], 70.)
        self.assertEqual(self.evaluate(order[:4])["order_fraction"], .5)


if __name__ == "__main__":
    unittest.main()
