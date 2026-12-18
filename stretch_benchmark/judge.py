"""Score physical placements and precedence from the simulator side only."""

from itertools import combinations

import mujoco
import numpy as np
from scipy.spatial import ConvexHull

from .world import SLOTS, ZONES, source_surface


def create_judge(task, model, data, *, trace=None):
    if "curriculum" in task:
        from .curriculum_judge import CurriculumJudge
        return CurriculumJudge(task, model, data, trace=trace)
    return Judge(task, model, data)


class Judge:
    def __init__(self, task, model, data):
        self.task = task
        self.model = model
        self.items = {o["id"]: o for o in task["objects"]}
        self.ids = {model.body(k).id: k for k in self.items}
        self.initial = {k: data.body(k).xpos.copy() for k in self.items}
        self.initial_rotation = {k: data.body(k).xmat.copy() for k in self.items}
        self.vertices = {}
        self.fingers = set()
        for i in range(model.nbody):
            parent = i
            while parent:
                if model.body(parent).name.startswith("link_gripper_finger"):
                    self.fingers.add(i)
                    break
                parent = model.body_parentid[parent]
        for body_id, k in self.ids.items():
            verts = []
            for i in np.where(model.geom_bodyid == body_id)[0]:
                if model.geom_contype[i] == 0 and model.geom_conaffinity[i] == 0:
                    continue
                mesh = model.geom_dataid[i]
                start = model.mesh_vertadr[mesh]
                local = model.mesh_vert[start:start+model.mesh_vertnum[mesh]]
                rot = np.empty(9)
                mujoco.mju_quat2Mat(rot, model.geom_quat[i])
                verts.extend(local @ rot.reshape(3,3).T + model.geom_pos[i])
            verts = np.asarray(verts)
            self.vertices[k] = verts[ConvexHull(verts).vertices]
        self.start = float(data.time)
        self.stable_since = {}
        self.started = set()
        self.lifted = set()
        self.damaged = set()
        self.events = []
        self.stages = sorted({o["stage"] for o in self.items.values() if "stage" in o})
        self.violations = set()
        self.done = set()
        self.sample(data)
        for k, obj in self.items.items():
            xy = SLOTS[obj["source"]][obj["slot"]]
            if (np.linalg.norm(self.initial[k][:2]-xy) > .065 or
                    source_surface(obj)[1] not in self.supports[k]):
                raise ValueError(f"{task['id']} unstable spawn: {k} at {self.initial[k]} on {self.supports[k]}")

    def event(self, t, event, item):
        self.events.append(dict(t=round(t, 3), event=event, item=item))

    def sample(self, data):
        t = float(data.time) - self.start
        self.supports = {k: set() for k in self.items}
        supported = set()
        touching = set()
        robot_contact = set()
        robot_root = self.model.body("base_link").id
        for contact in data.contact:
            if contact.dist > .0015:
                continue
            for a,b in ((contact.geom1,contact.geom2), (contact.geom2,contact.geom1)):
                k = self.ids.get(self.model.geom_bodyid[a])
                if k is None:
                    continue
                other = self.model.geom_bodyid[b]
                self.supports[k].add(self.model.geom(b).name)
                if other in self.fingers:
                    touching.add(k)
                if self.model.body_rootid[other] == robot_root:
                    robot_contact.add(k)
                else:
                    supported.add(k)

        previous = self.done.copy()
        self.done.clear()
        newly_handled = []
        p = {k:data.body(k).xpos for k in self.items}
        condition = self.task.get("condition", {})
        for k, obj in self.items.items():
            moved = np.linalg.norm(p[k]-self.initial[k]) > .03
            rot = data.body(k).xmat.reshape(3,3)
            if "protect" in obj:
                rotated = np.trace(rot @ self.initial_rotation[k].reshape(3,3).T) < 1+2*np.cos(np.deg2rad(20))
                if (moved or rotated or k in touching) and k not in self.damaged:
                    self.damaged.add(k)
                    self.event(t, "protected_disturbed", k)
                continue
            if k not in self.started and (k in touching or moved):
                self.started.add(k)
                newly_handled.append(k)
                self.event(t, "first_handled", k)
            if k in touching and k not in supported and p[k][2] > self.initial[k][2]+.018 and k not in self.lifted:
                self.lifted.add(k)
                self.event(t, "lifted_with_gripper", k)
            x,y,w,d,_,support = ZONES[obj["goal"]]
            hull = self.vertices[k] @ rot.T + p[k]
            margin = .010 if obj["goal"] in ("blue","gray","yellow","recycle") else 0.
            inside = (np.abs(hull[:,:2]-[x,y]) <= [w-margin,d-margin]).all()
            valid = k in self.lifted and inside and support in self.supports[k] and k not in robot_contact
            if condition.get("horizontal") == k:
                axis = np.argmax(np.ptp(self.vertices[k], axis=0))
                valid &= abs(rot[2,axis]) <= np.sin(np.deg2rad(15))
            if "near" in condition and k == condition["near"][0]:
                valid &= np.linalg.norm(p[k][:2]-p[condition["near"][1]][:2]) <= .20
            if "between" in condition and k == condition["between"][0]:
                _,a,b = condition["between"]
                delta = p[b][:2]-p[a][:2]
                u = np.dot(p[k][:2]-p[a][:2],delta)/max(np.dot(delta,delta),1e-10)
                valid &= .2 <= u <= .8 and np.linalg.norm(p[k][:2]-(p[a][:2]+u*delta)) <= .07
            if "left_to_right" in condition:
                valid &= all(p[a][0]+.025 < p[b][0] for a,b in combinations(condition["left_to_right"],2))
            adr = self.model.body(k).dofadr[0]
            v = data.qvel[adr:adr+6]
            valid &= np.linalg.norm(v[:3]) < .03 and np.linalg.norm(v[3:]) < .35
            if valid:
                since = self.stable_since.setdefault(k, t)
                if t-since >= .30:
                    self.done.add(k)
            else:
                self.stable_since.pop(k, None)
        for k in sorted(self.done-previous):
            self.event(t, "placed", k)
        for k in sorted(previous-self.done):
            self.event(t, "placement_lost", k)
        for k in newly_handled:
            for boundary in self.stages[:-1]:
                if self.items[k]["stage"] <= boundary or boundary in self.violations:
                    continue
                prerequisites = {j for j,v in self.items.items() if v.get("stage",999) <= boundary}
                if not prerequisites <= (previous & self.done):
                    self.violations.add(boundary)
                    self.event(t, "started_before_stage_complete", boundary)

    def report(self):
        targets = {k for k,v in self.items.items() if "goal" in v}
        protected = set(self.items)-targets
        final = (len(self.done)+len(protected-self.damaged))/len(self.items)
        passed = []
        for stage, successor in zip(self.stages, self.stages[1:]):
            later = {k for k,v in self.items.items() if v.get("stage") == successor}
            passed.append(stage not in self.violations and later <= self.done and
                          all(k in self.done for k,v in self.items.items() if v.get("stage",999) <= stage))
        order = sum(passed)/len(passed) if passed else None
        return dict(task=self.task["id"], success=self.done == targets and not self.damaged and all(passed),
                    score=round(100*(final if order is None else .7*final+.3*order),2),
                    final_fraction=final, order_fraction=order, placed=sorted(self.done),
                    disturbed=sorted(self.damaged), violated_after_stages=sorted(self.violations))
