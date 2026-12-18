"""Physical, phase-aware scoring for the single-object curriculum."""

import json
import math

import numpy as np

from .curriculum import TABLE_Z, contact_patch, dimensions


def angle_degrees(a, b):
    return math.degrees(math.acos(float(np.clip(np.dot(a, b), -1, 1))))


def axis_error(rotation, rule):
    axis = rotation[:, 2]
    return math.degrees(math.asin(min(1., abs(float(axis[2]))))) if rule.get("horizontal") else angle_degrees(axis, rule["direction"])


def distance_to_path(point, points):
    distances = []
    for a, b in zip(points, points[1:]):
        a, b = np.asarray(a), np.asarray(b)
        delta = b-a
        u = np.clip(np.dot(point-a, delta)/np.dot(delta, delta), 0., 1.)
        distances.append(np.linalg.norm(point-(a+u*delta)))
    return float(min(distances))


class CurriculumJudge:
    # The runner samples this judge after every physics step; trace output is 50 Hz.
    per_physics_step = True

    def __init__(self, task, model, data, trace=None):
        self.task, self.model, self.trace = task, model, trace
        self.c = task["curriculum"]
        self.target = model.body("target").id
        self.target_geom = model.geom("target_collision").id
        self.table = model.geom("training_table").id
        self.obstacles = {model.geom(f"obstacle_{i}").id for i in range(len(self.c.get("obstacles", [])))}
        self.robot_root = model.body("base_link").id
        self.parts = {}
        for name, roots in dict(finger=["link_gripper_finger_left", "link_gripper_finger_right"],
                                left_finger=["link_gripper_finger_left"], left_pad=["rubber_tip_left"],
                                pads=["rubber_tip_left", "rubber_tip_right"]).items():
            root_ids = {model.body(root).id for root in roots}
            self.parts[name] = {i for i in range(model.nbody) if self.descends_from(i, root_ids)}
        self.pad_ids = {model.body(name).id for name in ("rubber_tip_left", "rubber_tip_right")}
        self.initial = data.body("target").xpos.copy()
        self.initial_rotation = data.body("target").xmat.reshape(3, 3).copy()
        self.start = self.last_time = float(data.time)
        self.next_trace = 0.
        self.events = []
        self.violations = set()
        self.started, self.done, self.damaged = set(), set(), set()
        self.touch_seconds = 0.
        self.previous_touch = False
        self.lifted = False
        self.previous_airborne = False
        self.next_waypoint = 0
        self.stable_since = None
        self.max_displacement = self.max_rotation = self.max_flight_error = self.max_path_error = 0.
        self.checks = {}
        self.sample(data)
        if not self.supported or np.linalg.norm(self.initial[:2]-self.c["start"]) > .005:
            raise ValueError(f"{task['id']}: target did not settle at its specified table start")

    def descends_from(self, body, roots):
        while body:
            if body in roots:
                return True
            body = self.model.body_parentid[body]
        return False

    def event(self, t, event, **details):
        self.events.append(dict(t=round(t, 6), event=event, **details))

    def violate(self, t, key):
        if key not in self.violations:
            self.violations.add(key)
            self.event(t, "violation", constraint=key)

    def allowed(self, other_body, point, position, rotation, rule):
        if other_body not in self.parts[rule["part"]]:
            return False
        local = rotation.T @ (point-position)
        if "width" in rule:
            center, axis, _, half = contact_patch(self.c["shape"], rule)
            delta = np.abs(local - center)
            return (delta[axis] <= .002 and
                    all(delta[i] <= half[i] for i in range(3) if i != axis))
        if "band" in rule:
            return abs(local[2]) <= rule["band"]
        return True

    def bounds(self, position, rotation):
        size = np.asarray(dimensions(self.c["shape"]))
        if self.c["shape"] == "bottle":
            axis = rotation[:, 2]
            extent = size[0]*np.sqrt(np.maximum(0., 1-axis**2)) + size[2]*np.abs(axis)
        else:
            extent = np.abs(rotation) @ size
        return position-extent, position+extent

    def sample(self, data):
        now = float(data.time)
        dt, t = now-self.last_time, now-self.start
        self.last_time = now
        c, model = self.c, self.model
        position = data.body("target").xpos.copy()
        rotation = data.body("target").xmat.reshape(3, 3)
        lower, upper = self.bounds(position, rotation)
        robot_contacts = []
        finger_bodies = set()
        self.supported = False
        for contact in data.contact:
            if contact.dist > 0:
                continue
            a, b = int(contact.geom1), int(contact.geom2)
            if self.obstacles.intersection((a, b)):
                other = b if a in self.obstacles else a
                if other == self.target_geom or self.descends_from(model.geom_bodyid[other], {self.robot_root}):
                    self.violate(t, "obstacle_contact")
            if self.target_geom not in (a, b):
                continue
            other = b if a == self.target_geom else a
            if other == self.table:
                self.supported = True
            other_body = model.geom_bodyid[other]
            if self.descends_from(other_body, {self.robot_root}):
                robot_contacts.append((other_body, np.asarray(contact.pos)))
                if other_body in self.parts["finger"]:
                    finger_bodies.add(other_body)
        displacement = float(np.linalg.norm(position-self.initial))
        relative = rotation @ self.initial_rotation.T
        rotation_deg = math.degrees(math.acos(float(np.clip((np.trace(relative)-1)/2, -1, 1))))
        self.max_displacement = max(self.max_displacement, displacement)
        self.max_rotation = max(self.max_rotation, rotation_deg)
        if (robot_contacts or displacement > .002) and not self.started:
            self.started.add("target")
            self.event(t, "first_handled")
        airborne = not self.supported
        if airborne and lower[2] >= TABLE_Z+.02 and finger_bodies and not self.lifted:
            self.lifted = True
            self.event(t, "lifted_with_gripper")
        checks = {}
        if "touch" in c:
            rule = c["touch"]
            allowed = [self.allowed(b, point, position, rotation, rule) for b, point in robot_contacts]
            if any(not value for value in allowed):
                self.violate(t, "wrong_contact")
            touching = bool(allowed) and all(allowed)
            # Count intervals with contact at both endpoints, not isolated snapshots.
            if touching and self.previous_touch:
                self.touch_seconds += dt
            self.previous_touch = touching
            if self.max_displacement > c["max_displacement"] or self.max_rotation > c["max_rotation_deg"]:
                self.violate(t, "object_disturbed")
            checks.update(contact=self.touch_seconds+1e-9 >= rule["dwell_s"] and "wrong_contact" not in self.violations,
                          undisturbed="object_disturbed" not in self.violations)
        else:
            goal, half = np.asarray(c["destination"]), np.asarray(c["goal_half"])
            checks["position"] = bool(np.all(lower[:2] >= goal-half) and np.all(upper[:2] <= goal+half))
        if "final_axis" in c:
            checks["final_orientation"] = axis_error(rotation, c["final_axis"]) <= c["final_axis"]["tolerance_deg"]
        if "method" in c:
            rule = c["method"]
            if any(not self.allowed(b, point, position, rotation, rule) for b, point in robot_contacts):
                self.violate(t, "wrong_method_contact")
            if rule["kind"] == "push":
                if airborne:
                    self.violate(t, "push_lost_support")
                checks["method"] = bool(self.started) and not self.violations.intersection(("wrong_method_contact", "push_lost_support"))
            else:
                if airborne and not self.pad_ids <= finger_bodies:
                    self.violate(t, "grasp_lost_in_flight")
                checks["method"] = self.lifted and not self.violations.intersection(("wrong_method_contact", "grasp_lost_in_flight"))
        if c.get("airborne"):
            checks["lift"] = self.lifted
            if airborne and not finger_bodies:
                self.violate(t, "carry_lost_in_flight")
            if self.lifted and self.previous_airborne and self.supported and not checks["position"]:
                self.violate(t, "landed_before_goal")
            checks["transport"] = self.lifted and not self.violations.intersection(("carry_lost_in_flight", "landed_before_goal"))
        if "flight_axis" in c:
            if airborne:
                error = axis_error(rotation, c["flight_axis"])
                self.max_flight_error = max(self.max_flight_error, error)
                if error > c["flight_axis"]["tolerance_deg"]:
                    self.violate(t, "flight_orientation")
            checks["flight_orientation"] = self.lifted and "flight_orientation" not in self.violations
        if "waypoints" in c:
            if airborne and finger_bodies:
                for i, point in enumerate(c["waypoints"]):
                    if np.linalg.norm(position-point[:3]) <= point[3]:
                        if i > self.next_waypoint:
                            self.violate(t, "waypoint_order")
                        elif i == self.next_waypoint and ("waypoint_axes" not in c or
                                axis_error(rotation, c["waypoint_axes"][i]) <= c["waypoint_axes"][i]["tolerance_deg"]):
                            self.next_waypoint += 1
                            self.event(t, "waypoint_reached", index=i)
            checks["waypoints"] = self.next_waypoint == len(c["waypoints"]) and "waypoint_order" not in self.violations
        if "corridor" in c:
            if airborne:
                error = distance_to_path(position, c["corridor"]["points"])
                self.max_path_error = max(self.max_path_error, error)
                if error > c["corridor"]["radius"]:
                    self.violate(t, "path_corridor")
            checks["path"] = self.lifted and "path_corridor" not in self.violations
        if self.obstacles:
            checks["obstacles"] = "obstacle_contact" not in self.violations
        adr = model.body("target").dofadr[0]
        velocity = data.qvel[adr:adr+6]
        released = self.supported and not robot_contacts
        slow = np.linalg.norm(velocity[:3]) < c["linear_speed"] and np.linalg.norm(velocity[3:]) < c["angular_speed"]
        # Stability is meaningful only after the spatial/contact requirements are met.
        valid = released and slow and all(checks.values()) and not self.violations
        if valid:
            if self.stable_since is None:
                self.stable_since = now
        else:
            self.stable_since = None
        checks["released_stable"] = bool(self.stable_since is not None and now-self.stable_since+1e-9 >= c["settle_s"])
        self.checks = {key: bool(value) for key, value in checks.items()}
        done = all(self.checks.values()) and not self.violations
        if done and not self.done:
            self.event(t, "completed")
        elif self.done and not done:
            self.event(t, "completion_lost")
        self.done = {"target"} if done else set()
        self.previous_airborne = airborne
        if self.trace is not None and t+1e-9 >= self.next_trace:
            self.next_trace = t+.02
            self.trace.write(json.dumps(dict(t=round(t, 6), position=position.tolist(),
                quaternion=data.body("target").xquat.tolist(), supported=self.supported,
                gripper_contacts=len(robot_contacts), checks=self.checks))+"\n")

    def report(self):
        return dict(task=self.task["id"], success=bool(self.done),
                    score=round(100*sum(self.checks.values())/len(self.checks), 2),
                    checks=dict(self.checks), violations=sorted(self.violations), placed=sorted(self.done),
                    curriculum={key: self.c[key] for key in ("version", "level", "split", "variant")},
                    metrics=dict(contact_s=round(self.touch_seconds, 6),
                        max_displacement_m=round(self.max_displacement, 6), max_rotation_deg=round(self.max_rotation, 6),
                        lifted=self.lifted, waypoints_reached=self.next_waypoint,
                        max_flight_error_deg=round(self.max_flight_error, 6), max_path_error_m=round(self.max_path_error, 6)))
