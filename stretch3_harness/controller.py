"""RPent-side tool dispatch; robot motion is independent of map acquisition."""

from time import time_ns
import zmq

from .rpc import StaleSnapshot
from .prompts import OBSERVATION_TOOLS


class Controller:
    def __init__(self, robot, maps, *, track_carry=False, compare_map=False):
        self.robot = robot
        self.maps = maps
        self.track_carry = track_carry
        self.compare_map = compare_map

    def snapshot(self, wrist_target=None):
        after_ns = None
        check_simulation = getattr(self.robot, "check_simulation", None)
        while True:
            if check_simulation:
                check_simulation()
            try:
                if after_ns is None:
                    self.robot.confirm_standstill()
                    self.robot.held_target = self.maps.call("held_target")["target"]
                    if self.robot.held_target:
                        self.robot.aim_at_object(self.robot.held_target["center"])
                    after_ns = time_ns()
                options = {} if wrist_target is None else {"wrist_target": wrist_target}
                result = self.maps.snapshot(after_ns=after_ns, compare_map=self.compare_map,
                                            include_birdseye=True, **options)
                held = result["text"].get("held_observe")
                self.robot.held_target = ({"name": held["name"], "center": held["center"]}
                                          if held and held["hold"] else None)
                return result
            except (TimeoutError, zmq.Again, StaleSnapshot) as error:
                print(f"[snapshot] Waiting for fresh post-motion images: {error}", flush=True)

    def motion(self, function, **arguments):
        print(f"[motion] Executing {function.__name__}", flush=True)
        result = function(**arguments)
        print(f"[motion] Stopped; target_reached={result['target_reached']}", flush=True)
        return {"text": result, "images": []}

    def execute(self, name, arguments):
        if name == "graspgenx_pick":
            from .graspgenx import pick

            return {"text": pick(self.robot, self.maps, arguments["name"],
                                 candidate_limit=4 if self.compare_map else 1), "images": []}
        if name in OBSERVATION_TOOLS:
            if name == "compare_object":
                result = self.maps.call(name, **arguments, summary_only=True)
                return {"text": result["report"], "images": []}
            if name == "repair_object":
                # Edits refer to the current camera pair, never to a previous round.
                self.maps.call("compare_object", name=arguments["name"], summary_only=True)
            if name == "observe3d" and arguments.get("hold"):
                target = self.maps.call("query_object", name=arguments["name"])["text"]
                if self.track_carry and "grasp_tracking" in target:
                    raise ValueError("Gaze hold requires a stationary object. Inspect the grasp with live views.")
                self.robot.confirm_standstill()
                self.robot.aim_at_object(target["center"])
                arguments = dict(arguments, after_ns=time_ns())
            result = self.maps.observe(name, **arguments)
            if self.robot is not None:
                obj = result["text"]
                if name == "observe3d" and obj.get("hold"):
                    self.robot.held_target = {"name": obj["name"], "center": obj["center"]}
                elif (name == "delete_object" or (name == "observe3d" and "hold" in obj)):
                    if arguments.get("hold") or (self.robot.held_target and self.robot.held_target["name"] == obj["name"]):
                        self.robot.held_target = None
            return result
        if name == "look_at" and self.robot.held_target:
            raise ValueError(f"Head is tracking {self.robot.held_target['name']!r}. Release its observe3d hold before look_at.")
        if name == "move_gripper":
            if self.track_carry and any("open_fraction" in wp for wp in arguments["waypoints"]):
                # Register contact/release at its waypoint, before any subsequent lift or retreat.
                def track(**change):
                    return self.maps.call("grip_change", **change)
                return self.motion(self.robot.follow_gripper_waypoints, on_opening=track, **arguments)
            return self.motion(self.robot.follow_gripper_waypoints, **arguments)
        if name == "look_at":
            return self.motion(self.robot.look_at, **arguments)
        raise ValueError(f"Unknown foreground tool: {name}")
