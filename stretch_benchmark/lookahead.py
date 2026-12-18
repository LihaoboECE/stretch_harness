"""One speculative outer decision per wrist task. No robot or execution tools."""
import asyncio
import json
from math import dist, remainder, tau

from pydantic_ai import BinaryContent
from rpent.planner.request_log import RecordingModel
from stretch3_harness.compact_context import compact
from .dual_agent import request, tool, TEXT, XYZ, parse


PROMPT = """You are the outer Stretch operator preparing the step AFTER the pending wrist
goal succeeds. Save one short conditional next step and what to verify first. No execution.
Use known destinations and previous stops. For navigation supply absolute base [x,y,yaw]
in map metres and radians for route checking, not the object center. Arm extends right.
For a known local motion you may draft absolute map gripper waypoints. Never guess an
endpoint or assume retention. If geometry is missing, specify the next observation instead."""


class Lookahead:
    def __init__(self, backend, directory, route, waypoints):
        self.root = directory / "lookahead"
        self.model = RecordingModel(backend, self.root, PROMPT)
        self.route = route
        self.waypoints = waypoints
        self.task = None
        self.completed = False
        self.map_view = []
        self.stops = []
        self.landmarks = {}

    def remember(self, number, name, args, result):
        if name == "navigate_to" and result.get("arrived"):
            self.stops.append(dict(round=number, pose=[args[k] for k in ("x", "y", "yaw")]))
        if name == "delete_object":
            self.landmarks.pop(args["name"], None)
        for obj in result.get("objects", []) if name == "sam3" else [result]:
            key = obj.get("name", args.get("name"))
            if key and obj.get("center"):
                self.landmarks[key] = dict(round=number, center=obj["center"])

    def remember_map(self, number, view):
        if view["images"]:
            meta = {k: view["text"][k] for k in ("waypoint_map_xy", "top_left_map_xy", "m_per_pixel")
                    if k in view["text"]}
            self.map_view = [f"Navigation map from round {number}: " + json.dumps(meta),
                             BinaryContent(data=view["images"][-1], media_type="image/png")]

    def publish(self, status, **data):
        record = dict(job=self.origin, status=status, **data)
        try:
            text = json.dumps(record, ensure_ascii=False, allow_nan=False)
            (self.root / "latest.json").write_text(text, encoding="utf8")
            if status == "ready":
                (self.root / f"round_{self.origin:03d}.json").write_text(text, encoding="utf8")
        except OSError as exc:
            print(f"[lookahead] {exc}", flush=True)
        print(f"[lookahead] job {self.origin} {status} {data.get('step', '')}", flush=True)

    def discard(self):
        if self.task:
            self.task.cancel()
            self.task = None
            self.completed = False
            self.publish("discarded")

    def start(self, ask, human, origin, brief, state):
        if self.task and self.origin == origin:
            return
        self.discard()
        self.origin = origin
        self.publish("planning")
        start = list(state["base_pose"])
        known = sorted(self.landmarks.items(), key=lambda item: item[1]["round"])[-12:]
        context = [human, "Pending wrist goal " + json.dumps(brief, ensure_ascii=False),
                   "Map context " + json.dumps(compact(dict(base=start, recent_stops=self.stops[-5:],
                       last_seen=dict(known), visible=state.get("visible_objects", {})))), *self.map_view]
        self.task = asyncio.create_task(self.prepare(ask, context, start))

    async def prepare(self, ask, context, start):
        save = tool("Save a draft only. Give at most one route.", step=TEXT, verify=TEXT)
        save["schema"]["properties"].update(base_goal=XYZ, wrist_waypoints=dict(self.waypoints, maxItems=6))
        tools = {"save_next_step": save}
        try:
            _, calls = await asyncio.wait_for(ask(request(PROMPT, context), model=self.model,
                                                 tools=tools, speculative=True), 20)
            if len(calls) != 1:
                raise ValueError("Expected one draft")
            draft = parse(calls[0], tools)
            if "base_goal" in draft and "wrist_waypoints" in draft:
                raise ValueError("Choose one route")
            draft = dict(draft, start=start)
            if "base_goal" in draft:
                try:
                    path = await asyncio.wait_for(asyncio.to_thread(self.route, start, draft["base_goal"]), 4)
                    draft["base_path"] = path
                except Exception as exc:
                    draft["route_error"] = str(exc)[:160] or type(exc).__name__
                    draft.pop("base_goal")
            if asyncio.current_task() is not self.task:
                return
            self.publish("ready", **draft)
            return draft
        except Exception as exc:
            if asyncio.current_task() is self.task:
                self.publish("unavailable", error=str(exc)[:160] or type(exc).__name__)

    def take(self, state):
        if not self.task or not self.completed:
            return
        if state.get("grasp_tracking", {}).get("status") in ("stationary_likely", "lost"):
            self.discard()
            return
        if not self.task.done():
            return
        draft = self.task.result()
        self.task = None
        self.completed = False
        if not draft:
            return
        path = draft.pop("base_path", [])
        start, pose = draft["start"], state["base_pose"]
        if dist(start[:2], pose[:2]) > .01 or abs(remainder(start[2] - pose[2], tau)) > .04:
            draft.pop("wrist_waypoints", None)
            draft["route_error"] = "Base moved. Replan from current pose."
        elif path:
            draft["base_path_samples"] = path[:-1:max(1, (len(path)+4)//5)] + path[-1:]
        self.publish("delivered", **draft)
        return ("Conditional next step. Verify outcome and clearance first. Wrist waypoints are untested. "
                "Replan navigation via navigate_to. " + json.dumps(compact(draft)))
