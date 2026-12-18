"""One background drive. The foreground keeps its own map socket and stationary tools."""
import asyncio
from copy import copy
from threading import Event

from stretch3_harness.rpc import MapClient


class NavigationRuntime:
    def __init__(self, navigator, robot, address, log):
        self.navigator, self.robot, self.address, self.log = navigator, robot, address, log
        self.task = self.departure = self.wait = None

    def start(self, number, record, departure):
        if self.task:
            raise RuntimeError("Navigation already active")
        self.navigator.begin()
        self.cancel = Event()
        self.origin, self.record, self.departure = number, record, departure
        record["status"] = "running"
        self.task = asyncio.create_task(self._drive())

    def _run(self):
        robot = copy(self.robot)
        robot.held_target = robot.pending_standstill = None
        scope = robot.client.command_scope
        maps = MapClient(self.address)
        try:
            scope.cancel = self.cancel
            scope.watched = [0, 3, 4, 6, 7, 8, 9, 10]
            with self.log(self.origin, "navigate_to", self.record["arguments"]) as entry:
                result = self.navigator.run(self.origin, robot, maps, self.record["arguments"], self.cancel)
                entry["result"] = result["text"]
                return result["text"]
        finally:
            scope.cancel = scope.watched = None
            maps.close()

    async def _drive(self):
        try:
            outcome = await asyncio.to_thread(self._run)
            self.record.update(status="executed", outcome=outcome)
        except InterruptedError as exc:
            self.record.update(status="cancelled", message=str(exc))
        except Exception as exc:
            self.record.update(status="error", message=str(exc)[:300])

    def failed(self):
        return bool(self.task and self.task.done() and not self.record.get("outcome", {}).get("arrived"))

    async def stop(self, *, interrupt=False):
        if self.task and not self.task.done():
            self.navigator.stop_requested = True
            if interrupt:
                self.cancel.set()
                sent = await asyncio.to_thread(self.robot.client.send_action,
                                               {"stop_joints": ["base", "head_pan", "head_tilt"]})
                # The worker cannot send another command once cancelled. Require a measured
                # stop before the next snapshot can issue a gaze or manipulator command.
                self.robot.pending_standstill = (sent["step"], True)
            await self.task

    async def observe(self, loop, human):
        wait, self.wait = self.wait, None
        while self.task and not self.task.done():
            if human or (loop.pending_input and loop.pending_input()):
                await self.stop(interrupt=True)
                break
            if wait is None or (wait and self.navigator.new_view_since(wait)):
                break
            await asyncio.wait([self.task], timeout=.1)
        if self.task and not self.task.done():
            info, images = await asyncio.to_thread(self.navigator.transit_view)
            if not self.task.done():
                state = {k: v for k, v in self.departure["text"].items() if k in (
                    "base_pose", "joint_angles", "gripper_pose_map", "measured_open_fraction",
                    "mapped_instances_m", "birdseye", "grasp_tracking")}
                state["navigation_in_progress"] = dict(info, origin_round=self.origin,
                    destination=self.record["arguments"], arm_state="departure estimate")
                return dict(text=state, images=images, overhead=self.departure.get("overhead", {}))
        current = await loop._io(loop.snapshot)
        if self.task:
            result = self.record.get("outcome") or self.record.get("message")
            event = dict(tool="navigate_to", status=self.record["status"], result=result)
            current["text"]["completed_actions"] = [dict(round=self.origin, **event)]
            loop.report(loop.round, "returned", origin=self.origin, **event)
            self.task = self.departure = None
        return current

    async def drain(self, loop):
        if self.task:
            self.wait = {}
            await self.observe(loop, [])
