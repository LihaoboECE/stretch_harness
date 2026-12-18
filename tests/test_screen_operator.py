"""Exercise the screen operator through the real outer request and tool schemas."""
import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from starlette.testclient import TestClient

from harness_sim.control import ScreenLoop, ScreenOperator
from stretch_benchmark.dual_agent import outer_profile, transit_tools
from stretch_benchmark.wrist_search import CONTROL, CONSULT


class ScreenTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.screen = ScreenOperator("T01", "Collect cups")
        planner = Mock(job=None)
        planner.robot.model.GRIPPER_CLOSED = -.3
        planner.robot.model.GRIPPER_OPEN = .56
        self.loop = ScreenLoop(self.screen.model(), None, None, profile=outer_profile(wrist_search=True),
                               runtime=SimpleNamespace(task=None), planner=planner)
        self.screen.attach(self.loop)
        self.loop.round = 7

    async def prompt(self, tools=None):
        messages = self.loop.messages(dict(text=dict(base_pose=[0, 0, 0]),
                                           images=dict(head_rgb=b"head", wrist_rgb=b"hand"),
                                           overhead=dict(navigation_map=b"map", birdseye=b"cloud")), [])
        task = asyncio.create_task(self.loop._request_plan(messages, tools=tools or self.loop.profile.tools))
        for _ in range(50):
            if self.screen.ticket:
                return task
            if task.done():
                task.result()
            await asyncio.sleep(.01)
        self.fail("Missing screen offer")

    async def test_isolated_panel_validates_and_consumes_once(self):
        decision = await self.prompt()
        with TestClient(self.screen.app(), base_url="http://localhost") as ui:
            self.assertEqual(ui.get("/").status_code, 200)
            self.assertEqual(ui.get("/api/agents").status_code, 404)
            self.assertEqual(ui.get("/records").status_code, 404)
            frame = ui.get("/frame").json()
            self.assertEqual(set(frame["images"]), {"head_rgb", "wrist_rgb", "navigation_map", "birdseye"})
            self.assertEqual(set(frame["tools"]), set(self.loop.profile.tools))
            cmd = dict(ticket=frame["ticket"], tool="look_at", arguments=dict(pan=0, tilt=-.5), intent="check mug")
            self.assertEqual(ui.post("/command", json=cmd, headers={"origin": "http://other"}).status_code, 403)
            ui.headers["origin"] = "http://localhost"
            self.assertEqual(ui.post("/command", json=dict(cmd, tool="move_base")).status_code, 409)
            self.assertEqual(ui.post("/command", json=dict(cmd, arguments={})).status_code, 422)
            self.assertEqual(ui.post("/command", json=cmd).status_code, 200)
            self.assertEqual(ui.post("/command", json=cmd).status_code, 409)
        _, calls = await asyncio.wait_for(decision, 2)
        self.assertEqual(self.loop.round_note, dict(intent="check mug"))
        self.assertEqual(calls[0].args, cmd["arguments"])
        self.assertEqual(self.screen.commands, 1)

    async def test_delegation_and_new_frame(self):
        tools = dict(self.loop.profile.tools, plan_wrist_path=CONSULT, control_wrist=CONTROL)
        decision = await self.prompt(tools)
        ticket = self.screen.ticket
        args = dict(goal="inspect", evidence="visible on table", target="cup")
        self.screen.submit(dict(ticket=ticket, tool="plan_wrist_path", arguments=args))
        _, calls = await asyncio.wait_for(decision, 2)
        self.assertEqual(calls[0].args_as_dict(), args)
        self.screen.offline_wrist()
        decision = await self.prompt(tools)
        self.assertNotIn("control_wrist", self.screen.context["tools"])
        with self.assertRaises(RuntimeError):
            self.screen.submit(dict(ticket=ticket, tool="end_session"))
        self.screen.submit(dict(ticket=self.screen.ticket, tool="new_frame"))
        self.assertEqual((await asyncio.wait_for(decision, 2))[1], [])
        self.assertFalse(self.screen.ending)

    async def test_transit_only_and_arrival_without_input(self):
        drive = self.loop.runtime.task = asyncio.get_running_loop().create_future()
        decision = await self.prompt(transit_tools())
        self.assertEqual(set(self.screen.context["tools"]), set(transit_tools()))
        for forbidden in ("move_gripper", "new_frame", "end_session"):
            with self.assertRaises(ValueError):
                self.screen.submit(dict(ticket=self.screen.ticket, tool=forbidden))
        drive.set_result(None)
        _, calls = await asyncio.wait_for(decision, 2)
        self.assertEqual(calls[0].tool_name, "wait_for_event")
        self.assertIsNone(self.screen.ticket)

    async def test_can_brake_while_waiting(self):
        decision = await self.prompt(transit_tools())
        self.screen.submit(dict(ticket=self.screen.ticket, tool="wait_for_event"))
        await asyncio.wait_for(decision, 2)
        self.screen.submit(dict(brake=self.screen.waiting))
        self.assertTrue(self.loop.pending_input())
