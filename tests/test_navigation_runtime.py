"""Integration boundaries between c874ced's direct operator and the geometric navigator."""
import asyncio
from contextlib import nullcontext
from threading import Event, local
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock, patch

from stretch_benchmark.dual_agent import outer_profile, transit_tools
from stretch_benchmark.navigation_runtime import NavigationRuntime


class NavigationRuntimeTest(IsolatedAsyncioTestCase):
    def setUp(self):
        self.started = Event()
        self.robot = SimpleNamespace(client=Mock(command_scope=local()))
        self.robot.client.send_action.return_value = {"step": 25}
        self.nav = Mock()
        self.nav.transit_view.return_value = (dict(phase="driving"), {"head_rgb": b"moving"})
        self.runtime = NavigationRuntime(self.nav, self.robot, "test", lambda *a: nullcontext({}))
        self.loop = Mock(round=2, pending_input=Mock(return_value=False),
                         _io=AsyncMock(return_value=dict(text={}, images={"head_rgb": b"stationary"})))
        self.record = dict(tool="navigate_to", arguments={"x": 0, "y": 0, "yaw": 1})
        self.departure = dict(text={"base_pose": [0, 0, 0]}, overhead={"birdseye": b"map"})
        self.maps = patch("stretch_benchmark.navigation_runtime.MapClient")
        self.maps.start()
        self.addCleanup(self.maps.stop)

    async def start(self):
        def drive(number, robot, maps, arguments, cancel):
            self.started.set()
            if cancel.wait(3):
                raise InterruptedError("human")
            raise TimeoutError("Worker never received stop")
        self.nav.run.side_effect = drive
        self.runtime.start(1, self.record, self.departure)
        self.assertTrue(await asyncio.to_thread(self.started.wait, 1))
        self.addAsyncCleanup(self.runtime.stop, interrupt=True)

    async def test_progress_uses_departure_map_without_stationary_capture(self):
        await self.start()
        self.runtime.wait = {"phase": "starting"}
        self.nav.new_view_since.return_value = True
        state = await self.runtime.observe(self.loop, [])
        self.loop._io.assert_not_awaited()
        self.assertEqual(state["overhead"], self.departure["overhead"])
        self.assertEqual(state["images"]["head_rgb"], b"moving")
        self.assertEqual(state["text"]["navigation_in_progress"]["origin_round"], 1)
        self.assertNotIn("navigation_in_progress", self.departure["text"])
        with self.assertRaises(RuntimeError):
            self.runtime.start(2, self.record, self.departure)

    async def test_manual_correction_brakes_and_consumes_receipt_once(self):
        await self.start()
        self.runtime.wait = {}
        self.loop.pending_input.return_value = True
        state = await self.runtime.observe(self.loop, [])
        self.robot.client.send_action.assert_called_once_with({"stop_joints": ["base", "head_pan", "head_tilt"]})
        self.assertEqual(self.robot.pending_standstill, (25, True))
        self.assertEqual(state["text"]["completed_actions"][0]["status"], "cancelled")
        self.assertIsNone(self.runtime.task)
        await self.runtime.observe(self.loop, [])
        self.loop.report.assert_called_once()

    def test_stationary_and_moving_tools(self):
        self.assertEqual(set(transit_tools()), {"observe3d", "query_object", "stop_navigation", "wait_for_event"})
        self.assertNotIn("hold", transit_tools()["observe3d"]["schema"]["properties"])
        tools = outer_profile().tools
        self.assertIn("graspgenx_pick", tools)
        self.assertNotIn("cap", tools)
        self.assertNotIn("move_base", tools)
        self.assertEqual(set(tools["navigate_to"]["schema"]["properties"]),
                         {"x", "y", "yaw", "carrying", "intent", "flexible"})
