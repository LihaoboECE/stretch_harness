"""Operator text reaches a model boundary through the existing panel endpoint."""

import json
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
from urllib.request import Request, urlopen

from fastapi.testclient import TestClient
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from harness_sim.panel import PanelMonitor, create_app, serve_panel
from harness_sim.blender_panel import export, view_file
from stretch3_harness.loop import VlmLoop
from stretch_benchmark.dual_agent import BlenderPlanner, outer_profile


class PanelInputTest(unittest.IsolatedAsyncioTestCase):
    async def test_blender_live_and_replay_distinguish_preview_and_dispatch(self):
        with TemporaryDirectory() as tmp, socket.create_server(("127.0.0.1", 0)) as listener:
            root = Path(tmp)
            port = listener.getsockname()[1]
            url = f"http://127.0.0.1:{port}"
            with patch("harness_sim.panel.socket.create_server", return_value=listener), serve_panel(root, port):
                def get(path):
                    with urlopen(url + path, timeout=3) as reply:
                        return reply.read()
                self.assertEqual(json.loads(get("/api/blender")), {})
                self.assertIn(b"/api/blender", get("/blender"))
                folder = root / "blender/round_018"
                image = folder / "j003_05_1/views.png"
                image.parent.mkdir(parents=True)
                image.write_bytes(b"img")
                (folder / "j003_05_batch.json").write_text(json.dumps([
                    dict(candidate="j003_05_1", preview_id="j003_05_1", min_gap_m=.00132)]))
                log = folder / "handoff.jsonl"
                log.write_text('{"request":{"tool":"observe3d","missing":"</script>"}}\n{"measured":')
                calls = root / "calls.jsonl"
                (root / "lookahead").mkdir()
                (root / "lookahead/latest.json").write_text(json.dumps(
                    dict(job=18, status="ready", step="Return", base_path=[[0, 0, 0]])))
                calls.write_text('{"round":19,"tool":"observe3d","result":{"points_xyz":[]}}\n{"round":20')
                state = json.loads(get("/api/blender"))
                self.assertEqual(state["lookahead"], dict(job=18, status="ready", step="Return"))
                self.assertEqual(len(state["events"]), 1)
                self.assertEqual(state["trials"][0]["min_gap_m"], .00132)
                self.assertNotIn("points_xyz", str(state))
                self.assertEqual(get("/blender/" + state["trials"][0]["image"]), b"img")
                self.assertIsNone(view_file(root / "blender", "round_018/../views.png"))
                with calls.open("a") as f:
                    f.write(',"tool":"move_gripper"}\n')
                with log.open("a") as f:
                    f.write('"observe3d"}\n{"dispatch":{"preview_id":"j003_05_1"}}\n')
                state = json.loads(get("/api/blender"))
                self.assertEqual(len(state["calls"]), 2)
                self.assertEqual(json.loads(get("/api/calls/19/observe3d/0"))["result"], {"points_xyz": []})
                with calls.open("a") as f:
                    f.write('{"round":19,"tool":"observe3d","result":{"name":"second"}}\n')
                self.assertEqual(json.loads(get("/api/calls/19/observe3d/1"))["result"]["name"], "second")
                session = root / "blender/vlm_io/test"
                (session / "000001").mkdir(parents=True)
                (session / "000001/request.json").write_text('{"model":"wrist"}')
                (session / "images").mkdir()
                (session / "images/view.png").write_bytes(b"preview")
                wrist = json.loads(get("/api/wrist/vlm"))
                self.assertEqual(wrist["records"][0]["request"]["model"], "wrist")
                self.assertTrue(json.loads(get("/api/wrist/vlm?since=" + str(wrist["version"])))["unchanged"])
                self.assertEqual(get("/api/wrist/vlm/image?record=test/000001&path=../images/view.png"), b"preview")
                self.assertFalse(json.loads(get("/api/vlm"))["records"])
                self.assertIn("dispatch", state["events"][-1])
                export(root, root / "replay.html")
                html = (root / "replay.html").read_text(encoding="utf8")
                self.assertIn("data:image/png;base64,aW1n", html)
                self.assertEqual(html.count("</script>"), 1)

    async def test_live_panel_registers_the_existing_input_endpoint(self):
        with TemporaryDirectory() as tmp, socket.create_server(("127.0.0.1", 0)) as listener:
            port = listener.getsockname()[1]
            with patch("harness_sim.panel.socket.create_server", return_value=listener), serve_panel(Path(tmp), port) as monitor:
                request = Request(f"http://127.0.0.1:{port}/api/input",
                    data=json.dumps({"text": "Check the tabletop."}).encode(),
                    headers={"Content-Type": "application/json"})
                with urlopen(request, timeout=3) as reply:
                    self.assertEqual(reply.status, 202)
                self.assertEqual(monitor.drain_input(7), ["Check the tabletop."])

    async def test_guidance_arriving_during_request_reaches_next_round_once(self):
        with TemporaryDirectory() as tmp:
            monitor = PanelMonitor(tmp)
            app = create_app(monitor, Path(tmp), submit_text=monitor.submit_text)
            with TestClient(app, base_url="http://127.0.0.1") as client:
                first = "夹苹果的位置太高了，向下调整抓取位置。"
                second = "先考虑所有可能的落点，检查桌面，再搜索地面。"
                response = client.post("/api/input", json={"text": first})
                self.assertEqual(response.status_code, 202)
                self.assertEqual(monitor.snapshot()["counts"]["injected"], 0)
                requests = []

                async def respond(messages, info):
                    requests.append(messages)
                    if len(requests) == 1:
                        self.assertEqual(client.post("/api/input", json={"text": second}).status_code, 202)
                    return ModelResponse(parts=[ToolCallPart("query_object", {})])

                profile = outer_profile()
                with patch("stretch_benchmark.dual_agent.robot_model"):
                    planner = BlenderPlanner(FunctionModel(respond), Path(tmp), Mock(), Mock(), profile)
                loop = VlmLoop(FunctionModel(respond), lambda: {"text": {}, "images": {}}, None,
                    execute=Mock(return_value={"text": {}, "images": []}), profile=profile, planner=planner,
                    human_input=monitor.drain_input)
                await loop.step(["Move the apple to the island."])
                self.assertIn(first, str(requests[0]))
                self.assertNotIn(second, str(requests[0]))
                self.assertEqual(monitor.injected_count, 1)
                await loop.step([])
                await loop.step([])
                self.assertIn(first, str(requests[1]))  # Retained as past human guidance.
                self.assertIn(second, str(requests[1]))
                self.assertEqual(loop.tool_history[0]["human_input"], ["Move the apple to the island.", first])
                self.assertEqual(loop.tool_history[1]["human_input"], [second])
                self.assertNotIn("human_input", loop.tool_history[2])
                state = client.get("/api/state").json()
                self.assertEqual(state["counts"], {"accepted": 2, "injected": 2, "filtered": 0})
                self.assertTrue(all(event["injected"] for event in state["events"]))
                rows = [json.loads(row) for row in monitor.input_log.read_text(encoding="utf8").splitlines()]
                delivered = [row for row in rows if row["event"] == "injected"]
                self.assertEqual([(row["round"], row["text"]) for row in delivered], [(1, first), (2, second)])

    async def test_multiple_inputs_preserve_order_and_finished_run_rejects_input(self):
        with TemporaryDirectory() as tmp:
            monitor = PanelMonitor(tmp)
            app = create_app(monitor, Path(tmp), submit_text=monitor.submit_text)
            with TestClient(app, base_url="http://127.0.0.1") as client:
                for text in ["First correction", "Second correction"]:
                    self.assertEqual(client.post("/api/input", json={"text": text}).status_code, 202)
                for text in ["   ", "x" * 2001, 12]:
                    self.assertEqual(client.post("/api/input", json={"text": text}).status_code, 422)
                self.assertTrue(monitor.has_pending_input())
                self.assertEqual(monitor.injected_count, 0)
                self.assertEqual(monitor.drain_input(4), ["First correction", "Second correction"])
                self.assertFalse(monitor.has_pending_input())
                self.assertEqual(monitor.drain_input(5), [])
                monitor.close_input()
                self.assertEqual(client.post("/api/input", json={"text": "Late input"}).status_code, 409)
            replay = create_app(monitor, Path(tmp))
            with TestClient(replay, base_url="http://127.0.0.1") as client:
                self.assertEqual(client.post("/api/input", json={"text": "Replay input"}).status_code, 503)


if __name__ == "__main__":
    unittest.main()
