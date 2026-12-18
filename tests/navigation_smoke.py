"""Local T01 integration check. Uses the real simulator, map and dashboard with a scripted model."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.request import urlopen

from stretch_benchmark import episode
from stretch_benchmark.world import catalogue
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import FunctionModel


def check():
    port = 18789

    async def scripted(messages, info):
        tools = {tool.name for tool in info.function_tools}
        header, content = messages[0].parts[1].content[1].split("\n", 1)
        state = json.loads(content)
        if "navigation_in_progress" in state:
            assert not tools.intersection({"move_gripper", "back_project", "navigate_to", "sam3"})
            if state["navigation_in_progress"]["origin_round"] == 1:
                if "measured_base_xyt" in state["navigation_in_progress"]:
                    call = ToolCallPart("stop_navigation", {"reason": "Test controlled stop"})
                else:
                    call = ToolCallPart("wait_for_event", {"on_progress": True})
            else:
                call = ToolCallPart("wait_for_event", {})
        elif "round 1)" in header or any(e["tool"] == "navigate_to" and e["round"] == 1
                                         for e in state.get("completed_actions", [])):
            x, y, yaw = state["base_pose"]
            call = ToolCallPart("navigate_to", dict(x=x, y=y, yaw=yaw+(1.2 if "round 1)" in header else .45)))
        else:
            call = ToolCallPart("query_object", {})
        with urlopen(f"http://127.0.0.1:{port}/api/agents", timeout=5) as reply:
            assert json.load(reply)["task"] == "T01"
        return ModelResponse(parts=[TextPart("Local navigation test"), call])

    model = FunctionModel(scripted)
    with TemporaryDirectory(dir=Path.cwd()) as tmp, patch.object(episode, "HERE", Path(tmp)), \
            patch.object(episode, "agent_models", return_value=dict(outer=model, wrist=model)):
        result = episode.run(catalogue()["T01"], 6, port, False)
        history = json.loads((result / "tool_history.json").read_text())
        calls = [c for entry in history for c in entry["calls"]]
        drives = [c["outcome"] for c in calls if c["tool"] == "navigate_to"]
        assert len(drives) == 2 and not drives[0]["arrived"] and drives[1]["arrived"], drives
        assert {"wait_for_event", "stop_navigation", "query_object"} <= {c["tool"] for c in calls}
        assert any("measured_base_xyt" in e.get("navigation_in_progress", {}) for e in history)
        print("T01 navigation, progress, stop, arrival and dashboard OK")


if __name__ == "__main__":
    check()
