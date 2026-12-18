"""Read-only agent activity feed. No model or map requests from the monitor."""
import json
from pathlib import Path
import re
from threading import Lock
from time import time

from .blender_panel import events, read_json

PAGE = Path(__file__).with_name("agents.html")


def navigation_file(root, key):
    if not re.fullmatch(r"r\d{4,}_\d{3,}/[1-9]\d*_(map|cloud|route|route_cloud|head|wrist)\.png", key):
        return None
    directory = Path(root).resolve() / "navigation"
    path = (directory / key).resolve()
    return path if path.is_relative_to(directory) and path.is_file() else None


def camera_request(directory, request=None):
    if request is None:
        request = read_json(directory / "request.json", {})
    images, number = [], request.get("request_number")
    labeled = {}
    transit = False
    for message in request.get("messages", []):
        for part in message.get("parts", []):
            content = part.get("content", [])
            if not isinstance(content, list):
                continue
            for index, item in enumerate(content):
                if isinstance(item, str) and item.startswith("Departure state plus navigation progress (round "):
                    transit = True
                if isinstance(item, str) and (match := re.match(r"(?:Current robot state|Departure state plus navigation progress) \(round (\d+)\)", item)):
                    number = int(match[1])
                if isinstance(item, dict) and item.get("kind") == "binary" and item.get("media_type", "").startswith("image/"):
                    images.append(item["path"])
                    label = content[index-1] if index else None
                    if isinstance(label, str) and label.startswith(("Current robot image (round ", "Navigation sample (round ", "Departure map (round ")):
                        labeled[label.rsplit(": ", 1)[-1]] = item["path"]
    if transit:
        images = [labeled.get(key, "") for key in ("head_rgb", "wrist_rgb", "birdseye", "navigation_map")]
    elif all(key in labeled for key in ("head_rgb", "wrist_rgb", "birdseye", "navigation_map")):
        images = [labeled[key] for key in ("head_rgb", "wrist_rgb", "birdseye", "navigation_map")]
    else:
        images = images[:2]
    return dict(round=number, record=directory.parent.name + "/" + directory.name,
                images=images, at=request.get("started_at"), transit=transit)


def legacy(root):
    """Read older runs once. Keep separate request, execution and proposal records."""
    completed = {}
    last = 1
    for folder in sorted((root / "vlm_io").glob("*/*/request.json")):
        request = read_json(folder, {})
        view = camera_request(folder.parent, request)
        last = view["round"] or last
        for message in request.get("messages", []):
            for part in message.get("parts", []):
                items = part.get("content")
                if not isinstance(items, list):
                    continue
                for item in items:
                    if not isinstance(item, str):
                        continue
                    try:
                        if item.startswith("Current robot state (round"):
                            for c in json.loads(item.partition("\n")[2]).get("completed_actions", []):
                                completed.setdefault((c["round"], c["tool"]), last)
                    except (ValueError, KeyError, TypeError):
                        continue
        reply = read_json(folder.parent / "response.json", {})
        error = read_json(folder.parent / "error.json", {})
        parts = reply.get("response", {}).get("parts", [])
        if view["round"]:
            yield dict(view, role="outer", event="decision", narration=" ".join(
                p["content"] for p in parts if p.get("part_kind") == "text"),
                tools=[p["tool_name"] for p in parts if p.get("tool_name")], error=error.get("type"))
    for call in events(root / "calls.jsonl"):
        outcome = call.get("result") or {}
        origin, name = call["round"], call["tool"]
        yield dict(round=origin, role="outer", event="started", tool=name, arguments=call.get("arguments"))
        yield dict(round=completed.get((origin, name), last), origin=origin, role="outer", event="returned", tool=name,
                   arguments=call.get("arguments"), status="error" if call.get("error") else "executed",
                   result=call.get("error") or {k: outcome[k] for k in
                        ("arrived", "target_reached", "status", "reason", "center", "point_xyz") if k in outcome})
    handoffs = [dict(row, round=int(path.parent.name.split("_")[1]))
                for path in (root / "blender").glob("round_*/handoff.jsonl")
                for row in events(path) if path.parent.name[6:].isdigit()]
    for row in sorted(handoffs, key=lambda e: e.get("sequence", 0)):
        yield wrist_event(row.pop("round"), row)


def wrist_event(number, data):
    return dict(role="wrist", round=number, event="handoff",
                job=data.get("job") or data.get("dispatch", {}).get("job"), data=data)


def call_detail(root, number, tool, occurrence):
    """Read one execution on expansion, without polling point clouds on every update."""
    file = Path(root) / "calls.jsonl"
    if file.is_file():
        with file.open("rb") as stream:
            for line in stream:
                try:
                    call = json.loads(line)
                except ValueError:
                    continue
                if call.get("round") == number and call.get("tool") == tool:
                    if occurrence == 0:
                        return call
                    occurrence -= 1
    return None


class AgentFeed:
    def __init__(self, directory, replay):
        self.root = Path(directory)
        self.file = self.root / "agent_events.jsonl"
        self.replay = replay
        self.archived = replay and not self.file.exists()
        self.lock = Lock()
        self.task = read_json(self.root / "task.json", {})
        self.rows = []
        if replay:
            if self.file.exists():
                self.rows = list(events(self.file))
                # Older wait/stop decisions only stored their arguments in the round history.
                controls = {entry["round"]: call for entry in read_json(self.root / "tool_history.json", [])
                            for call in entry.get("calls", []) if call["tool"] in ("wait_for_event", "stop_navigation")}
                for event in self.rows:
                    control = controls.get(event["round"])
                    if control and event["event"] == "decision" and event.get("tools") == [control["tool"]]:
                        event.setdefault("requested", [control.get("arguments")])
            else:
                priority = {"returned": 0, "saved": 0, "started": 2}
                self.rows = sorted(legacy(self.root), key=lambda e: (e["round"], priority.get(e["event"], 1)))

    def report(self, number, event, *, role="outer", **details):
        row = dict(round=number, event=event, role=role, at=time(), **details)
        with self.lock:
            self.rows.append(row)
            try:
                with self.file.open("a", encoding="utf8") as stream:
                    print(json.dumps(row, ensure_ascii=False), file=stream)
            except OSError as exc:
                print(f"[panel] {exc}", flush=True)

    def wrist(self, number, event):
        row = wrist_event(number, event)
        row.pop("round")
        self.report(number, **row)

    def snapshot(self, since=0):
        with self.lock:
            stop = len(self.rows)
            start = since if 0 <= since <= stop else 0
            rows = self.rows[start:stop]
        result = read_json(self.root / "result.json", {})
        if stop and self.rows[stop-1]["event"] == "finished" and not result:
            result = dict(self.rows[stop-1], status="finished")
        return dict(run=self.root.name, task=self.task.get("id"), instruction=self.task.get("instruction"),
                    replay=self.replay, archived=self.archived, status=result.get("status"),
                    budget=result.get("round_budget", self.task.get("round_budget")),
                    success=result.get("success"), score=result.get("score"), cursor=stop, events=rows)


def export(root, output):
    """Bundle events, tool results, camera inputs and wrist renders for offline replay."""
    import base64
    from .blender_panel import view_file

    root = Path(root).resolve()
    data = AgentFeed(root, replay=True).snapshot()
    data["calls"] = list(events(root / "calls.jsonl"))
    images = data["images"] = {}

    def add(key, file):
        if file and file.is_file() and key not in images:
            images[key] = "data:image/png;base64," + base64.b64encode(file.read_bytes()).decode()

    for event in data["events"]:
        record = event.get("record", "")
        if re.fullmatch(r"[\w.-]+/\d{6}", record):
            session = record.split("/")[0]
            for name in event.get("images", []):
                if not re.fullmatch(r"\.\./images/[a-f0-9]{64}\.png", name):
                    continue
                file = (root / "vlm_io" / session / "images" / Path(name).name).resolve()
                if file.parent == root / "vlm_io" / session / "images":
                    add(record + "/" + name, file)
    blender = root / "blender"
    for file in (root / "navigation").glob("r*/*.png"):
        key = file.relative_to(root / "navigation").as_posix()
        add("navigation/" + key, navigation_file(root, key))
    for file in blender.glob("round_*/*/views.png"):
        key = file.relative_to(blender).as_posix()
        add(key, view_file(blender, key))
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
    Path(output).write_text(PAGE.read_text(encoding="utf8").replace("/*offline*/null", payload), encoding="utf8")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if not (args.run / "vlm_io").is_dir():
        parser.error("Expected a benchmark run with recorded VLM requests.")
    if args.output.suffix.lower() != ".html":
        parser.error("Choose an HTML output file.")
    export(args.run, args.output)
