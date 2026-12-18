"""Read-only Blender monitor, shared by the live panel and offline replay."""
import argparse
import base64
import json
from pathlib import Path
import re
from threading import Lock


PAGE = Path(__file__).with_name("blender_panel.html")
VIEW = re.compile(r"round_\d+/(?:current|measured|j\d+_current|j\d+_\d+(?:_partial|_turn)?(?:_\d+)?)/views\.png")


def view_file(root, name):
    if not VIEW.fullmatch(name):
        return None
    file = (root / name).resolve()
    if file.is_relative_to(root.resolve()) and file.is_file():
        return file


def read_json(path, default):
    try:
        return json.loads(path.read_text(encoding="utf8"))
    except (OSError, ValueError):
        return default  # A batch may still be in the process of being written.


def events(path):
    if not path.is_file():
        return
    for line in path.read_bytes().splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        yield event


def round_data(folder):
    number = int(folder.name.split("_")[1])
    history = [dict(e, round=number) for e in events(folder / "handoff.jsonl")]
    trials = {}
    for path in sorted(folder.glob("j*_batch.json")):
        for trial in read_json(path, []):
            key = trial["candidate"]
            item = {k: trial[k] for k in ("candidate", "rejected", "preview_id", "min_gap_m",
                                          "travel_m", "goal_progress") if k in trial}
            item["waypoints"] = trial.get("action", {}).get("arguments", {}).get("waypoints", [])
            if "observed_patches" in trial:
                item["patches"] = trial["observed_patches"]
            if "parameters" in trial:
                item["parameters"] = trial["parameters"]
            item["alignment"] = trial.get("contact_fit", {}).get("alignment")
            item["near"] = {k: pad["nearest_map_xyz_m"] for k, pad in trial.items()
                            if isinstance(pad, dict) and "nearest_map_xyz_m" in pad}
            trials[key] = item
    for file in folder.glob("*/views.png"):
        name = file.relative_to(folder.parent).as_posix()
        if VIEW.fullmatch(name):
            key = file.parent.name
            trials.setdefault(key, dict(candidate=key))["image"] = name

    def trial_order(key):
        # Display the measured start before its own trials and 9 before 10.
        return [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", key.replace("_current", "_0"))]

    return history, [dict(trials[key], round=number) for key in sorted(trials, key=trial_order)]


class OuterCalls:
    """Read each complete line once. Large point clouds never enter the response."""
    def __init__(self):
        self.offset = 0
        self.rows = []
        self.lock = Lock()

    def read(self, path):
        with self.lock:
            if path.is_file():
                with path.open("rb") as stream:
                    stream.seek(self.offset)
                    while (line := stream.readline()).endswith(b"\n"):
                        self.offset = stream.tell()
                        try:
                            call = json.loads(line)
                        except ValueError:
                            continue
                        result = call.get("result") or {}
                        self.rows.append(dict(round=call.get("round"), tool=call.get("tool"),
                                              name=call.get("arguments", {}).get("name"),
                                              status=result.get("status"), reached=result.get("target_reached")))
            return self.rows.copy()


def snapshot(directory, calls=None):
    root = directory / "blender"
    if not root.is_dir():
        return {}
    history, trials = [], []
    folders = sorted((f for f in root.glob("round_*") if re.fullmatch(r"round_\d+", f.name)),
                     key=lambda f: int(f.name.split("_")[1]))
    for folder in folders:
        entries, images = round_data(folder)
        history.extend(entries)
        trials.extend(images)
    result = read_json(directory / "result.json", {})
    draft = read_json(directory / "lookahead/latest.json", {})
    return dict(run=directory.name, status=result.get("status"), events=history, trials=trials,
                lookahead={k: v for k, v in draft.items() if k != "base_path"},
                calls=(calls or OuterCalls()).read(directory / "calls.jsonl"))


def export(directory, output, *, annotations=None):
    data = snapshot(directory)
    for trial in data["trials"]:
        if annotations and trial["candidate"] in annotations:
            trial["note"] = annotations[trial["candidate"]]
        if "image" in trial:
            file = view_file(directory / "blender", trial.pop("image"))
            if file:
                trial["image"] = "data:image/png;base64," + base64.b64encode(file.read_bytes()).decode()
    encoded = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
    html = PAGE.read_text(encoding="utf8").replace("/*replay*/null", encoded)
    output.write_text(html, encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if not (args.run / "blender").is_dir():
        parser.error("No Blender records in that run")
    export(args.run, args.output)
