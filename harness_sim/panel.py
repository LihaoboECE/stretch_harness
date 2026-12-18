"""Local benchmark dashboard, read-only replay and operator input."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import socket
from threading import Event, Lock, Thread
from time import monotonic, sleep, time

import uvicorn
from . import agent_panel, blender_panel
from rpent.planner.vlm_records import VlmRecordStore
from robots.stretch3.speech_monitor import SpeechMonitor, create_app
from starlette.responses import FileResponse
from starlette.routing import Route
from starlette.responses import JSONResponse

RUNS = Path(__file__).resolve().parents[1] / "stretch_benchmark/runs"
PORT = 18766


class PanelMonitor(SpeechMonitor):
    """Connect the existing typed-input endpoint to the next planner request."""

    def __init__(self, directory):
        super().__init__()
        self.input_log = Path(directory).resolve() / "human_input.jsonl"
        self.input_log.parent.mkdir(parents=True, exist_ok=True)
        self._input_lock = Lock()
        self._pending_input = []
        self._input_sequence = 0
        self._input_closed = False
        self.injected_count = 0

    def _log_input(self, event):
        with self.input_log.open("a", encoding="utf8") as stream:
            stream.write(json.dumps(event, ensure_ascii=False) + "\n")

    def submit_text(self, text):
        text = text.strip()
        if not text or len(text) > 2000:
            raise ValueError("Enter between 1 and 2000 characters")
        with self._input_lock:
            if self._input_closed:
                raise RuntimeError("This run has finished accepting instructions")
            self._input_sequence += 1
            event = dict(sequence=self._input_sequence, source="manual", text=text, received_at=time())
            self._log_input(dict(event, event="accepted"))
            self._pending_input.append(event)
            self.record(dict(sequence=event["sequence"], utterance=dict(text=text, source="manual", confidence=1.0)))
            return event["sequence"]

    def has_pending_input(self):
        with self._input_lock:
            return bool(self._pending_input)

    def drain_input(self, round_number):
        with self._input_lock:
            pending = self._pending_input
            for event in pending:
                self._log_input(dict(event, event="injected", round=round_number))
            self._pending_input = []
            if hasattr(self, "agents"):
                for event in pending:
                    self.agents.report(round_number, "instruction", sequence=event["sequence"], text=event["text"])
            if pending:
                self.mark_injected({event["sequence"] for event in pending})
                self.injected_count += len(pending)
            return [event["text"] for event in pending]

    def close_input(self):
        with self._input_lock:
            self._input_closed = True


async def records_page(request):
    return FileResponse(Path(__file__).with_name("panel.html"), media_type="text/html",
                        headers={"Cache-Control": "no-store"})


@contextmanager
def serve_panel(directory, port, *, replay=False, label=None, control=None):
    monitor = PanelMonitor(directory)
    monitor.record({"status": "stopped", "detail": label or ("Simulation replay" if replay else "Simulated task")})
    app = create_app(monitor, directory, submit_text=None if replay else monitor.submit_text)

    monitor.agents = agent_panel.AgentFeed(directory, replay)

    async def agent_page(request):
        return FileResponse(agent_panel.PAGE, headers={"Cache-Control": "no-store"})

    def agent_state(request):
        since = request.query_params.get("since", "0")
        if request.query_params.get("run") not in (None, "", monitor.agents.root.name):
            since = "0"
        return JSONResponse(monitor.agents.snapshot(int(since) if since.isdecimal() and len(since) <= 9 else 0),
                            headers={"Cache-Control": "no-store"})

    wrist_records = VlmRecordStore()
    wrist_dir = Path(directory) / "blender"

    def wrist_state(request):
        since = request.query_params.get("since", "")
        cursor = int(since) if since.isdecimal() and len(since) <= 9 else -1
        return JSONResponse(wrist_records.records(wrist_dir, since=cursor), headers={"Cache-Control": "no-store"})

    def wrist_image(request):
        query = request.query_params
        path = wrist_records.image_path(wrist_dir, query.get("record", ""), query.get("path", ""))
        return FileResponse(path) if path and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"} else JSONResponse({}, status_code=404)

    def call_detail(request):
        params = request.path_params
        call = agent_panel.call_detail(directory, params["number"], params["tool"], params["index"])
        return JSONResponse(call, status_code=200 if call else 404, headers={"Cache-Control": "no-store"})

    def navigation_view(request):
        file = agent_panel.navigation_file(directory, request.path_params["name"])
        return FileResponse(file, media_type="image/png") if file else JSONResponse({}, status_code=404)

    app.router.routes[:0] = [Route("/api/agents", agent_state), Route("/agents", agent_page),
                             Route("/api/calls/{number:int}/{tool}/{index:int}", call_detail),
                             Route("/api/wrist/vlm", wrist_state),
                             Route("/api/wrist/vlm/image", wrist_image),
                             Route("/navigation/{name:path}", navigation_view)]

    async def blender_page(request):
        return FileResponse(blender_panel.PAGE, headers={"Cache-Control": "no-store"})

    outer_calls = blender_panel.OuterCalls()

    def blender_state(request):
        return JSONResponse(blender_panel.snapshot(Path(directory), outer_calls), headers={"Cache-Control": "no-store"})

    def blender_view(request):
        file = blender_panel.view_file(Path(directory) / "blender", request.path_params["name"])
        return FileResponse(file, media_type="image/png") if file else JSONResponse({}, status_code=404)

    app.router.routes[:0] = [Route("/", agent_page), Route("/records", records_page),
                             Route("/blender", blender_page),
                             Route("/api/blender", blender_state),
                             Route("/blender/{name:path}", blender_view)]
    if control is not None:
        # The operator must never see judge events, run files or monitor-only routes.
        app = control.app()
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning",
                                           access_log=False, timeout_graceful_shutdown=2))
    # create_server enables address reuse on Linux so a finished task can be
    # opened immediately in replay on the same localhost port.
    with socket.create_server(("127.0.0.1", port)) as listener:
        thread = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        try:
            deadline = monotonic() + 10
            while not server.started:
                if not thread.is_alive() or monotonic() >= deadline:
                    raise RuntimeError("VLM panel failed to start")
                sleep(.02)
            print(f"VLM panel http://127.0.0.1:{listener.getsockname()[1]}"
                  f"\nRecording directory: {directory}", flush=True)
            yield monitor
        finally:
            monitor.close_input()
            server.should_exit = True
            thread.join()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="Recorded task directory under runs/ (or absolute path)")
    parser.add_argument("--port", type=int, default=PORT)
    args = parser.parse_args()
    if args.run:
        directory = args.run.resolve() if args.run.is_dir() else RUNS / args.run
        if not (directory / "vlm_io").is_dir():
            parser.error(f"No VLM records under {directory}")
    else:
        sessions = sorted(path.parent for path in RUNS.glob("*/vlm_io")
                          if any(path.glob("*/*/request.json")))
        if not sessions:
            parser.error("No recorded simulation task yet. Run 'bash stretch_benchmark/run.sh run R01' first.")
        directory = sessions[-1]
    with serve_panel(directory, args.port, replay=True):
        try:
            Event().wait()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
