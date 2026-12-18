"""Model recording and isolated map process for one simulation."""
from contextlib import contextmanager
import os
import json
import subprocess
import sys
from time import monotonic, sleep

from rpent.planner.request_log import RecordingModel
from stretch3_harness.loop import build_model_from_env


def agent_models():
    outer = build_model_from_env()
    return dict(outer=outer, wrist=build_model_from_env("wrist", default=outer))


def operator_recorder(backend, directory, profile, monitor):
    from harness_sim.agent_panel import camera_request

    class OperatorRecorder(RecordingModel):
        def _begin(self, *args, **kwargs):
            path = super()._begin(*args, **kwargs)
            view = camera_request(path)
            monitor.agents.report(view["round"], "thinking", record=view["record"], images=view["images"],
                                  transit=view["transit"])
            return path

    return OperatorRecorder(backend, directory, profile.system_prompt)


@contextmanager
def fresh_map(directory, *, address, ports, worker=None, arm_mounts=None):
    log = directory/"map.log"
    command = [sys.executable, "-u", "-m", "stretch3_harness.gpu", "--bind", address,
               "--obs-port", str(ports[0]), "--state-port", str(ports[1]), "--servo-port", str(ports[2]),
               "--sam3-dir", os.environ["SAM3_DIR"],
               "--geometry-hz", os.getenv("GEOMETRY_HZ") or "1", "--start-padding-cells",
               os.getenv("START_PADDING_CELLS") or "0", "--urdf-path", os.getenv("ROBOT_URDF_DIR",""),
               "--output-dir", str(directory/"map")]
    if arm_mounts:
        command.extend(["--arm-mounts", json.dumps(arm_mounts)])
    with log.open("w", encoding="utf8") as stream:
        process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT)
        try:
            deadline = monotonic()+240
            while f"GPU map service ready at {address}" not in log.read_text(errors="replace"):
                if worker is not None and worker.done():
                    worker.result()
                if process.poll() is not None or monotonic() > deadline:
                    raise RuntimeError(f"Map startup failed, see {log}")
                sleep(.25)
            yield process
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(8)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
