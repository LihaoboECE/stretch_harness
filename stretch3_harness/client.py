"""Reuse Stretch's ZMQ client without importing its optional agent/LLM stack."""

import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import stretch


# Importing stretch.agent runs its __init__, which also imports mapping and LLMs.
# Load the unchanged client file under our own module name instead.
_spec = spec_from_file_location(
    "stretch3_harness._stretch_zmq_client",
    Path(stretch.__file__).parent / "agent" / "zmq_client.py",
)
_upstream = module_from_spec(_spec)
sys.modules[_spec.name] = _upstream
_spec.loader.exec_module(_upstream)


class RobotClient(_upstream.HomeRobotZmqClient):
    """Original motion methods with monotonic RGB-D/state acknowledgements."""

    motion_guard = None

    def send_message(self, message):
        if self.motion_guard:
            self.motion_guard()
        return super().send_message(message)

    def _update_obs(self, obs):
        # Delayed RGB-D must not undo an acknowledgement already received on 4403.
        with self._obs_lock:
            self._obs = obs
            self._last_step = max(self._last_step, obs["step"])
            if self._iter <= 0:
                self._iter = max(self._last_step, self._iter)
