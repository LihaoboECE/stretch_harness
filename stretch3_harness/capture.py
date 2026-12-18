"""Read-only Stretch client; only completed, fresh observations enter the map."""

from threading import Condition

from stretch.agent.zmq_client import HomeRobotZmqClient


class MapReceiver(HomeRobotZmqClient):
    def __init__(self, **kwargs):
        self.frames = Condition()
        self.head_count = 0
        self.servo_count = 0
        self.state_count = 0
        self.head_time = self.servo_time = self.state_time = self.wrist_rgb_time = 0
        super().__init__(start_immediately=False, enable_rerun_server=False, **kwargs)
        # No action socket or action-port tunnel is available to the GPU service.
        self.send_socket.disconnect(self.send_address)
        if not self.start():
            raise TimeoutError("Stretch bridge did not provide all observation streams")

    def send_action(self, *args, **kwargs):
        raise RuntimeError("The GPU map receiver cannot command the robot")

    def send_message(self, message):
        raise RuntimeError("The GPU map receiver cannot command the robot")

    def _update_obs(self, obs):
        with self.frames:
            super()._update_obs(obs)
            self.geometry_exclude = obs.get("geometry_exclude")
            self.head_time = obs["capture_started_ns"]
            self.head_bridge = obs.get("bridge_id")
            self.head_count += 1
            self.frames.notify_all()

    def update_servo(self, message):
        with self.frames:
            if self._state is None or message is None:
                return
            super().update_servo(message)
            self.servo_time = message["capture_started_ns"]
            self.wrist_bridge = message.get("bridge_id")
            self.wrist_rgb_time = message.get("wrist_rgb_capture_ns", self.servo_time)
            self.servo_count += 1
            self.frames.notify_all()

    def _update_state(self, state):
        with self.frames:
            super()._update_state(state)
            self.state_time = state["capture_started_ns"]
            self.state_count += 1
            self.frames.notify_all()

    def message_counts(self):
        with self.frames:
            return self.head_count, self.servo_count, self.state_count

    def capture_if_resumed(self, counts):
        """Poll without blocking map RPCs while one or more streams are down."""
        with self.frames:
            if not all(now > before for now, before in zip(self.message_counts(), counts)):
                return None
            return self._current_frames()

    def _current_frames(self, *, include_wrist=True):
        # Called under the shared condition so the accepted payloads stay pinned.
        head = self.get_observation(max_iter=0)
        if getattr(self, "geometry_exclude", None) is not None:
            head.geometry_exclude = self.geometry_exclude
        wrist = self.get_servo_observation() if include_wrist else None
        state = dict(self._state)
        if state.get("bridge_id") and (state["bridge_id"] != self.head_bridge or
                                       state["bridge_id"] != self.wrist_bridge):
            raise RuntimeError("Head, wrist and robot state are from different T4 sessions")
        state["camera_capture_ns"] = {"head": self.head_time, "wrist": self.servo_time, "wrist_rgb": self.wrist_rgb_time}
        return head, wrist, state

    def navigation_frames(self, previous, max_lag_ns):
        """Consume a newer head/state pair without waiting for another wrist image."""
        with self.frames:
            if (self.head_time <= previous["head"] or self.state_time <= previous["state"]
                    or abs(self.state_time - self.head_time) > max_lag_ns):
                return None
            # Use robot timestamps only. Don't present an old D405 view as current.
            fresh = (self.wrist_rgb_time > previous["wrist_rgb"] and
                     abs(self.state_time - self.wrist_rgb_time) <= 500_000_000)
            return self._current_frames(include_wrist=fresh)

    def capture(self, timeout=30.0, *, after_ns=None, require_fresh_wrist_rgb=False):
        with self.frames:
            head_count, servo_count = self.head_count, self.servo_count
            state_count = self.state_count
            complete = self.frames.wait_for(
                lambda: (
                    self.head_count > head_count
                    and self.servo_count > servo_count
                    and self.state_count > state_count
                    and (after_ns is None or min(self.head_time, self.servo_time, self.state_time) > after_ns)
                    and (after_ns is None or not require_fresh_wrist_rgb or self.wrist_rgb_time > after_ns)
                ),
                timeout=timeout,
            )
            if not complete:
                threads = (("head", self._thread), ("wrist", self._servo_thread), ("state", self._state_thread))
                stopped = [name for name, thread in threads if not thread.is_alive()]
                detail = f"; stopped GPU receiver threads: {', '.join(stopped)}" if stopped else ""
                raise TimeoutError(
                    "Incomplete RGB-D/pose/state capture. "
                    f"New head/wrist/state messages: {self.head_count - head_count}/"
                    f"{self.servo_count - servo_count}/{self.state_count - state_count}; "
                    f"required after_ns={after_ns}, head/wrist/state timestamp_ns="
                    f"{self.head_time}/{self.servo_time}/{self.state_time}{detail}"
                )
            return self._current_frames()
