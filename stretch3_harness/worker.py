"""One synchronous caller, one long-lived local subprocess, no listening ports."""
import json
from queue import Empty, Queue
import subprocess
from threading import Thread
from time import monotonic


class Worker:
    def __init__(self, command, *, env=None, timeout=90, log=None):
        self.command, self.env, self.timeout, self.log = command, env, timeout, log
        self.process = None

    def _read(self, process, replies):
        with process.stdout:
            for line in process.stdout:
                if line.startswith("@@RESULT "):
                    replies.put(line[9:])
                else:
                    print(line, file=self.log, end="", flush=True)
        replies.put(None)

    def request(self, data):
        start = monotonic()
        cold = self.process is None or self.process.poll() is not None
        if cold:
            self.close()
            self.process = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, encoding="utf8", errors="replace", env=self.env)
            self.replies = Queue()
            self.reader = Thread(target=self._read, args=(self.process, self.replies), daemon=True)
            self.reader.start()
        child = self.process
        try:
            child.stdin.write(json.dumps(data, allow_nan=False) + "\n")
            child.stdin.flush()
            try:
                line = self.replies.get(timeout=self.timeout)
            except Empty:
                raise subprocess.TimeoutExpired(self.command, self.timeout) from None
            if line is None:
                raise OSError(f"Worker exited before replying: {self.command[0]}")
            result = json.loads(line)
            if "error" in result:
                raise ValueError(result["error"])
            return dict(result, pid=child.pid, cold=cold, elapsed_s=round(monotonic() - start, 4))
        except BaseException:
            self.close()
            raise

    def close(self):
        child, self.process = self.process, None
        if child is None:
            return
        try:
            child.stdin.close()
        except BrokenPipeError:
            pass
        try:
            child.wait(timeout=4)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()
        self.reader.join(timeout=2)
