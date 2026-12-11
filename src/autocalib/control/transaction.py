"""Persistent, single-goal ownership. A cancel acknowledgement is not a terminal result."""
import threading
import time
import uuid
from pathlib import Path
from ..storage import atomic

TERMINAL = {4, 5, 6}

class MotionTransaction:
    def __init__(self, path, controller):
        self.path = Path(path)
        self.controller = controller
        self.lock = threading.RLock()
        self.pending = None
        self.handle = None
        self.receipt = None
        self.failed = False
        self.stopped = False

    def assert_idle(self):
        if self.pending is not None or self.path.exists():
            raise RuntimeError("存在尚未确认终态的运动；禁止重发，请核对 logs/unresolved_motion.json")

    def send(self, sender, guard, trajectory_hash):
        with self.lock:
            self.assert_idle()
            guard()
            self.stopped = False
            self.failed = False
            identity = uuid.uuid4().bytes
            self.receipt = {"goal_uuid":identity.hex(),"controller":self.controller,
                "started_unix":time.time(),"trajectory_sha256":trajectory_hash,
                "state":"SENDING","terminal_confirmed":False}
            atomic(self.path,self.receipt)
            try:
                self.pending = sender(identity)
            except BaseException:
                self.failed = True
                raise
            future = self.pending
            future.add_done_callback(self._accepted)
            return future

    def _accepted(self, future):
        with self.lock:
            try:
                handle = future.result()
                if handle is None:
                    self.failed = True
                    return
                self.handle = handle
                if not handle.accepted:
                    self.finish("REJECTED")
                elif self.stopped:
                    handle.cancel_goal_async()
            except Exception:
                self.failed = True

    def finish(self, status):
        with self.lock:
            if status != "REJECTED" and status not in TERMINAL:
                raise RuntimeError("动作结果不是明确终态")
            if self.receipt:
                self.receipt.update(state=str(status),terminal_confirmed=True,finished_unix=time.time())
                atomic(self.path.parent/"motion_receipts"/(self.receipt["goal_uuid"]+".json"),self.receipt)
                self.path.unlink(missing_ok=True)
            self.pending = self.handle = None
            self.failed = False

    def stop(self):
        with self.lock:
            self.stopped = True
            # The callback attached before publication handles delayed acceptances.
            if self.handle is not None and self.handle.accepted:
                try:self.handle.cancel_goal_async()
                except Exception:self.failed = True

    def fail(self):
        with self.lock:
            self.failed = self.path.exists()
            if self.receipt and self.path.exists():
                self.receipt["state"]="TERMINAL_UNKNOWN"
                atomic(self.path,self.receipt)
            self.stop()
