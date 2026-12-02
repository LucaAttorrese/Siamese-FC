"""CameraAPI._worker_loop waits with time.sleep, not with the coarse Event timeout (cuasp_siamfc,
2026-12-01): on Windows Event.wait(14.3 ms) took 17 ms median (p90 26 ms) and the worker skipped
~15 % of the 62.6 fps frames in the first live test. Deterministic: no real timing is measured."""

from __future__ import annotations

from threading import Event, Lock
import types

from suncubes import camera as cam


class _App:
    def __init__(self, stop: Event, n: int):
        self.calls, self._stop, self._n = 0, stop, n

    def process_once(self, now_ns):
        self.calls += 1
        if self.calls >= self._n:
            self._stop.set()
        return f"sample-{self.calls}"


class _NoTimeoutWaitEvent(Event):
    def wait(self, timeout=None):  # the worker must not sleep through the Event any more
        raise AssertionError("worker loop waited on the stop event")


def test_worker_loop_sleeps_with_time_sleep_and_stops(monkeypatch):
    stop = _NoTimeoutWaitEvent()
    api = cam.CameraAPI.__new__(cam.CameraAPI)
    api._stop_event, api._lock, api._latest_sample = stop, Lock(), None
    api._app = _App(stop, n=5)
    sleeps = []
    fake_clock = [100.0]
    monkeypatch.setattr(cam, "time", types.SimpleNamespace(
        monotonic=lambda: fake_clock[0], monotonic_ns=lambda: int(fake_clock[0] * 1e9),
        sleep=lambda s: (sleeps.append(s), fake_clock.__setitem__(0, fake_clock[0] + s))))
    period = 1.0 / 70.0

    api._worker_loop(period)

    assert api._app.calls == 5 and api._latest_sample == "sample-5"
    assert len(sleeps) == 5 and all(abs(s - period) < 1e-9 for s in sleeps)
