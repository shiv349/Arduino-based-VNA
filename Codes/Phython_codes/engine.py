"""Measurement engine: samples in -> calibrated Gamma, sweep traces, history out.

Qt-free and serial-free.  The GUI feeds it batches of Samples and reads back
results; tests can drive it directly.
"""
from collections import deque
from dataclasses import dataclass, field, replace

import numpy as np

from vna_math import (CalKit, RawFrontEnd, SOLTCalibration, StandardCapture,
                      CalibrationRangeError, raw_to_iq, volts_to_iq)


@dataclass(frozen=True)
class Reading:
    sample: object
    gamma: complex
    calibrated: bool


@dataclass
class BatchResult:
    processed: int = 0
    reading: Reading = None          # last displayable reflection reading in the batch
    finished: str = None             # name of a standard whose capture just completed
    messages: list = field(default_factory=list)


class MeasurementEngine:
    def __init__(self, kit=None, history_len=50_000):
        self.frontend = RawFrontEnd()
        self.cal = SOLTCalibration(kit or CalKit())
        self.history = deque(maxlen=history_len)      # (Sample, gamma, calibrated)
        self.samples_total = 0
        self.dirty = False
        self._sweep = {}          # freq_hz -> gamma (latest value per frequency)
        self._truth_err = {}      # simulation only
        self._s21 = {}
        self._capture = None
        self._cache = None

    # ---- state ---------------------------------------------------------
    @property
    def capturing(self): return self._capture is not None
    @property
    def capture_name(self): return self._capture.name if self._capture else None
    @property
    def capture_status(self): return self._capture.status if self._capture else ""
    @property
    def is_calibrated(self): return self.cal.has_sol

    def set_kit(self, kit):
        try:
            self.cal.set_kit(kit)
        except ValueError:
            self.cal.kit = kit
        self.clear_traces()

    def clear_traces(self):
        self._sweep.clear(); self._truth_err.clear(); self._cache = None; self.dirty = True

    def reset(self):
        self.cancel_capture(); self.cal.clear(); self.history.clear(); self.clear_traces()

    # ---- capture ----------------------------------------------------------
    def start_capture(self, name, n_avg=4):
        self._capture = StandardCapture(name, n_avg)

    def cancel_capture(self):
        self._capture = None

    def _finish_capture(self):
        cap, self._capture = self._capture, None
        freqs, vals = cap.result()
        self.cal.set_standard(cap.name, freqs, vals)
        msg = f"{cap.name.upper()} captured: {freqs.size} points, {cap.n_avg} sweep(s) averaged."
        try:
            solved = self.cal.solve()
            if "SOL" in solved: msg += " SOL error terms solved - calibration active."
        except ValueError as e:
            msg += f" Calibration solve failed: {e}"
        self.clear_traces()
        return msg

    # ---- processing -----------------------------------------------------
    def _convert_raw(self, s):
        if s.tag == "VLT1":
            i, q = volts_to_iq(s.i, s.q, self.frontend)
        else:
            i, q = raw_to_iq(s.i, s.q, self.frontend)
        return replace(s, i=i, q=q)

    def process(self, samples):
        """Process a batch in arrival order. Stops right after a capture finishes
        (remaining samples were taken with the old connection)."""
        res = BatchResult()
        for s in samples:
            res.processed += 1; self.samples_total += 1
            if s.tag in ("RAW1", "VLT1"):
                s = self._convert_raw(s)
            cap = self._capture
            if cap is not None:
                if (s.tag == "TR1") == (cap.name == "thru"):
                    if cap.add(s.freq_hz, complex(s.i, s.q)):
                        res.finished = cap.name
                        res.messages.append(self._finish_capture())
                        break
                continue
            if s.tag == "TR1":
                self._store_s21(s); continue
            r = self._reflection(s)
            if r is not None: res.reading = r
        return res

    def _store_s21(self, s):
        m = complex(s.i, s.q)
        if self.cal.has_thru:
            try: m = self.cal.correct_transmission(s.freq_hz, m)
            except CalibrationRangeError: pass
        self._s21[s.freq_hz] = m

    def _reflection(self, s):
        m = complex(s.i, s.q); g = m; calibrated = False
        if self.cal.has_sol:
            try:
                g = self.cal.correct_reflection(s.freq_hz, m); calibrated = True
            except (CalibrationRangeError, ZeroDivisionError):
                g = m
        if not (np.isfinite(g.real) and np.isfinite(g.imag)):
            return None
        self._sweep[s.freq_hz] = g; self.dirty = True
        if calibrated and s.truth is not None:
            self._truth_err[s.freq_hz] = abs(g - s.truth)
        self.history.append((s, g, calibrated))
        return Reading(s, g, calibrated)

    # ---- read-out -----------------------------------------------------------
    def trace_arrays(self):
        """(freqs_hz, gamma) sorted by frequency; cached until new data arrives."""
        if self._cache is None or self.dirty:
            keys = np.fromiter(sorted(self._sweep), dtype=np.int64, count=len(self._sweep))
            vals = np.fromiter((self._sweep[k] for k in keys), dtype=complex, count=keys.size)
            self._cache = (keys, vals); self.dirty = False
        return self._cache

    def max_truth_error(self):
        return max(self._truth_err.values()) if self._truth_err else None
