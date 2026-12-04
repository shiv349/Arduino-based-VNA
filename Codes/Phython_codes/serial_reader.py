"""Sample sources (real serial + synthetic) and the thread-safe hand-off queue.

This module has NO Qt dependency.  Producer threads push `Sample` and
`StatusEvent` objects into an `RxPipe`; the GUI drains the pipe from its own
timer.  Producers never block on the GUI, and nothing is ever overwritten.
"""
import queue
import threading
import time
from dataclasses import dataclass

import numpy as np

import glob

from vna_math import (Sample, parse_line, parse_volt_line, ideal_dut_gamma, raw_detector_response,
                      sim_thru_response, SIM_KIT)

import sys
import traceback

_serial_import_error = ""
try:
    import serial
    from serial.tools import list_ports
    if not hasattr(serial, "Serial"):
        raise ImportError("a different package named 'serial' shadows pyserial")
except ImportError as _e:
    serial = None
    list_ports = None
    _serial_import_error = str(_e)


def serial_problem():
    """Empty string if pyserial works, else an exact description + fix for THIS interpreter."""
    if serial is not None:
        return ""
    py = sys.executable
    if "shadows" in _serial_import_error:
        return (f"The wrong 'serial' package is installed for {py}. Fix: {py} -m pip uninstall -y serial ; "
                f"{py} -m pip install --force-reinstall pyserial")
    return (f"pyserial is not installed for the Python running this app ({py}). Fix: {py} -m pip install pyserial "
            f"(then restart the app)")


def serial_available():
    return serial is not None


def list_serial_ports():
    """pyserial's list plus a device-file scan (macOS: /dev/cu.usb*, Linux: ttyUSB/ttyACM)."""
    ports = []
    if list_ports is not None:
        ports += [p.device for p in list_ports.comports()]
    for pat in ("/dev/cu.usb*", "/dev/cu.wchusb*", "/dev/cu.SLAB*", "/dev/ttyUSB*", "/dev/ttyACM*"):
        ports += glob.glob(pat)
    ports = sorted(set(ports), key=lambda p: ("/tty." in p, "luetooth" in p, p))   # cu.* first, Bluetooth last
    return ports


def explain_serial_error(err, port=""):
    """Turn a raw pyserial/OS error into the message plus a likely fix."""
    t = str(err).lower(); hint = ""
    if "bluetooth" in port.lower():
        hint = "That is a Bluetooth port, not the Arduino. Pick /dev/cu.usbmodem… or /dev/cu.usbserial…, then press Refresh."
    elif "busy" in t or "multiple access" in t or "readiness" in t:
        hint = ("The port is in use or was grabbed by another program: close the Arduino IDE Serial Monitor/Plotter, "
                "any other copy of this app, screen/minicom. In Terminal, `lsof /dev/cu.usb*` shows who holds it. "
                "Then Disconnect/Connect again (unplug and replug if it persists).")
    elif "errno 22" in t or "inappropriate ioctl" in t or "errno 25" in t or "not a typewriter" in t:
        hint = "That device is not a usable serial port (or the baud rate is unsupported). Choose /dev/cu.usbmodem… or /dev/cu.usbserial… and a standard baud rate."
    elif "permission" in t or "operation not permitted" in t:
        hint = "Permission denied for the port. Linux: add your user to the 'dialout' group. Mac: close other apps using it."
    elif "no such file" in t or "could not open" in t or "errno 6" in t or "errno 2" in t:
        hint = "The port no longer exists (board unplugged or re-enumerated). Replug, press Refresh, select it again."
    return f"Serial error ({type(err).__name__}): {err}. {hint}".strip()


@dataclass(frozen=True)
class StatusEvent:
    message: str
    level: str = "info"        # "info" | "ok" | "error"


class RxPipe:
    """Thread-safe FIFO between producer threads and the GUI thread.

    * put() never blocks (a stalled GUI must not stall the serial port).
    * Capacity is large (default 200k samples ~ minutes of data at 1 kHz); if it is
      ever exceeded the overflow is *counted* in `dropped` and shown in the UI
      instead of being lost silently.
    """
    def __init__(self, maxsize=200_000):
        self._q = queue.Queue(maxsize)
        self._lock = threading.Lock()
        self.received = 0
        self.dropped = 0

    def put(self, item):
        try:
            self._q.put_nowait(item)
        except queue.Full:
            with self._lock:
                self.dropped += 1
            return
        with self._lock:
            self.received += 1

    def drain(self, max_items=4096):
        out = []
        get = self._q.get_nowait
        try:
            while len(out) < max_items:
                out.append(get())
        except queue.Empty:
            pass
        return out

    def clear(self):
        n = 0
        try:
            while True:
                self._q.get_nowait(); n += 1
        except queue.Empty:
            return n

    def qsize(self):
        return self._q.qsize()


class SerialWorker(threading.Thread):
    """Reads newline-terminated records from an Arduino and pushes Samples."""
    MAX_JUNK = 65536

    def __init__(self, port, baudrate, pipe):
        super().__init__(daemon=True, name="SerialWorker")
        self.port, self.baudrate, self.pipe = port, baudrate, pipe
        self._stop_evt = threading.Event()
        self.bad_lines = 0
        self.good_lines = 0
        self.last_bad = ""
        self.connected_at = None
        self.cw_freq_hz = 30e6        # used for lines that carry no frequency (I_Volt/Q_Volt)

    def run(self):
        if serial is None:
            self.pipe.put(StatusEvent(serial_problem(), "error"))
            return
        ser = None
        try:
            ser = serial.Serial(self.port, self.baudrate, timeout=0.05)
            if self._stop_evt.wait(1.8):              # Arduino auto-reset on open
                return
            ser.reset_input_buffer()
            self.connected_at = time.monotonic()
            self.pipe.put(StatusEvent(f"Connected to {self.port} at {self.baudrate} baud.", "ok"))
            buf = bytearray()
            while not self._stop_evt.is_set():
                chunk = ser.read(ser.in_waiting or 1)   # bulk read: no per-line syscall overhead
                if not chunk:
                    continue
                buf.extend(chunk)
                *lines, rest = buf.split(b"\n")
                buf = bytearray(rest)
                if len(buf) > self.MAX_JUNK:            # runaway garbage without newline
                    buf.clear()
                for raw in lines:
                    text = raw.decode("utf-8", errors="replace").strip()
                    if not text:
                        continue
                    try:
                        sample, _ = parse_line(text)
                    except (ValueError, TypeError, OverflowError):
                        try:
                            sample, _ = parse_volt_line(text, self.cw_freq_hz)
                        except (ValueError, TypeError, OverflowError):
                            self.bad_lines += 1
                            self.last_bad = text[:80]
                            continue
                    self.good_lines += 1
                    self.pipe.put(sample)
        except Exception as e:                          # port vanished, permission, ...
            traceback.print_exc()                       # full traceback also goes to the terminal
            self.pipe.put(StatusEvent(explain_serial_error(e, self.port), "error"))
        finally:
            if ser is not None:
                try: ser.close()
                except Exception: pass

    def stop(self):
        self._stop_evt.set()
        if self.is_alive() and threading.current_thread() is not self:
            self.join(1.5)


class SimulatedWorker(threading.Thread):
    """Synthetic stand-in for the Arduino: same Sample stream, same pipe.

    The stream is the *raw, imperfect detector output* (fixture capacitance,
    offset, gain, source match, noise).  It only becomes a meaningful Gamma after
    the normal calibration path, exactly like real hardware.  `set_connected`
    emulates plugging in OPEN / SHORT / LOAD / THRU or a DUT profile.
    """
    STANDARDS = ("open", "short", "load", "thru")

    def __init__(self, pipe, profile="Transmission-line mismatch", start_hz=25e6, stop_hz=35e6,
                 step_hz=250e3, rate_pps=120.0, kit=None, noise=0.0015, seed=None):
        super().__init__(daemon=True, name="SimulatedWorker")
        self.pipe = pipe; self.kit = kit or SIM_KIT; self.noise = float(noise)
        self._rng = np.random.default_rng(seed)
        self._lock = threading.Lock(); self._stop_evt = threading.Event()
        self._connected = profile; self._rate = float(rate_pps); self._paused = False
        self._sid = 0; self._idx = 0; self._freqs = []
        self.set_sweep(start_hz, stop_hz, step_hz)

    # ---- thread-safe controls -------------------------------------------
    def set_sweep(self, start_hz, stop_hz, step_hz):
        n = int(np.floor((stop_hz - start_hz) / step_hz + 1e-9)) + 1
        with self._lock:
            self._freqs = [int(round(start_hz + k * step_hz)) for k in range(max(n, 1))]
            self._idx = 0

    def set_rate(self, rate_pps):
        with self._lock: self._rate = max(1.0, float(rate_pps))

    def set_connected(self, name):
        with self._lock: self._connected = name; self._idx = 0

    def set_paused(self, paused):
        with self._lock: self._paused = bool(paused)

    def restart(self):
        with self._lock: self._idx = 0

    # ---- producer ---------------------------------------------------------
    def _next_sample_locked(self):
        f = self._freqs[self._idx]; self._idx = (self._idx + 1) % len(self._freqs)
        self._sid += 1; name = self._connected
        nz = self._rng.normal(0.0, self.noise, 2) if self.noise > 0 else (0.0, 0.0)
        if name == "thru":
            m = sim_thru_response(f, self.kit) + complex(nz[0], nz[1])
            return Sample(f, m.real, m.imag, self._sid, "SIM", "TR1")
        if name == "open": g = complex(self.kit.gamma_open(f))
        elif name == "short": g = complex(self.kit.gamma_short(f))
        elif name == "load": g = complex(self.kit.gamma_load(f))
        else: g = complex(ideal_dut_gamma(name, f))
        m = raw_detector_response(g, f) + complex(nz[0], nz[1])
        return Sample(f, float(m.real), float(m.imag), self._sid, "SIM", "IQ1", g)

    def run(self):
        last = time.perf_counter(); credit = 0.0
        while not self._stop_evt.is_set():
            now = time.perf_counter(); dt = now - last; last = now
            with self._lock:                      # compute + put atomically (see set_connected)
                if self._paused:
                    credit = 0.0
                else:
                    credit = min(credit + dt * self._rate, 500.0)
                    n = int(credit); credit -= n
                    for _ in range(n):
                        self.pipe.put(self._next_sample_locked())
            self._stop_evt.wait(0.004)

    def stop(self):
        self._stop_evt.set()
        if self.is_alive() and threading.current_thread() is not self:
            self.join(1.5)
