"""Pure math for the software-defined VNA.  No Qt, no serial, no threads.

Contents
  * Sample / parse_line      - wire-protocol records (IQ1, RAW1, TR1)
  * RawFrontEnd / raw_to_iq  - ADC counts -> volts -> normalised I/Q
  * metrics_from_gamma       - |G|, phase, VSWR, return loss, Z
  * CalKit                   - parasitic-aware definitions of the standards
  * solve_sol_terms          - vectorised 3-term one-port error-term solver
  * SOLTCalibration          - swept SOL (+ Thru transmission tracking)
  * StandardCapture          - averages repeated sweeps of one standard
  * simulation helpers       - synthetic DUTs / imperfect detector (demo only)
"""
import re
from dataclasses import dataclass
import numpy as np

# --------------------------------------------------------------------------
# Wire protocol
# --------------------------------------------------------------------------
@dataclass
class Sample:
    freq_hz: int
    i: float
    q: float
    sample_id: int = 0
    raw_line: str = ""
    tag: str = "IQ1"          # IQ1 = reflection I/Q, RAW1 = reflection ADC counts, TR1 = transmission I/Q
    truth: complex = None     # simulation only: ground-truth Gamma (never set by real hardware)


VALID_TAGS = ("IQ1", "RAW1", "TR1")   # "VLT1" (volts) is produced only by parse_volt_line


def parse_line(line):
    """Parse 'TAG,freq_hz,a,b[,sample_id]' -> (Sample, tag). Raises ValueError."""
    parts = line.strip().split(",")
    if len(parts) < 4:
        raise ValueError("Expected tag, frequency, channel 1, channel 2")
    tag = parts[0].strip().upper()
    if tag not in VALID_TAGS:
        raise ValueError(f"Unsupported record type {tag}")
    freq = float(parts[1]); a = float(parts[2]); b = float(parts[3])
    if not (np.isfinite(freq) and np.isfinite(a) and np.isfinite(b)):
        raise ValueError("Non-finite value")
    if freq <= 0:
        raise ValueError("Frequency must be positive")
    sid = int(parts[4]) if len(parts) > 4 and parts[4].strip() else 0
    return Sample(int(freq), a, b, sid, line.strip(), tag), tag


_NUM = r"([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)"
_VOLT_RE = re.compile(r"I_?Volt\s*[:=]\s*" + _NUM + r"[\s,;]+Q_?Volt\s*[:=]\s*" + _NUM, re.IGNORECASE)


def parse_volt_line(line, freq_hz):
    """Parse the Arduino-plotter style 'I_Volt:3.245 , Q_Volt:0.665'.
    The line carries no frequency, so the caller supplies one (CW frequency)."""
    m = _VOLT_RE.search(line)
    if not m:
        raise ValueError("Not an I_Volt/Q_Volt line")
    vi, vq = float(m.group(1)), float(m.group(2))
    if not (np.isfinite(vi) and np.isfinite(vq)):
        raise ValueError("Non-finite value")
    return Sample(int(freq_hz), vi, vq, 0, line.strip(), "VLT1"), "VLT1"


# --------------------------------------------------------------------------
# ADC -> Volts -> I/Q
# --------------------------------------------------------------------------
@dataclass
class RawFrontEnd:
    """Describes how RAW1 ADC counts map to a normalised complex detector value.

    Defaults model an Arduino Uno/Nano (5 V reference, 10 bit) whose detector
    outputs are biased at mid-supply.  adc0 is treated as I and adc1 as Q.
    """
    vref: float = 5.0
    bits: int = 10
    bias_v: float = 2.5       # detector output voltage that means "zero"
    scale_v: float = 2.5      # volts that map to +/-1.0 normalised units


def adc_to_volts(counts, vref=5.0, bits=10):
    """Arduino convention: LSB = Vref / 2**bits."""
    return np.asarray(counts, dtype=float) * float(vref) / float(2 ** int(bits))


def volts_to_iq(v_i, v_q, fe=None):
    fe = fe or RawFrontEnd()
    return float((v_i - fe.bias_v) / fe.scale_v), float((v_q - fe.bias_v) / fe.scale_v)


def raw_to_iq(adc0, adc1, fe=None):
    fe = fe or RawFrontEnd()
    i = (adc_to_volts(adc0, fe.vref, fe.bits) - fe.bias_v) / fe.scale_v
    q = (adc_to_volts(adc1, fe.vref, fe.bits) - fe.bias_v) / fe.scale_v
    return float(i), float(q)


# --------------------------------------------------------------------------
# Derived metrics
# --------------------------------------------------------------------------
def metrics_from_gamma(gamma, z0=50.0):
    gamma = complex(gamma); mag = abs(gamma)
    phase = float(np.degrees(np.angle(gamma)))
    vswr = None if mag >= 1 else float((1 + mag) / (1 - mag))
    rl = None if mag < 1e-15 else float(-20 * np.log10(mag))
    den = 1 - gamma
    z = None if abs(den) < 1e-12 else complex(z0 * (1 + gamma) / den)
    return {"magnitude": float(mag), "phase_deg": phase, "vswr": vswr,
            "return_loss_db": rl, "z_ohm": z}


# --------------------------------------------------------------------------
# Calibration kit (what the standards REALLY look like)
# --------------------------------------------------------------------------
@dataclass
class CalKit:
    """Standard definitions, including the standards' own parasitics.

    open_c  : fringing capacitance polynomial C(f)=c0+c1 f+c2 f^2+c3 f^3  [F, F/Hz, ...]
    short_l : residual inductance polynomial L(f)=l0+l1 f+...             [H, H/Hz, ...]
    *_delay_s : one-way offset delay of the standard                       [s]
    load_ohm  : load impedance (complex allowed)
    thru_delay_s : one-way delay of the through connection                 [s]

    These parasitics belong to the *standards*.  Parasitics of the test set
    itself (fixture shunt C, connector, detector offset...) are removed by the
    error-term solution in SOLTCalibration.
    """
    z0: float = 50.0
    open_c: tuple = (60e-15, 0.0, 0.0, 0.0)
    open_delay_s: float = 0.0
    short_l: tuple = (0.0, 0.0, 0.0, 0.0)
    short_delay_s: float = 0.0
    load_ohm: complex = 50.0 + 0j
    thru_delay_s: float = 0.0

    @staticmethod
    def _poly(c, f):
        return c[0] + c[1] * f + c[2] * f ** 2 + c[3] * f ** 3

    def gamma_open(self, freq_hz):
        f = np.asarray(freq_hz, dtype=float); w = 2 * np.pi * f
        jb = 1j * w * self._poly(self.open_c, f) * self.z0
        return (1 - jb) / (1 + jb) * np.exp(-2j * w * self.open_delay_s)

    def gamma_short(self, freq_hz):
        f = np.asarray(freq_hz, dtype=float); w = 2 * np.pi * f
        jx = 1j * w * self._poly(self.short_l, f)
        return (jx - self.z0) / (jx + self.z0) * np.exp(-2j * w * self.short_delay_s)

    def gamma_load(self, freq_hz):
        zl = complex(self.load_ohm)
        return np.full(np.shape(freq_hz), (zl - self.z0) / (zl + self.z0), dtype=complex)

    def s21_thru(self, freq_hz):
        return np.exp(-2j * np.pi * np.asarray(freq_hz, dtype=float) * self.thru_delay_s)


# --------------------------------------------------------------------------
# One-port error model:   m = e00 + t*G / (1 - e11*G)
#   e00 = directivity / detector offset, e11 = source match, t = e10*e01 tracking
# --------------------------------------------------------------------------
def solve_sol_terms(m_open, m_short, m_load, g_open, g_short, g_load, max_cond=1e8):
    """Solve (e00, e11, t) for every frequency at once.

    Rewrites the model as the linear system  m = x1 + x2*G + x3*G*m  with
    x1=e00, x2=t-e00*e11, x3=e11, and solves a batched 3x3 system.
    """
    mo, ms, ml = (np.atleast_1d(np.asarray(v, dtype=complex)) for v in (m_open, m_short, m_load))
    go, gs, gl = (np.broadcast_to(np.asarray(v, dtype=complex), mo.shape) for v in (g_open, g_short, g_load))
    A = np.empty(mo.shape + (3, 3), dtype=complex)
    for k, (g, m) in enumerate(((go, mo), (gs, ms), (gl, ml))):
        A[..., k, 0] = 1.0; A[..., k, 1] = g; A[..., k, 2] = g * m
    y = np.stack([mo, ms, ml], axis=-1)[..., None]
    if not np.all(np.isfinite(A)) or np.max(np.linalg.cond(A)) > max_cond:
        raise ValueError("Standards are not distinguishable (check OPEN/SHORT/LOAD connections)")
    x = np.linalg.solve(A, y)[..., 0]
    e00, e11 = x[..., 0], x[..., 2]
    t = x[..., 1] + e00 * e11
    return e00, e11, t


def sol_calibrate(m_open, m_short, m_load):
    """Single-frequency ideal-standard SOL (kept for backward compatibility)."""
    e00, e11, t = (v[0] for v in solve_sol_terms(m_open, m_short, m_load, 1, -1, 0))
    def correction(m):
        u = complex(m) - e00; den = t + e11 * u
        if abs(den) < 1e-12: raise ZeroDivisionError("Calibration singularity")
        return complex(u / den)
    return correction


class CalibrationRangeError(ValueError):
    """Frequency lies outside the calibrated band."""


def _interp_c(x, xp, fp):
    return complex(np.interp(x, xp, fp.real) + 1j * np.interp(x, xp, fp.imag))


class SOLTCalibration:
    """Swept SOL one-port calibration with optional Thru transmission tracking.

    Reflection: per-frequency e00 / e11 / t from OPEN, SHORT, LOAD (CalKit-aware).
    Thru      : transmission tracking Et = measured_thru / ideal_thru, used to
                normalise TR1 (S21) measurements.  A single-port reflectometer
                cannot determine port-2 terms (e22, e33), so this is the
                reflection-SOL + transmission-tracking subset of SOLT.
    """
    SOL = ("open", "short", "load")

    def __init__(self, kit=None):
        self.kit = kit or CalKit()
        self.raw = {}                 # name -> (freqs int64 sorted, values complex)
        self._grid = None; self._e00 = self._e11 = self._t = None; self._tol = 1.0
        self._tgrid = None; self._et = None; self._ttol = 1.0

    # -- bookkeeping -------------------------------------------------------
    def clear(self):
        self.raw.clear(); self._grid = self._e00 = self._e11 = self._t = None
        self._tgrid = self._et = None

    @property
    def has_sol(self): return self._grid is not None
    @property
    def has_thru(self): return self._tgrid is not None
    def missing_sol(self): return [n for n in self.SOL if n not in self.raw]

    def set_standard(self, name, freqs_hz, values):
        if name not in self.SOL + ("thru",): raise ValueError(f"Unknown standard {name}")
        f = np.asarray(freqs_hz, dtype=np.int64); v = np.asarray(values, dtype=complex)
        if f.size == 0 or f.shape != v.shape: raise ValueError("Empty or mismatched standard data")
        order = np.argsort(f); self.raw[name] = (f[order], v[order])

    def set_kit(self, kit):
        self.kit = kit
        if self.raw: self.solve()

    def summary(self):
        marks = "  ".join(f"{n.upper()} {'✓' if n in self.raw else '—'}" for n in self.SOL + ("thru",))
        if self.has_sol:
            return f"{marks}   |   SOL solved: {self._grid.size} pts, {self._grid[0]/1e6:.3f}–{self._grid[-1]/1e6:.3f} MHz"
        return marks + "   |   not calibrated"

    # -- solve -------------------------------------------------------------
    @staticmethod
    def _tolerance(grid):
        return 1.0 if grid.size == 1 else 0.5 * float(np.min(np.diff(grid)))

    def solve(self):
        """Solve everything that has data. Returns list of solved items; raises ValueError."""
        solved = []
        if not self.missing_sol():
            common = self.raw["open"][0]
            for n in ("short", "load"): common = np.intersect1d(common, self.raw[n][0])
            if common.size == 0: raise ValueError("OPEN/SHORT/LOAD share no common frequencies")
            pick = lambda n: self.raw[n][1][np.searchsorted(self.raw[n][0], common)]
            e00, e11, t = solve_sol_terms(pick("open"), pick("short"), pick("load"),
                                          self.kit.gamma_open(common), self.kit.gamma_short(common),
                                          self.kit.gamma_load(common))
            if np.min(np.abs(t)) < 1e-6: raise ValueError("Reflection tracking is ~0 (no signal?)")
            self._grid, self._e00, self._e11, self._t = common, e00, e11, t
            self._tol = self._tolerance(common); solved.append("SOL")
        if "thru" in self.raw:
            f, m = self.raw["thru"]
            self._tgrid, self._et = f, m / self.kit.s21_thru(f)
            self._ttol = self._tolerance(f); solved.append("THRU")
        return solved

    # -- apply -------------------------------------------------------------
    def correct_reflection(self, freq_hz, measured):
        if not self.has_sol: raise CalibrationRangeError("No SOL calibration")
        g = self._grid
        if freq_hz < g[0] - self._tol or freq_hz > g[-1] + self._tol:
            raise CalibrationRangeError(f"{freq_hz/1e6:.3f} MHz outside calibrated band")
        e00 = _interp_c(freq_hz, g, self._e00); e11 = _interp_c(freq_hz, g, self._e11)
        t = _interp_c(freq_hz, g, self._t)
        u = complex(measured) - e00; den = t + e11 * u
        if abs(den) < 1e-12: raise ZeroDivisionError("Calibration singularity")
        return u / den

    def correct_transmission(self, freq_hz, measured):
        if not self.has_thru: raise CalibrationRangeError("No THRU calibration")
        g = self._tgrid
        if freq_hz < g[0] - self._ttol or freq_hz > g[-1] + self._ttol:
            raise CalibrationRangeError(f"{freq_hz/1e6:.3f} MHz outside THRU band")
        return complex(measured) / _interp_c(freq_hz, g, self._et)


class StandardCapture:
    """Averages n_avg full sweeps of one connected standard.

    A sweep boundary is a frequency that is <= the previous one.  Samples
    before the first boundary are discarded so every sweep is complete; the
    capture is finished by the boundary that would start sweep n_avg+1.
    A stream that stays on one frequency simply counts one sample per sweep.
    """
    def __init__(self, name, n_avg=4):
        self.name = name; self.n_avg = max(1, int(n_avg))
        self._sum = {}; self._cnt = {}; self._prev = None
        self._synced = False; self._sweeps = 0; self.done = False

    def add(self, freq_hz, value):
        if self.done: return True
        if self._prev is not None and freq_hz <= self._prev:
            if self._synced:
                if self._sweeps >= self.n_avg:
                    self.done = True; return True
            self._synced = True; self._sweeps += 1
        self._prev = freq_hz
        if self._synced:
            self._sum[freq_hz] = self._sum.get(freq_hz, 0j) + complex(value)
            self._cnt[freq_hz] = self._cnt.get(freq_hz, 0) + 1
        return False

    @property
    def status(self):
        if not self._synced: return "waiting for sweep start"
        return f"sweep {min(self._sweeps, self.n_avg)}/{self.n_avg}"

    def result(self):
        f = np.array(sorted(self._sum), dtype=np.int64)
        return f, np.array([self._sum[k] / self._cnt[k] for k in f], dtype=complex)


# --------------------------------------------------------------------------
# Simulation helpers (demonstration only - never hardware data)
# --------------------------------------------------------------------------
DUT_PROFILES = ("Transmission-line mismatch", "Matched 50 Ω load", "Open circuit",
                "Short circuit", "Resonant mismatch", "Fixed 25% reflection")

SIM_FIXTURE_C = 12e-12        # shunt parasitic capacitance of the simulated test set
SIM_KIT = CalKit()            # the simulated physical standards


def ideal_dut_gamma(profile, freq_hz):
    """Ground-truth one-port DUT models used only by the ideal demonstration."""
    f = float(freq_hz); x = (f - 30e6) / 10e6
    if profile == "Matched 50 Ω load": return 0.008 * np.exp(1j * 2 * np.pi * x)
    if profile == "Open circuit": return 0.995 * np.exp(1j * 0.015 * x)
    if profile == "Short circuit": return 0.995 * np.exp(1j * (np.pi + 0.015 * x))
    if profile == "Fixed 25% reflection":
        return 0.25 * np.exp(1j * (2 * np.pi * (f - 25e6) / 10e6 * 1.3 + 0.3))
    if profile == "Resonant mismatch":
        mag = 0.72 - 0.56 * np.exp(-((f - 30.7e6) / (0.8e6)) ** 2)
        phase = 0.35 + 2 * np.pi * (f - 25e6) / 10e6 * 1.8
        return mag * np.exp(1j * phase)
    mag = 0.38 + 0.05 * np.cos(2 * np.pi * (f - 25e6) / 10e6 * 1.7)
    phase = 2 * np.pi * (f - 25e6) / 10e6 * 3.2 + 0.65
    return mag * np.exp(1j * phase)


def apply_shunt_capacitance(gamma, freq_hz, cp_f, z0=50.0):
    """Gamma seen after adding a shunt capacitance at the reference plane.
    Written in a form that stays finite for a perfect short (Gamma = -1)."""
    g = np.asarray(gamma, dtype=complex)
    jb = 1j * 2 * np.pi * float(freq_hz) * cp_f * z0
    return (2 * g - jb * (1 + g)) / (2 + jb * (1 + g))


def raw_detector_response(gamma, freq_hz, cp_f=SIM_FIXTURE_C):
    """Synthetic imperfect detector: fixture shunt C + offset + gain + source match."""
    g = apply_shunt_capacitance(gamma, freq_hz, cp_f); f = float(freq_hz)
    offset = (0.035 + 0.012j) * np.exp(1j * 2 * np.pi * (f - 25e6) / 25e6)
    gain = 0.88 * np.exp(1j * (0.12 + 0.04 * (f - 30e6) / 10e6))
    tracking = 0.07 * np.exp(1j * 0.5)
    return offset + gain * g / (1 - tracking * g)


def sim_thru_response(freq_hz, kit=SIM_KIT):
    """Synthetic transmission-channel response of a connected THRU."""
    f = float(freq_hz)
    et = 0.8 * np.exp(1j * (0.4 + 0.1 * (f - 30e6) / 10e6))
    return et * complex(kit.s21_thru(f))
