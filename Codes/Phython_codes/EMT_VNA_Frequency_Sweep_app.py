"""VECTOR LAB - Qt/pyqtgraph front end.  Widgets only: all maths lives in
vna_math/engine, all I/O lives in serial_reader.  Data flow:

    worker thread --> RxPipe (thread-safe queue) --> 30 FPS GUI timer
                      --> MeasurementEngine.process() --> ONE redraw per frame
"""
import sys, time, math, csv

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from vna_math import metrics_from_gamma, CalKit, DUT_PROFILES
from engine import MeasurementEngine
from serial_reader import (RxPipe, StatusEvent, SerialWorker, SimulatedWorker, list_serial_ports, serial_available, serial_problem)

pg.setConfigOptions(antialias=True, background="#0b121a", foreground="#e6edf5")

ACCENT = "#54d6c8"; ORANGE = "#ffb454"; MUTED = "#8da3b5"; WARN = "#ff7b72"
SIM, SER = "Ideal simulation", "Arduino serial"
RENDER_INTERVAL_MS = 33          # ~30 FPS redraw cadence
MAX_DRAIN_PER_FRAME = 4000       # samples processed per frame; the rest stay queued (never dropped)
BADGE_OK = "background:#234535;color:#a7f3c6;padding:8px 12px;border-radius:7px;font-weight:800"
BADGE_WARN = "background:#513622;color:#ffd39a;padding:8px 12px;border-radius:7px;font-weight:800"
BADGE_ERR = "background:#5a2424;color:#ffb4b4;padding:8px 12px;border-radius:7px;font-weight:800"


class MetricCard(QtWidgets.QFrame):
    def __init__(self, label, value="—", hint=""):
        super().__init__()
        self.setObjectName("metricCard")
        lay = QtWidgets.QVBoxLayout(self); lay.setContentsMargins(13, 9, 13, 9); lay.setSpacing(3)
        n = QtWidgets.QLabel(label.upper()); n.setObjectName("metricLabel")
        self.value = QtWidgets.QLabel(value); self.value.setObjectName("metricValue")
        h = QtWidgets.QLabel(hint); h.setObjectName("metricHint")
        for w in (n, self.value, h): lay.addWidget(w)
    def set_value(self, v): self.value.setText(str(v))


class SmithChart(pg.PlotWidget):
    """Smith chart with constant-R / constant-X grid.

    Major (labelled, brighter): R = 0.5, 1, 2 and X = ±0.5, ±1.
    Minor (faint, labelled):    R = 0.2, 5   and X = ±0.2, ±2, ±5.
    All values are normalised to Z0.  The grid is drawn once, as two merged curve
    items, so it costs nothing per frame.
    """
    cursor_gamma = QtCore.Signal(float, float)
    MAJOR_R = (0.5, 1.0, 2.0); MAJOR_X = (0.5, 1.0)
    MINOR_R = (0.2, 5.0);      MINOR_X = (0.2, 2.0, 5.0)

    def __init__(self):
        super().__init__()
        self.setAspectLocked(True)
        self.setXRange(-1.22, 1.22, padding=0); self.setYRange(-1.22, 1.22, padding=0)
        self.setLabel("bottom", "Real(Γ)"); self.setLabel("left", "Imag(Γ)")
        pi = self.getPlotItem(); pi.hideButtons(); pi.setMenuEnabled(False)
        pi.getViewBox().setMouseEnabled(x=False, y=False)
        self._draw_grid()
        self.trace = self.plot([], [], pen=pg.mkPen(ORANGE, width=2.2)); self.trace.setZValue(10)
        self.point = pg.ScatterPlotItem(size=13, brush=pg.mkBrush(ACCENT), pen=pg.mkPen("#f3fffe", width=1.2))
        self.point.setZValue(11); self.addItem(self.point)
        dash = pg.mkPen("#6d8797", style=QtCore.Qt.PenStyle.DashLine)
        self.cursor_v = pg.InfiniteLine(angle=90, movable=False, pen=dash)
        self.cursor_h = pg.InfiniteLine(angle=0, movable=False, pen=dash)
        self.addItem(self.cursor_v, ignoreBounds=True); self.addItem(self.cursor_h, ignoreBounds=True)
        self.scene().sigMouseMoved.connect(self._mouse_moved)

    # -- static grid ---------------------------------------------------------
    @staticmethod
    def r_circle(r):
        t = np.linspace(0, 2 * np.pi, 361); c = r / (1 + r); rad = 1 / (1 + r)
        return c + rad * np.cos(t), rad * np.sin(t)

    @staticmethod
    def x_arc(x):
        # r -> infinity maps to Gamma = 1; geometric tail keeps the arc smooth there
        r = np.concatenate([np.linspace(0, 2, 240), np.geomspace(2, 1e4, 300)[1:]])
        g = (r + 1j * x - 1) / (r + 1j * x + 1)
        return g.real, g.imag

    @staticmethod
    def _merge(curves):
        xs, ys = [], []
        for x, y in curves:
            xs += [x, [np.nan]]; ys += [y, [np.nan]]
        return np.concatenate(xs), np.concatenate(ys)

    def _add_curves(self, curves, color, width, z):
        x, y = self._merge(curves)
        item = pg.PlotCurveItem(x=x, y=y, pen=pg.mkPen(color, width=width), connect="finite")
        item.setZValue(z); self.addItem(item)

    def _label(self, text, x, y, color, anchor):
        t = pg.TextItem(text, color=color, anchor=anchor)
        f = QtGui.QFont(); f.setPointSizeF(7.5); t.setFont(f); t.setPos(x, y); t.setZValue(5); self.addItem(t)

    def _draw_grid(self):
        t = np.linspace(0, 2 * np.pi, 500)
        self._add_curves([(np.cos(t), np.sin(t))], "#d1dde7", 1.5, 3)               # |Γ| = 1
        self._add_curves([([-1, 1], [0, 0]), ([0, 0], [-1, 1])], "#3f5667", 0.8, 1)    # axes
        self._add_curves([self.r_circle(r) for r in self.MINOR_R] +
                         [self.x_arc(s * x) for x in self.MINOR_X for s in (-1, 1)], "#25384a", 0.8, 1)
        self._add_curves([self.r_circle(r) for r in self.MAJOR_R] +
                         [self.x_arc(s * x) for x in self.MAJOR_X for s in (-1, 1)], "#4f7088", 1.1, 2)
        for tier, col in ((self.MINOR_R, "#566f82"), (self.MAJOR_R, MUTED)):
            for r in tier:                                     # R labels on the real axis
                self._label(f"{r:g}", (r - 1) / (r + 1), -0.015, col, (0.5, 0))
        for tier, col in ((self.MINOR_X, "#566f82"), (self.MAJOR_X, MUTED)):
            for x in tier:                                     # X labels just outside the unit circle
                for s in (-1, 1):
                    g = complex((x * x - 1) / (1 + x * x), 2 * x / (1 + x * x)) if s > 0 else \
                        complex((x * x - 1) / (1 + x * x), -2 * x / (1 + x * x))
                    p = g * 1.075
                    self._label(("+j" if s > 0 else "−j") + f"{x:g}", p.real, p.imag, col, (0.5, 0.5))
        self._label("normalised to Z₀", 0, -1.17, "#566f82", (0.5, 0.5))

    # -- dynamic -------------------------------------------------------------
    def _mouse_moved(self, pos):
        if self.sceneBoundingRect().contains(pos):
            p = self.getPlotItem().vb.mapSceneToView(pos)
            self.cursor_v.setPos(p.x()); self.cursor_h.setPos(p.y())
            if p.x() ** 2 + p.y() ** 2 <= 1.0:
                self.cursor_gamma.emit(p.x(), p.y())

    def set_trace(self, gamma, calibrated=True):
        self.trace.setData(gamma.real, gamma.imag, skipFiniteCheck=True)
        self.trace.setPen(pg.mkPen(ORANGE if calibrated else WARN, width=2.2))

    def set_marker(self, g):
        self.point.setData([g.real], [g.imag])

    def clear_trace(self):
        self.trace.setData([], []); self.point.setData([], [])


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("VECTOR LAB | Software-Defined VNA")
        self.resize(1500, 980); self.setMinimumSize(1180, 800)
        self.rx = RxPipe(); self.engine = MeasurementEngine()
        self.source = None; self.mode = SIM; self.profile = DUT_PROFILES[0]
        self.auto_queue = []; self.last_reading = None; self._ui_ready = False
        self._stat_t = time.monotonic(); self._stat_samples = 0; self._stat_frames = 0
        self._stat_text = ""; self._cal_summary = ""
        self._build_ui(); self._ui_ready = True
        self.timer = QtCore.QTimer(self); self.timer.setInterval(RENDER_INTERVAL_MS)
        self.timer.timeout.connect(self.tick); self.timer.start()
        self._set_mode(SIM)

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        rootw = QtWidgets.QWidget(); self.setCentralWidget(rootw)
        root = QtWidgets.QVBoxLayout(rootw); root.setContentsMargins(15, 11, 15, 10); root.setSpacing(9)
        header = QtWidgets.QHBoxLayout(); left = QtWidgets.QVBoxLayout()
        title = QtWidgets.QLabel("VECTOR LAB"); title.setObjectName("mainTitle")
        sub = QtWidgets.QLabel("SOFTWARE-DEFINED VECTOR NETWORK ANALYZER  /  EMT TRANSMISSION-LINE TESTING"); sub.setObjectName("subtitle")
        left.addWidget(title); left.addWidget(sub); header.addLayout(left); header.addStretch()
        self.stats = QtWidgets.QLabel(""); self.stats.setObjectName("footerText"); header.addWidget(self.stats)
        self.status = QtWidgets.QLabel("IDEAL SIMULATION"); self.status.setObjectName("statusBadge"); header.addWidget(self.status)
        root.addLayout(header)

        controls = QtWidgets.QHBoxLayout(); controls.setSpacing(7)
        controls.addWidget(QtWidgets.QLabel("SOURCE"))
        self.mode_combo = QtWidgets.QComboBox(); self.mode_combo.addItems([SIM, SER])
        self.mode_combo.currentTextChanged.connect(self._set_mode); controls.addWidget(self.mode_combo)
        controls.addWidget(QtWidgets.QLabel("DUT"))
        self.profile_combo = QtWidgets.QComboBox(); self.profile_combo.addItems(DUT_PROFILES)
        self.profile_combo.currentTextChanged.connect(self.change_profile); controls.addWidget(self.profile_combo, 2)
        controls.addWidget(QtWidgets.QLabel("COM"))
        self.port_combo = QtWidgets.QComboBox(); self.port_combo.setMinimumWidth(85); controls.addWidget(self.port_combo)
        self.baud_combo = QtWidgets.QComboBox(); self.baud_combo.addItems(["115200", "57600", "38400", "9600"]); controls.addWidget(self.baud_combo)
        self.refresh_btn = QtWidgets.QPushButton("Refresh"); self.refresh_btn.clicked.connect(self.refresh_ports); controls.addWidget(self.refresh_btn)
        self.connect_btn = QtWidgets.QPushButton("Connect"); self.connect_btn.clicked.connect(self.toggle_connection); controls.addWidget(self.connect_btn)
        root.addLayout(controls); self.refresh_ports()

        sweep = QtWidgets.QHBoxLayout(); sweep.setSpacing(8); sweep.addWidget(QtWidgets.QLabel("SWEEP (SIM CONTROLS; LIVE RANGE FROM ARDUINO)"))
        self.start_spin = self._freq_spin(25); self.stop_spin = self._freq_spin(35)
        sweep.addWidget(QtWidgets.QLabel("Start")); sweep.addWidget(self.start_spin)
        sweep.addWidget(QtWidgets.QLabel("Stop")); sweep.addWidget(self.stop_spin)
        self.step_spin = self._spin(10, 2000, 500, " kHz", 0, 50); sweep.addWidget(QtWidgets.QLabel("Step")); sweep.addWidget(self.step_spin)
        self.rate_spin = self._spin(5, 5000, 120, " pts/s", 0, 20)
        self.rate_spin.valueChanged.connect(lambda v: self.source and self.mode == SIM and self.source.set_rate(v))
        sweep.addWidget(QtWidgets.QLabel("Rate")); sweep.addWidget(self.rate_spin)
        self.z0_spin = self._spin(1, 1000, 50, " Ω", 1, 5); sweep.addWidget(QtWidgets.QLabel("Z₀")); sweep.addWidget(self.z0_spin)
        self.run_btn = QtWidgets.QPushButton("Pause sweep"); self.run_btn.clicked.connect(self.toggle_sweep); sweep.addWidget(self.run_btn)
        self.restart_btn = QtWidgets.QPushButton("Restart"); self.restart_btn.clicked.connect(self.restart_sweep); sweep.addWidget(self.restart_btn)
        sweep.addStretch(); root.addLayout(sweep)

        sin = QtWidgets.QHBoxLayout(); sin.setSpacing(8); sin.addWidget(QtWidgets.QLabel("SERIAL / ADC INPUT"))
        self.cw_spin = self._spin(1, 1000, 30, " MHz", 3, .25)
        self.vref_spin = self._spin(1, 5.5, 5.0, " V", 3, .05)
        self.bias_spin = self._spin(0, 5.5, 2.5, " V", 3, .05)
        self.scale_spin = self._spin(.01, 5.5, 2.5, " V", 3, .05)
        for lab, w in (("CW fallback", self.cw_spin), ("ADC Vref", self.vref_spin), ("I/Q bias", self.bias_spin), ("I/Q scale", self.scale_spin)):
            sin.addWidget(QtWidgets.QLabel(lab)); sin.addWidget(w); w.valueChanged.connect(self._serial_input_changed)
        sin.addStretch(); root.addLayout(sin)

        metrics = QtWidgets.QHBoxLayout(); metrics.setSpacing(8)
        self.card_mag = MetricCard("|Γ|", "0.0000", "Reflection magnitude")
        self.card_rl = MetricCard("Return loss", "∞ dB", "−20 log₁₀ |Γ|")
        self.card_vswr = MetricCard("VSWR", "1.000", "Standing-wave ratio")
        self.card_phase = MetricCard("Phase", "0.0°", "Reflection phase")
        self.card_z = MetricCard("Input impedance", "50 +0j Ω", "At selected Z₀")
        self.card_freq = MetricCard("Frequency", "30.000 MHz", "Current point")
        for c in (self.card_mag, self.card_rl, self.card_vswr, self.card_phase, self.card_z, self.card_freq): metrics.addWidget(c, 1)
        root.addLayout(metrics)

        split = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        lp = QtWidgets.QWidget(); ll = QtWidgets.QVBoxLayout(lp); ll.setContentsMargins(0, 0, 0, 0)
        ll.addWidget(self.section("SMITH CHART  ·  COMPLEX REFLECTION COEFFICIENT"))
        self.smith = SmithChart(); self.smith.cursor_gamma.connect(self._smith_cursor); ll.addWidget(self.smith, 1)
        rp = QtWidgets.QWidget(); rr = QtWidgets.QVBoxLayout(rp); rr.setContentsMargins(0, 0, 0, 0); rr.setSpacing(7)
        rr.addWidget(self.section("FREQUENCY SWEEP  ·  REFLECTION MAGNITUDE |Γ| VS FREQUENCY"))
        self.response = pg.PlotWidget(); self.response.setLabel("bottom", "Frequency", "MHz"); self.response.setLabel("left", "Reflection magnitude", "|Γ|")
        self.response.showGrid(x=True, y=True, alpha=.22); self.response.setYRange(0, 1.05, padding=0)
        self.response.getPlotItem().setMenuEnabled(False); self.response.getPlotItem().setDownsampling(auto=True, mode="peak")
        self.mag_curve = self.response.plot([], [], pen=pg.mkPen(ACCENT, width=2.2), connect="finite")
        self.sweep_marker = pg.ScatterPlotItem(size=8, brush=pg.mkBrush(ORANGE), pen=pg.mkPen("#fff0dc", width=1))
        self.response.addItem(self.sweep_marker)
        self.response_cursor_v, self.response_cursor_h = self._cursor_pair(self.response)
        self.response.scene().sigMouseMoved.connect(self._response_mouse_moved); rr.addWidget(self.response, 1)
        rr.addWidget(self.section("I/Q DETECTOR PLANE  ·  REPORTED VALUES"))
        self.iq = pg.PlotWidget(); self.iq.setLabel("bottom", "I"); self.iq.setLabel("left", "Q"); self.iq.showGrid(x=True, y=True, alpha=.25); self.iq.setMaximumHeight(180)
        self.iq.addItem(pg.InfiniteLine(pos=0, angle=0, pen=pg.mkPen("#405464"))); self.iq.addItem(pg.InfiniteLine(pos=0, angle=90, pen=pg.mkPen("#405464")))
        self.iq_vec = self.iq.plot([], [], pen=pg.mkPen(ORANGE, width=2)); self.iq_pt = pg.ScatterPlotItem(size=9, brush=pg.mkBrush(ORANGE)); self.iq.addItem(self.iq_pt)
        self.iq_cursor_v, self.iq_cursor_h = self._cursor_pair(self.iq)
        self.iq.scene().sigMouseMoved.connect(self._iq_mouse_moved); rr.addWidget(self.iq, 0)
        split.addWidget(lp); split.addWidget(rp); split.setSizes([650, 800]); root.addWidget(split, 1)

        bottom = QtWidgets.QHBoxLayout(); bottom.setSpacing(8)
        calbox = QtWidgets.QGroupBox("ONE-PORT SOL CALIBRATION  ·  SWEPT, PARASITIC-AWARE"); cg = QtWidgets.QGridLayout(calbox); cg.setContentsMargins(8, 7, 8, 7)
        self.avg_spin = self._spin(1, 50, 4, " sweeps", 0, 1); cg.addWidget(QtWidgets.QLabel("Average"), 0, 0); cg.addWidget(self.avg_spin, 0, 1)
        self.cap_btns = {}
        for k, (name, text) in enumerate((("open", "Capture OPEN"), ("short", "Capture SHORT"), ("load", "Capture LOAD"), ("thru", "Capture THRU"))):
            b = QtWidgets.QPushButton(text); b.clicked.connect(lambda _=False, n=name: self.begin_capture(n)); self.cap_btns[name] = b; cg.addWidget(b, 0, 2 + k)
        self.auto_btn = QtWidgets.QPushButton("Auto-cal (sim)"); self.auto_btn.clicked.connect(self.auto_calibrate); cg.addWidget(self.auto_btn, 0, 6)
        self.cancel_btn = QtWidgets.QPushButton("Cancel / Clear cal"); self.cancel_btn.clicked.connect(self.cancel_or_clear); cg.addWidget(self.cancel_btn, 0, 7)
        self.open_c_spin = self._spin(0, 2000, 60, " fF", 1, 5); self.short_l_spin = self._spin(0, 20, 0, " nH", 2, .1); self.load_spin = self._spin(1, 1000, 50, " Ω", 2, .1)
        cg.addWidget(QtWidgets.QLabel("Kit: OPEN C₀"), 1, 0); cg.addWidget(self.open_c_spin, 1, 1)
        cg.addWidget(QtWidgets.QLabel("SHORT L₀"), 1, 2); cg.addWidget(self.short_l_spin, 1, 3)
        cg.addWidget(QtWidgets.QLabel("LOAD R"), 1, 4); cg.addWidget(self.load_spin, 1, 5)
        for w in (self.open_c_spin, self.short_l_spin, self.load_spin): w.valueChanged.connect(self._kit_changed)
        self.cal_status = QtWidgets.QLabel("not calibrated"); cg.addWidget(self.cal_status, 2, 0, 1, 8)
        bottom.addWidget(calbox, 3)
        self.export_btn = QtWidgets.QPushButton("Export CSV"); self.export_btn.clicked.connect(self.export_csv); bottom.addWidget(self.export_btn)
        root.addLayout(bottom)
        self.message = QtWidgets.QLabel(""); self.message.setObjectName("footerText"); root.addWidget(self.message)
        self.setStyleSheet("""
        QMainWindow,QWidget {background:#0b121a;color:#e6edf5;font-family:'Segoe UI';font-size:9.5pt}
        QLabel#mainTitle{font-size:22pt;font-weight:800;color:#f5f8fc}
        QLabel#subtitle{font-size:8.5pt;color:#8da3b5;letter-spacing:1px}
        QLabel#statusBadge{background:#234535;color:#a7f3c6;padding:8px 12px;border-radius:7px;font-weight:800}
        QLabel#sectionTitle{color:#8da3b5;font-weight:800;font-size:9pt;letter-spacing:1px;padding:2px}
        QLabel#metricLabel{color:#91a7b8;font-size:8pt;font-weight:800}
        QLabel#metricValue{color:#65e6da;font-size:17pt;font-weight:700}
        QLabel#metricHint{color:#71899b;font-size:8pt}
        QFrame#metricCard{background:#121f2b;border:1px solid #263c4b;border-radius:8px}
        QComboBox,QDoubleSpinBox{background:#121f2b;border:1px solid #304756;padding:5px;border-radius:4px;min-width:65px}
        QPushButton{background:#164e63;border:1px solid #26748a;border-radius:5px;padding:7px 10px;color:#f2fbff;font-weight:600}
        QPushButton:hover{background:#1e647a} QPushButton:disabled{background:#202d36;color:#607583;border-color:#263640}
        QGroupBox{border:1px solid #263c4b;border-radius:7px;margin-top:8px;padding-top:5px;color:#91a7b8;font-weight:700}
        QGroupBox::title{subcontrol-origin:margin;left:10px;padding:0 4px}
        QLabel#footerText{color:#8da3b5;padding:2px}
        QSplitter::handle{background:#203440}
        """)

    @staticmethod
    def _spin(lo, hi, val, suffix, decimals, step):
        s = QtWidgets.QDoubleSpinBox(); s.setRange(lo, hi); s.setDecimals(decimals); s.setValue(val); s.setSuffix(suffix); s.setSingleStep(step); return s
    def _freq_spin(self, mhz): return self._spin(1, 1000, mhz, " MHz", 3, .25)
    def section(self, text):
        x = QtWidgets.QLabel(text); x.setObjectName("sectionTitle"); return x
    @staticmethod
    def _cursor_pair(plot):
        dash = pg.mkPen("#6d8797", style=QtCore.Qt.PenStyle.DashLine)
        v = pg.InfiniteLine(angle=90, movable=False, pen=dash); h = pg.InfiniteLine(angle=0, movable=False, pen=dash)
        plot.addItem(v, ignoreBounds=True); plot.addItem(h, ignoreBounds=True); return v, h

    def _smith_cursor(self, x, y):
        g = complex(x, y); den = 1 - g
        if abs(den) > 1e-9:
            z = (1 + g) / den
            self.message.setText(f"Smith cursor  |  Γ = {x:+.3f} {y:+.3f}j  |  z = {z.real:.3f} {z.imag:+.3f}j (normalised)  |  |Γ| = {abs(g):.3f}")
    def _response_mouse_moved(self, pos):
        if self.response.sceneBoundingRect().contains(pos):
            p = self.response.getPlotItem().vb.mapSceneToView(pos); self.response_cursor_v.setPos(p.x()); self.response_cursor_h.setPos(p.y())
            self.message.setText(f"Sweep cursor  |  {p.x():.4f} MHz  |  |Γ| = {p.y():.4f}")
    def _iq_mouse_moved(self, pos):
        if self.iq.sceneBoundingRect().contains(pos):
            p = self.iq.getPlotItem().vb.mapSceneToView(pos); self.iq_cursor_v.setPos(p.x()); self.iq_cursor_h.setPos(p.y())
            self.message.setText(f"I/Q cursor  |  I={p.x():.4f}  Q={p.y():.4f}  magnitude={math.hypot(p.x(), p.y()):.4f}")

    # ------------------------------------------------------------ sources
    def _serial_input_changed(self, _=None):
        self.engine.frontend.vref = self.vref_spin.value()
        self.engine.frontend.bias_v = self.bias_spin.value()
        self.engine.frontend.scale_v = self.scale_spin.value()
        if isinstance(self.source, SerialWorker): self.source.cw_freq_hz = self.cw_spin.value() * 1e6

    def refresh_ports(self):
        old = self.port_combo.currentText(); self.port_combo.clear()
        ports = list_serial_ports()
        self.port_combo.addItems(ports or ["No ports found"])
        if not self._ui_ready:
            return                      # called during UI construction; hint is shown on switching to serial
        if not serial_available():
            self.message.setText(serial_problem())
        elif not ports:
            self.message.setText("No serial ports. Check the USB cable (needs data lines), close the Arduino Serial Monitor, and on Mac check `ls /dev/cu.*`.")
        i = self.port_combo.findText(old)
        if i >= 0: self.port_combo.setCurrentIndex(i)

    def _stop_source(self):
        if self.source: self.source.stop(); self.source = None
        self.rx.clear(); self.auto_queue = []

    def _set_mode(self, mode):
        self._stop_source(); self.mode = mode; sim = mode == SIM
        self.engine.reset(); self.smith.clear_trace(); self.mag_curve.setData([], []); self.sweep_marker.setData([], []); self.last_reading = None
        self.connect_btn.setText("Connect")
        if sim:
            self.source = SimulatedWorker(self.rx, self.profile, self.start_spin.value() * 1e6, self.stop_spin.value() * 1e6,
                                          self.step_spin.value() * 1e3, self.rate_spin.value(), self._current_kit())
            self.source.start(); self.run_btn.setText("Pause sweep")
            self.status.setText("IDEAL SIMULATION"); self.status.setStyleSheet(BADGE_OK)
            self.message.setText("SIMULATION ONLY · raw imperfect detector data is calibrated with the same SOLT path as hardware. Press Auto-cal (sim).")
        else:
            self.status.setText("SERIAL DISCONNECTED"); self.status.setStyleSheet(BADGE_WARN)
            self.refresh_ports()
            if serial_available() and self.port_combo.currentText() != "No ports found":
                self.message.setText("Connect the Arduino at 115200 baud. Expected sweep records: RAW1,frequency_hz,I_adc,Q_adc,sample_id (25–35 MHz, 500 kHz steps). ADC reference/bias/scale are configurable below.")
        self._update_enabled(); self._refresh_cal_label()

    def _update_enabled(self):
        sim = self.mode == SIM; live = sim or self.source is not None; cap = self.engine.capturing
        for w in (self.profile_combo, self.start_spin, self.stop_spin, self.step_spin, self.rate_spin, self.run_btn, self.restart_btn): w.setEnabled(sim)
        for w in (self.port_combo, self.baud_combo, self.refresh_btn, self.connect_btn, self.cw_spin, self.vref_spin, self.bias_spin, self.scale_spin): w.setEnabled(not sim)
        for name, b in self.cap_btns.items():
            # The supplied Arduino firmware sends reflection RAW1 only; THRU requires TR1.
            b.setEnabled(live and not cap and (name != "thru" or sim))
        self.auto_btn.setEnabled(sim and not cap); self.cancel_btn.setEnabled(True)

    def change_profile(self, profile):
        self.profile = profile
        if self.mode == SIM and self.source and not self.engine.capturing:
            self.source.set_connected(profile); self.rx.clear(); self.engine.clear_traces(); self.smith.clear_trace()

    def toggle_sweep(self):
        paused = self.run_btn.text() == "Pause sweep"
        if self.source: self.source.set_paused(paused)
        self.run_btn.setText("Resume sweep" if paused else "Pause sweep")

    def restart_sweep(self):
        a, b, st = self.start_spin.value() * 1e6, self.stop_spin.value() * 1e6, self.step_spin.value() * 1e3
        if b <= a: self.message.setText("Sweep stop frequency must be greater than start frequency."); return
        self.source.set_sweep(a, b, st); self.rx.clear(); self.engine.clear_traces(); self.smith.clear_trace(); self.mag_curve.setData([], []); self.sweep_marker.setData([], [])
        self.engine.cancel_capture(); self.auto_queue = []; self.source.set_connected(self.profile)
        self.message.setText(f"Sweep reset: {a/1e6:.3f}–{b/1e6:.3f} MHz, {st/1e3:.0f} kHz steps. Calibration must be repeated if the grid changed.")
        self._update_enabled()

    def toggle_connection(self):
        if self.source:
            self._stop_source(); self.connect_btn.setText("Connect"); self.status.setText("SERIAL DISCONNECTED"); self.status.setStyleSheet(BADGE_WARN)
            self.message.setText("Serial connection closed."); self._update_enabled(); return
        if not serial_available():
            self.message.setText(serial_problem()); self._show_error(serial_problem()); return
        port = self.port_combo.currentText()
        if not port or port == "No ports found": self.message.setText("No COM port found. Connect the board and press Refresh."); return
        self.source = SerialWorker(port, int(self.baud_combo.currentText()), self.rx); self._serial_input_changed(); self.source.start()
        self.connect_btn.setText("Disconnect"); self.status.setText("CONNECTING…"); self._update_enabled()

    def _show_error(self, text):
        """Modal-style dialog so the exact error cannot be missed or overwritten by cursor read-outs."""
        print(text, file=sys.stderr)
        box = QtWidgets.QMessageBox(self); box.setIcon(QtWidgets.QMessageBox.Icon.Critical)
        box.setWindowTitle("Serial error"); box.setText(text)
        box.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        self._err_box = box; box.open()

    def _on_status(self, ev):
        self.message.setText(ev.message)
        if ev.level == "error": self._show_error(ev.message)
        if ev.level == "ok": self.status.setText("LIVE SERIAL"); self.status.setStyleSheet(BADGE_OK)
        elif ev.level == "error":
            self.status.setText("SERIAL ERROR"); self.status.setStyleSheet(BADGE_ERR)
            if self.source:
                self.source.join(0.3)
            if self.source and not self.source.is_alive():
                self.source = None; self.connect_btn.setText("Connect"); self._update_enabled()

    # -------------------------------------------------------- calibration
    def _current_kit(self):
        return CalKit(open_c=(self.open_c_spin.value() * 1e-15, 0, 0, 0), short_l=(self.short_l_spin.value() * 1e-9, 0, 0, 0),
                      load_ohm=complex(self.load_spin.value(), 0))

    def _kit_changed(self, _=None):
        self.engine.set_kit(self._current_kit()); self.smith.clear_trace(); self._refresh_cal_label()
        if self.engine.is_calibrated: self.message.setText("Cal-kit definition changed: error terms re-solved from the stored standard measurements.")

    def _refresh_cal_label(self):
        self.cal_status.setText(self.engine.cal.summary())

    def begin_capture(self, name):
        if self.engine.capturing: return
        if self.mode == SIM: self.source.set_connected(name)
        self.rx.clear(); self.engine.start_capture(name, int(self.avg_spin.value()))
        self.message.setText(f"Capturing {name.upper()} - keep it connected… ({self.engine.capture_status})")
        self._update_enabled()

    def auto_calibrate(self):
        if self.mode != SIM or self.engine.capturing: return
        self.auto_queue = ["open", "short", "load", "thru"]; self._next_auto()

    def _next_auto(self):
        self.begin_capture(self.auto_queue.pop(0))

    def cancel_or_clear(self):
        if self.engine.capturing:
            self.engine.cancel_capture(); self.auto_queue = []; self.message.setText("Capture cancelled.")
        else:
            self.engine.cal.clear(); self.engine.clear_traces(); self.smith.clear_trace(); self.message.setText("Calibration cleared.")
        if self.mode == SIM and self.source: self.source.set_connected(self.profile)
        self.rx.clear(); self._update_enabled(); self._refresh_cal_label()

    def _on_capture_finished(self):
        self._refresh_cal_label()
        if self.auto_queue: self._next_auto(); return
        if self.mode == SIM and self.source: self.source.set_connected(self.profile)    # "reconnect the DUT"
        self.rx.clear(); self.smith.clear_trace(); self.mag_curve.setData([], []); self.sweep_marker.setData([], []); self._update_enabled()

    # ---------------------------------------------------------- real-time
    def tick(self):
        """One GUI frame: drain the queue, process everything, redraw once."""
        items = self.rx.drain(MAX_DRAIN_PER_FRAME); samples = []
        for it in items:
            if isinstance(it, StatusEvent): self._on_status(it)
            else: samples.append(it)
        if samples:
            res = self.engine.process(samples); self._stat_samples += res.processed
            for m in res.messages: self.message.setText(m)
            if res.reading is not None: self.last_reading = res.reading
            if res.finished: self._on_capture_finished()
            elif self.engine.capturing:
                self.message.setText(f"Capturing {self.engine.capture_name.upper()}: {self.engine.capture_status}")
        if self.engine.dirty and self.last_reading is not None and not self.engine.capturing:
            self._redraw()
        self._update_stats()

    def _redraw(self):
        r = self.last_reading; f, g = self.engine.trace_arrays(); s = r.sample
        m = metrics_from_gamma(r.gamma, self.z0_spin.value())
        self.card_mag.set_value(f"{m['magnitude']:.4f}")
        self.card_rl.set_value("∞ dB" if m["return_loss_db"] is None else f"{m['return_loss_db']:.2f} dB")
        self.card_vswr.set_value("∞" if m["vswr"] is None else f"{m['vswr']:.3f}")
        self.card_phase.set_value(f"{m['phase_deg']:.1f}°")
        z = m["z_ohm"]; self.card_z.set_value("∞" if z is None else f"{z.real:.1f} {z.imag:+.1f}j Ω")
        self.card_freq.set_value(f"{s.freq_hz/1e6:.3f} MHz")
        # pyqtgraph's setData only schedules a repaint; Qt coalesces repaints, so
        # one setData per curve per frame is the equivalent of matplotlib's draw_idle().
        self.smith.set_trace(g, r.calibrated); self.smith.set_marker(r.gamma)
        mag = np.abs(g)
        self.mag_curve.setData(f / 1e6, mag, skipFiniteCheck=True)
        self.sweep_marker.setData([s.freq_hz / 1e6], [m["magnitude"]])
        self.iq_vec.setData([0, s.i], [0, s.q]); self.iq_pt.setData([s.i], [s.q])
        if not r.calibrated:
            self.message.setText("UNCALIBRATED: values are raw detector output, not Γ. Capture OPEN/SHORT/LOAD (or Auto-cal in simulation).")

    def _serial_watchdog(self):
        w = self.source
        if isinstance(w, SerialWorker) and w.is_alive() and w.connected_at is not None:
            if time.monotonic() - w.connected_at > 3 and w.good_lines == 0:
                if w.bad_lines:
                    self.message.setText(f"Receiving data but cannot parse it (e.g. “{w.last_bad}”). Check baud rate matches Serial.begin() "
                                         f"and that each line matches RAW1,frequency_hz,I_adc,Q_adc,sample_id (or IQ1,freq_hz,I,Q).")
                else:
                    self.message.setText("Connected but no data received. Check baud rate, that the sketch is running and printing, and the Serial Monitor is closed.")

    def _update_stats(self):
        self._stat_frames += 1; now = time.monotonic(); dt = now - self._stat_t
        if dt >= 1.0:
            err = self.engine.max_truth_error()
            self._stat_text = (f"{self._stat_samples/dt:.0f} pts/s · {self._stat_frames/dt:.0f} fps · queue {self.rx.qsize()} · dropped {self.rx.dropped}"
                               + (f" · sim cal error {err:.1e}" if err is not None else ""))
            self._serial_watchdog(); self.stats.setText(self._stat_text); self._stat_t = now; self._stat_samples = 0; self._stat_frames = 0
            if self.engine.is_calibrated and self.mode == SIM and not self.engine.capturing and err is not None:
                self.message.setText(f"CALIBRATED · max |Γ_cal − Γ_true| over current sweep = {err:.2e} (simulation ground truth)")

    # ------------------------------------------------------------- export
    def export_csv(self):
        if not self.engine.history: QtWidgets.QMessageBox.information(self, "No data", "No samples available yet."); return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export VNA data", "vna_sweep.csv", "CSV files (*.csv)")
        if not path: return
        z0 = self.z0_spin.value()
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["sample_id", "frequency_hz", "I_reported", "Q_reported", "gamma_real", "gamma_imag", "gamma_magnitude", "phase_deg", "vswr", "tag", "calibration_status"])
            for s, g, cal in list(self.engine.history):
                mm = metrics_from_gamma(g, z0)
                w.writerow([s.sample_id, s.freq_hz, s.i, s.q, g.real, g.imag, mm["magnitude"], mm["phase_deg"], mm["vswr"], s.tag,
                            "SOL_calibrated" if cal else "uncalibrated_raw"])
        self.message.setText(f"Exported {len(self.engine.history)} samples to {path}")

    def closeEvent(self, event):
        self.timer.stop(); self._stop_source(); event.accept()


def main():
    app = QtWidgets.QApplication(sys.argv); app.setStyle("Fusion")
    win = MainWindow(); win.show(); sys.exit(app.exec())


if __name__ == "__main__":
    main()
