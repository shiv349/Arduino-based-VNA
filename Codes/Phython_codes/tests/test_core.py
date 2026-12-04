"""Headless tests (no Qt, no serial hardware).  Run:  python -m unittest discover -s tests -v"""
import os, sys, time, unittest
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from vna_math import *
from serial_reader import RxPipe, SimulatedWorker, StatusEvent
from engine import MeasurementEngine


def forward(g, e00, e11, t):
    return e00 + t * g / (1 - e11 * g)


class TestMath(unittest.TestCase):
    def test_parse(self):
        s, tag = parse_line("IQ1,30000000,0.12,-0.03,42")
        self.assertEqual((s.freq_hz, s.i, s.q, s.sample_id, tag), (30000000, 0.12, -0.03, 42, "IQ1"))
        self.assertEqual(parse_line("TR1,1e7,1,2")[1], "TR1")
        for bad in ("IQ1,nan,1,2", "IQ1,3e7,inf,2", "IQ1,-5,1,2", "XX,1,2,3", "IQ1,1,2"):
            with self.assertRaises(ValueError): parse_line(bad)

    def test_volt_line(self):
        s, tag = parse_volt_line("I_Volt:3.245 , Q_Volt:0.665", 30e6)
        self.assertEqual((s.freq_hz, s.i, s.q, tag), (30000000, 3.245, 0.665, "VLT1"))
        self.assertEqual(parse_volt_line("I_Volt:3.245,Q_Volt:-0.1\r", 1e6)[0].q, -0.1)
        with self.assertRaises(ValueError): parse_volt_line("hello", 1e6)
        eng = MeasurementEngine(); r = eng.process([s]).reading
        self.assertAlmostEqual(r.gamma.real, (3.245 - 2.5) / 2.5); self.assertAlmostEqual(r.gamma.imag, (0.665 - 2.5) / 2.5)

    def test_adc(self):
        self.assertAlmostEqual(float(adc_to_volts(512)), 2.5)
        i, q = raw_to_iq(512, 1024 - 1, RawFrontEnd())
        self.assertAlmostEqual(i, 0.0); self.assertGreater(q, 0.99)

    def test_swept_sol_recovers_gamma_with_parasitic_kit(self):
        kit = CalKit(open_c=(0.09e-12, 0, 0, 0), short_l=(0.5e-9, 0, 0, 0),
                     open_delay_s=20e-12, short_delay_s=20e-12, load_ohm=50.3 + 0j)
        f = np.arange(25_000_000, 35_000_001, 250_000)
        rng = np.random.default_rng(1)
        e00 = 0.05 * (rng.normal(size=f.size) + 1j * rng.normal(size=f.size))
        e11 = 0.1 * np.exp(1j * rng.uniform(0, 6, f.size)); t = 0.9 * np.exp(1j * rng.uniform(0, 6, f.size))
        cal = SOLTCalibration(kit)
        cal.set_standard("open", f, forward(kit.gamma_open(f), e00, e11, t))
        cal.set_standard("short", f, forward(kit.gamma_short(f), e00, e11, t))
        cal.set_standard("load", f, forward(kit.gamma_load(f), e00, e11, t))
        self.assertEqual(cal.solve(), ["SOL"])
        dut = 0.4 * np.exp(1j * np.linspace(0, 9, f.size))
        m = forward(dut, e00, e11, t)
        err = max(abs(cal.correct_reflection(int(fi), mi) - d) for fi, mi, d in zip(f, m, dut))
        self.assertLess(err, 1e-9)
        # between grid points: interpolated, still valid; outside band: rejected
        cal.correct_reflection(30_100_000, 0.1)
        with self.assertRaises(CalibrationRangeError): cal.correct_reflection(40_000_000, 0.1)

    def test_wrong_kit_gives_error_right_kit_does_not(self):
        true_kit = CalKit(open_c=(0.5e-12, 0, 0, 0)); f = np.array([30_000_000])
        e = (0.03 + 0.01j, 0.08j, 0.85)
        cal = SOLTCalibration(CalKit(open_c=(0, 0, 0, 0)))
        for n, g in (("open", true_kit.gamma_open(f)), ("short", true_kit.gamma_short(f)), ("load", true_kit.gamma_load(f))):
            cal.set_standard(n, f, forward(g, *e))
        cal.solve(); dut = 0.3 + 0.2j
        bad = abs(cal.correct_reflection(30_000_000, forward(dut, *e)) - dut)
        cal.set_kit(true_kit)
        good = abs(cal.correct_reflection(30_000_000, forward(dut, *e)) - dut)
        self.assertGreater(bad, 1e-3); self.assertLess(good, 1e-12)

    def test_indistinguishable_standards_rejected(self):
        cal = SOLTCalibration(); f = [30_000_000]
        for n in ("open", "short", "load"): cal.set_standard(n, f, [0.5])
        with self.assertRaises(ValueError): cal.solve()

    def test_thru(self):
        kit = CalKit(thru_delay_s=1e-9); f = np.array([30_000_000]); et = 0.7 * np.exp(0.3j)
        cal = SOLTCalibration(kit); cal.set_standard("thru", f, et * kit.s21_thru(f)); cal.solve()
        self.assertLess(abs(cal.correct_transmission(30_000_000, et * 0.5) - 0.5), 1e-12)

    def test_shunt_c_short_is_finite(self):
        self.assertAlmostEqual(abs(apply_shunt_capacitance(-1, 30e6, 12e-12) + 1), 0, places=12)

    def test_capture_sync_and_average(self):
        cap = StandardCapture("open", 2); freqs = [10, 20, 30]; done = False
        for k, f in enumerate(freqs[1:] + freqs * 4):          # starts mid-sweep
            done = cap.add(f, 1.0)
            if done: break
        self.assertTrue(done)
        fr, v = cap.result()
        self.assertEqual(list(fr), freqs); np.testing.assert_allclose(v, 1.0)
        one = StandardCapture("load", 3)                         # single-frequency stream
        while not one.add(5, 2.0): pass
        self.assertEqual(one._cnt[5], 3)


class TestPipeline(unittest.TestCase):
    def _auto_cal(self, noise, n_avg=4):
        pipe = RxPipe(); eng = MeasurementEngine(); sim = SimulatedWorker(pipe, rate_pps=4000, noise=noise, seed=3)
        sim.start()
        try:
            for name in ("open", "short", "load", "thru"):
                sim.set_connected(name); pipe.clear(); eng.start_capture(name, n_avg)
                t0 = time.time()
                while eng.capturing and time.time() - t0 < 10:
                    eng.process(pipe.drain()); time.sleep(0.005)
                self.assertFalse(eng.capturing, f"capture {name} timed out")
            sim.set_connected("Transmission-line mismatch"); pipe.clear(); eng.clear_traces()
            t0 = time.time()
            while time.time() - t0 < 1.5:
                eng.process(pipe.drain()); time.sleep(0.005)
        finally:
            sim.stop()
        return eng

    def test_end_to_end_calibration_noise_free(self):
        eng = self._auto_cal(noise=0.0)
        self.assertTrue(eng.is_calibrated and eng.cal.has_thru)
        self.assertLess(eng.max_truth_error(), 1e-9)

    def test_end_to_end_calibration_with_noise(self):
        eng = self._auto_cal(noise=0.0015)
        self.assertLess(eng.max_truth_error(), 0.02)

    def test_uncalibrated_is_visibly_wrong(self):
        pipe = RxPipe(); eng = MeasurementEngine(); sim = SimulatedWorker(pipe, rate_pps=2000, noise=0, seed=1)
        sim.start(); time.sleep(0.5); sim.stop()
        res = eng.process(pipe.drain(10_000))
        self.assertFalse(res.reading.calibrated)
        worst = max(abs(g - smp.truth) for smp, g, _ in eng.history)
        self.assertGreater(worst, 0.05)          # raw detector output is far from the truth

    def test_high_rate_no_loss_with_33ms_ticks(self):
        pipe = RxPipe(); sim = SimulatedWorker(pipe, rate_pps=3000, noise=0)
        sim.start(); ids = []; t0 = time.time()
        while time.time() - t0 < 3.0:                       # emulate a 30 FPS render loop
            ids += [s.sample_id for s in pipe.drain(4000)]; time.sleep(0.033)
        sim.stop(); ids += [s.sample_id for s in pipe.drain(100_000)]
        self.assertEqual(pipe.dropped, 0)
        self.assertEqual(ids, list(range(1, len(ids) + 1)))   # contiguous: nothing lost or reordered
        self.assertGreater(len(ids), 6000)

    def test_pipe_overflow_is_counted_not_silent(self):
        p = RxPipe(maxsize=10)
        for k in range(15): p.put(k)
        self.assertEqual((p.received, p.dropped, len(p.drain())), (10, 5, 10))

    def test_raw1_goes_through_same_path(self):
        eng = MeasurementEngine(); s, _ = parse_line("RAW1,30000000,512,512,1")
        r = eng.process([s]).reading
        self.assertAlmostEqual(abs(r.gamma), 0.0, places=6)

    def test_arduino_25_to_35_mhz_500khz_sweep_trace(self):
        """The Arduino sketch's 21 RAW1 records must become a frequency trace, not time data."""
        eng = MeasurementEngine()
        freqs = list(range(25_000_000, 35_000_001, 500_000))
        self.assertEqual(len(freqs), 21)
        for sid, freq in enumerate(freqs):
            line = f"RAW1,{freq},{512 + sid},{512 - sid},{sid}"
            sample, tag = parse_line(line)
            self.assertEqual(tag, "RAW1")
            eng.process([sample])

        plotted_f, plotted_gamma = eng.trace_arrays()
        np.testing.assert_array_equal(plotted_f, np.asarray(freqs, dtype=np.int64))
        self.assertEqual(plotted_gamma.size, 21)

        # Arduino starts another loop at 25 MHz; the existing frequency point is
        # updated rather than being appended as a 22nd time-series sample.
        sample, _ = parse_line("RAW1,25000000,600,500,0")
        eng.process([sample])
        plotted_f2, plotted_gamma2 = eng.trace_arrays()
        self.assertEqual(plotted_f2.size, 21)
        self.assertAlmostEqual(plotted_gamma2[0].real, (600 * 5.0 / 1024.0 - 2.5) / 2.5)


if __name__ == "__main__":
    unittest.main()
