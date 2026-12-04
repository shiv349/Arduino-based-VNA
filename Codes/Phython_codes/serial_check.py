"""Standalone Arduino link test (no GUI).  Usage:  python3 serial_check.py [port] [baud]
Prints ports found, opens one, and shows the first raw lines + whether the app can parse them."""
import sys, time
try:
    import serial
    from serial.tools import list_ports
except ImportError:
    sys.exit("pyserial missing in THIS python:  python3 -m pip install pyserial")
print("Python:", sys.executable)
print("serial module:", getattr(serial, "__file__", "?"), "| version:", getattr(serial, "VERSION", "?"),
      "| has Serial:", hasattr(serial, "Serial"))
from vna_math import parse_line, parse_volt_line

ports = [p.device for p in list_ports.comports()]
print("Ports:", ports or "none")
port = sys.argv[1] if len(sys.argv) > 1 else next((p for p in ports if "usb" in p.lower() or "ACM" in p), None)
baud = int(sys.argv[2]) if len(sys.argv) > 2 else 115200
if not port: sys.exit("No USB serial port found. Check cable / `ls /dev/cu.*`")
print(f"Opening {port} @ {baud} ...")
try:
    ser = serial.Serial(port, baud, timeout=1)
except Exception as e:
    sys.exit(f"OPEN FAILED: {type(e).__name__}: {e}\n-> if 'busy'/'multiple access': close Arduino Serial Monitor/Plotter; `lsof {port}` shows the holder")
time.sleep(2.0); ser.reset_input_buffer(); ok = bad = 0
try:
    for _ in range(15):
        raw = ser.readline()
        text = raw.decode("utf-8", "replace").strip()
        if not text: print("(timeout, no data)"); continue
        try: parse_line(text); kind = "IQ1/RAW1/TR1 ok"; ok += 1
        except ValueError:
            try: parse_volt_line(text, 30e6); kind = "I_Volt/Q_Volt ok"; ok += 1
            except ValueError: kind = "NOT PARSEABLE"; bad += 1
        print(f"{text!r:50} -> {kind}")
except Exception as e:
    sys.exit(f"READ FAILED: {type(e).__name__}: {e}")
print(f"\n{ok} parseable, {bad} not. If garbage/unparseable: wrong baud (try 9600 or 115200).")
