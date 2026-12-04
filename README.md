# DIY 30–35 MHz Vector Network Analyzer (VNA)

A low-cost(<10$), single-port **Homodyne Vector Reflectometer (Vector Network Analyzer)** built from scratch using off-the-shelf components, an Arduino UNO, and a Python desktop GUI. This system measures complex reflection coefficients (Γ), Voltage Standing Wave Ratio (VSWR), Return Loss (dB), and complex load impedance (\(Z_L = R + jX\)) across **30–35 MHz**, plotting results in real time on a **Smith Chart**.

---

## Key Features

* **Quadrature RF Generation (30–35 MHz):** Uses an **Si5351A** clock generator with dynamic PLL synthesis (`PLLA` at 720–840 MHz, constant even Multisynth divider = `24`) to generate two phase-locked square waves (`CLK0` at 0° and `CLK1` at 90°).
* **50 Ω Return-Loss Resistive Bridge:** Separates incident and reflected RF waves along a **10-meter RG174 coaxial transmission line** (Z₀ = 50 Ω).
* **Synchronous Tayloe Sampling Detector:** Uses a **74HC4051** high-speed analog multiplexer switched directly by `CLK0` and `CLK1` to down-convert the 30–35 MHz reflected RF signal into baseband **In-Phase (I)** and **Quadrature (Q)** DC voltages.
* **Analog Signal Conditioning:** AC-couples the RF bridge into a DC-biased detector stage followed by a passive RC low-pass filter (100 kΩ + 10 nF, \(f_c \approx 159\ \text{Hz}\)) and an **LM358** op-amp buffer/amplifier for clean 10-bit Arduino ADC acquisition.
* **Swept 3-Term OSL Calibration:** Implements per-frequency **Open, Short, and Load (50 Ω)** calibration in Python using a Möbius transformation to eliminate cable attenuation, transmission-line phase rotation, and op-amp DC offsets.
* **Real-Time Python GUI:** Interactive desktop interface (`app.py`) featuring a live **Smith Chart**, \(\vert{}\Gamma\vert{}\) vs. Frequency sweep plot, I/Q detector plane, and calculated RF metrics.

---

## Hardware Architecture

### Bill of Materials (BOM)
* **Microcontroller:** Arduino UNO (ATmega328P, 10-bit ADC at 115200 baud)
* **RF Synthesizer:** Si5351A I2C Clock Generator Breakout
* **Sampling Mixer:** 74HC4051 8-Channel High-Speed CMOS Analog Multiplexer
* **Baseband Op-Amp:** LM358 Dual Operational Amplifier
* **Transmission Line:** 10 m RG174 50 Ω Coaxial Cable
* **Passives:**
  * 6 × 100 Ω metal-film resistors (wired in parallel pairs to form 3 × 50 Ω bridge arms)
  * 100 nF ceramic DC-blocking and bypass capacitors
  * 2 × 10 kΩ resistors (DC bias voltage divider)
  * 2 × 100 kΩ resistors & 2 × 10 nF capacitors (baseband low-pass filters)
  * 1 kΩ – 10 kΩ resistors (LM358 gain/buffer network)
* **Calibration & Test Standards:** Open circuit, Short circuit, 51 Ω matched load, 220 Ω mismatched load, and RF capacitors (47 pF – 100 pF)

### Signal Chain Overview

```text
                       [ 50 Ω Resistive Bridge ]
                        CLK0 (0°, 30–35 MHz)
                                 *
                                / \
                      R1 (50Ω) /   \ R2 (50Ω)
                              /     \
              (Ref Node)     *       *---> [ 100 nF Cap ] ---> [ 74HC4051 Pin Z ] (2.5V Biased)
                              \     /                              |       |
                      R3 (50Ω) \   / [ 10 m RG174 Coax ]          Y0      Y1
                                \ /           |                    |       |
                                 *      [ DUT Load ]          [ 100k + 10nF LPF ]
                                GND                                |       |
                                                                [ LM358 Op-Amp ]

                                                                   |       |
                                                              Arduino A0  Arduino A1
                                                                  (I)         (Q)
```

### Pin Connections

| From Component | Pin | To Component | Pin | Function |
| :--- | :--- | :--- | :--- | :--- |
| **Si5351A** | `CLK0` | Bridge Top & **74HC4051** | `S0` (Pin 11) | 0° RF excitation & I-channel LO |
| **Si5351A** | `CLK1` | **74HC4051** | `S1` (Pin 10) | 90° Q-channel LO |
| **Si5351A** | `SDA` / `SCL` | **Arduino UNO** | `A4` / `A5` | I2C frequency & phase control |
| **Bridge Sense** | Right Node | **74HC4051** | `Z` (Pin 3) | AC-coupled via `100 nF` cap + `2.5 V` bias |
| **74HC4051** | `S2` (Pin 9), `E` (Pin 6) | **GND** | `GND` | Selects 4-channel mode & enables MUX |
| **74HC4051** | `Y0` (Pin 13) | **LM358** | `IN1+` (Pin 3) | Through `100 kΩ + 10 nF` LPF (I channel) |
| **74HC4051** | `Y1` (Pin 14) | **LM358** | `IN2+` (Pin 5) | Through `100 kΩ + 10 nF` LPF (Q channel) |
| **LM358** | `OUT1` / `OUT2` | **Arduino UNO** | `A0` / `A1` | Buffered baseband I & Q ADC inputs |

---

## Software Architecture

```text
├── arduino/
│   └── vna_sweep.ino        # Si5351A quadrature sweep (30–35 MHz) & 16x oversampled ADC readout
└── python/
    ├── app.py               # Main desktop GUI (PyQtGraph Smith Chart, sweep plot, calibration UI)
    ├── vna_math.py          # 3-term OSL error model, Γ-to-Z conversion, VSWR & Return Loss math
    └── serial_reader.py     # Threaded serial parser for RAW1 / IQ1 telemetry packets
```

### Serial Packet Format
The Arduino streams comma-separated frames at **115200 baud**:
```text
RAW1,<frequency_hz>,<I_adc>,<Q_adc>,<sample_id>
```
*Example:* `RAW1,30000000,518,492,0`

---

## Setup & Usage

### 1. Upload Arduino Firmware
1. Install the **Etherkit Si5351** library in the Arduino IDE.
2. Open `arduino/vna_sweep.ino`, select your board (**Arduino UNO**) and serial port, and upload.
3. Verify that `CLK0` and `CLK1` use a constant even Multisynth divider (`div = 24`) with `si5351.set_phase(SI5351_CLK1, 24)` and an `8 ms` settling delay per frequency step.

### 2. Install Python Dependencies
```bash
pip install numpy pyqtgraph pyserial PyQt5
```

### 3. Run the VNA Application
```bash
python python/app.py
```

### 4. Perform Swept OSL Calibration
1. Select **Arduino serial** mode and connect to your Arduino's COM/tty port.
2. Leave the far end of the 10 m coaxial cable **OPEN** and click **Capture OPEN**.
3. Short the center conductor to the outer shield (**SHORT**) and click **Capture SHORT**.
4. Connect a **$50\ \Omega$ (or $51\ \Omega$) termination** (**LOAD**) and click **Capture LOAD**.
5. Once **SOL solved** appears, connect any Device Under Test (DUT) to measure live impedance and VSWR across 30–35 MHz.

---

## Experimental Validation (30 MHz, $Z_0 = 50\ \Omega$)

| Termination Standard | Ideal $\|\Gamma\|$ | Measured $\|\Gamma\|$ | Ideal VSWR | Measured VSWR | Measured $Z_{\text{in}}$ ($\Omega$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Open Circuit** ($Z_L = \infty$) | `1.000` | `1.000` | $\infty$ | `1063.60` | $-3559.8 - j88263.6$ |
| **Short Circuit** ($Z_L = 0\ \Omega$) | `1.000` | `0.950` | $\infty$ | `39.18` | $1.3 + j1.7$ |
| **51 Ω Matched Load** | `0.010` | `0.032` | `1.020` | `1.066` | $51.8 - j2.7$ |
| **220 Ω Mismatched Load** | `0.630` | `0.567` | `4.400` | `3.622` | $178.6 - j6.8$ |

---

## Known Limitations & Design Trade-Offs
* **Frequency Ceiling (~35–50 MHz):** Limited by the propagation delay and internal switch capacitance of the `74HC4051` CMOS multiplexer.
* **Harmonic Content:** The `Si5351A` outputs square waves containing odd harmonics ($3f, 5f, \dots$), which can respond to frequency-selective loads differently than a pure sine-wave synthesizer.
* **Breadboard & Cable Losses:** Round-trip attenuation over the 10 m RG174 coax cable and stray breadboard capacitance introduce minor reactive offsets at 30+ MHz, mitigated by short RF node leads and per-frequency OSL calibration.
