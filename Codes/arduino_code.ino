/*
 * VECTOR LAB - 1-port reflection measurement sweep
 * Hardware: Arduino UNO/Nano + Si5351A + external analogue I/Q detector
 *
 * Output protocol (one line per frequency):
 * RAW1,frequency_hz,adc0_average,adc1_average,sample_id
 *
 * This sketch only acquires the detector's low-frequency/baseband outputs on
 * A0 (I) and A1 (Q). The analogue detector must perform the RF mixing or
 * synchronous detection before the Arduino ADC. Do NOT connect 30-35 MHz RF
 * directly to A0/A1.
 *
 * Requires the Etherkit Si5351Arduino library (v2.x API).
 */

#include <Wire.h>
#include <si5351.h>

Si5351 si5351;

// Default sweep: 30 MHz to 35 MHz in 500 kHz increments = 11 points.
const uint32_t START_FREQ_HZ = 30000000UL;
const uint32_t STOP_FREQ_HZ  = 35000000UL;
const uint32_t STEP_FREQ_HZ  = 500000UL;

// Set this to the crystal fitted on your Si5351 module (commonly 25 MHz).
const uint32_t SI5351_XTAL_FREQ_HZ = 25000000UL;

// 24 x output frequency = PLLA from 720 MHz to 840 MHz.
// For this integer divider, phase word 24 sets CLK1 90 degrees from CLK0,
// provided both outputs use PLLA and the outputs are verified on a scope.
const uint8_t PLL_DIVIDER = 24;
const uint8_t PHASE_CLK0 = 0;
const uint8_t PHASE_CLK1 = PLL_DIVIDER;

const uint8_t PIN_I = A0;
const uint8_t PIN_Q = A1;
const uint8_t ADC_AVERAGES = 32;
const uint16_t PLL_LOCK_TIMEOUT_MS = 30;
const uint16_t BASEBAND_SETTLE_MS = 80;

uint32_t sample_id = 0;  // persists across sweeps

bool waitForPllALock(uint16_t timeout_ms) {
  const uint32_t t0 = millis();
  do {
    si5351.update_status();
    if (si5351.dev_status.SYS_INIT == 0 &&
        si5351.dev_status.LOL_A == 0 &&
        si5351.dev_status.LOS == 0) {
      return true;
    }
    delay(1);
  } while ((uint32_t)(millis() - t0) < timeout_ms);
  return false;
}

bool setQuadratureFrequency(uint32_t freq_hz) {
  // Etherkit set_freq_manual() takes frequency in 0.01 Hz units.
  const uint64_t freq_centihz = (uint64_t)freq_hz * 100ULL;
  const uint64_t pll_centihz = freq_centihz * (uint64_t)PLL_DIVIDER;

  const uint8_t err0 = si5351.set_freq_manual(
      freq_centihz, pll_centihz, SI5351_CLK0);
  const uint8_t err1 = si5351.set_freq_manual(
      freq_centihz, pll_centihz, SI5351_CLK1);

  if (err0 != 0 || err1 != 0) {
    return false;
  }

  si5351.set_phase(SI5351_CLK0, PHASE_CLK0);
  si5351.set_phase(SI5351_CLK1, PHASE_CLK1);

  // The phase registers take effect after a reset of their common PLL.
  si5351.pll_reset(SI5351_PLLA);
  return waitForPllALock(PLL_LOCK_TIMEOUT_MS);
}

uint32_t readAveragedADC(uint8_t pin) {
  // Discard one conversion after changing ADC channel to reduce mux memory
  // effects. The remaining readings are averaged in a 32-bit accumulator.
  (void)analogRead(pin);
  uint32_t sum = 0;
  for (uint8_t n = 0; n < ADC_AVERAGES; ++n) {
    sum += (uint16_t)analogRead(pin);
  }
  // Return the sum; the caller divides by ADC_AVERAGES as float so fractional
  // ADC counts are preserved. Maximum for 32 samples is 32736.
  return sum;
}

void setup() {
  Serial.begin(115200);
  analogReference(DEFAULT);  // ADC reference is the Arduino supply rail.

  pinMode(PIN_I, INPUT);
  pinMode(PIN_Q, INPUT);

  if (!si5351.init(SI5351_CRYSTAL_LOAD_8PF, SI5351_XTAL_FREQ_HZ, 0)) {
    Serial.println(F("ERROR,SI5351_INIT"));
    while (true) { delay(1000); }
  }

  // Route both outputs to PLLA once. Both must share the same PLL for a
  // defined phase relationship.
  si5351.set_ms_source(SI5351_CLK0, SI5351_PLLA);
  si5351.set_ms_source(SI5351_CLK1, SI5351_PLLA);

  // Keep the two clocks at the same drive strength. Adjust only after
  // checking the RF output loading and amplitude on an oscilloscope.
  si5351.drive_strength(SI5351_CLK0, SI5351_DRIVE_8MA);
  si5351.drive_strength(SI5351_CLK1, SI5351_DRIVE_8MA);
}

void loop() {
  for (uint32_t f = START_FREQ_HZ; f <= STOP_FREQ_HZ; f += STEP_FREQ_HZ) {
    if (!setQuadratureFrequency(f)) {
      Serial.print(F("ERROR,PLL_LOCK_OR_PROGRAM,"));
      Serial.println(f);
      continue;
    }

    // The configured baseband RC (e.g. 10 kohm x 0.1 uF = 1 ms) needs
    // several time constants. This delay is additional to PLL lock polling.
    delay(BASEBAND_SETTLE_MS);

    const uint32_t sum_i = readAveragedADC(PIN_I);
    const uint32_t sum_q = readAveragedADC(PIN_Q);
    const float avg_i = (float)sum_i / (float)ADC_AVERAGES;
    const float avg_q = (float)sum_q / (float)ADC_AVERAGES;

    Serial.print(F("RAW1,"));
    Serial.print(f);
    Serial.print(',');
    Serial.print(avg_i, 3);
    Serial.print(',');
    Serial.print(avg_q, 3);
    Serial.print(',');
    Serial.println(sample_id++);
  }
}
