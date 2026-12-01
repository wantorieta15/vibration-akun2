# Vibration Trend Classification and Onset Estimation

[![make.fun](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/wantorieta15/vibration-akun2/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/wantorieta15/vibration-akun2/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Entry by **@wantorieta15** (Akun 2) for the Make Fun bounty
**Vibration Trend Classification and Onset Estimation**
(`u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08`, $20).

`main.py` (Python 3.13 standard library only, deterministic) reads an
irregularly sampled vibration series from `MAKEFUN_INPUT_DIR` and writes
`{"label": ..., "onset_time": ...}` to `MAKEFUN_OUTPUT_DIR`.

## Method

- **Floor separation:** inactive periods log very low floor readings.
  The largest gap in sorted log10 values splits floor from active
  readings, judged by how the two groups interleave in time (sprinkled,
  sandwiched, or a leading block with density check).
- **Glitch removal:** a reading far from its local median *and* from both
  immediate neighbours is an isolated sensor glitch; genuine steps,
  ramps and multi-reading spikes are never removed.
- **Rules A/B/C:** fewer than 15 active readings, an active span under
  14 days, or a departure only at the very end with 2–5 elevated
  readings gives `insufficient_data`; a change also needs 6 pre-onset
  readings spanning 10 days and 7 post-onset readings spanning 14 days.
- **Segmentation + Mann-Kendall:** binary segmentation on log values
  (SSE gain vs a BIC-style penalty) gives piecewise-linear segments;
  each segment gets a Theil–Sen slope and a Mann–Kendall Z.
- **Classification:** baseline (median of the first readings) vs end
  level vs sliding-window peak. A peak far above a recovered end is
  `spike_recovery`; an elevated flat end is `step_stable`; an elevated
  end that is still rising is `sustained_rise`; otherwise `no_change`.
- **Onset:** the segment boundary of the change — first steep segment
  (plus its short elevated predecessor) for a rise, first persistent
  level jump for a step, the spike segment for a spike.

## Local validation

All 8 public dev examples pass the kit's official checker
(`examples/reference/checker/main.ts`):

| case | label | onset |
| --- | --- | --- |
| dev-1 | sustained_rise | 42.149 |
| dev-2 | no_change | — |
| dev-3 | insufficient_data | — |
| dev-4 | step_stable | 74.150 |
| dev-5 | no_change | — |
| dev-6 | step_stable | 49.700 |
| dev-7 | spike_recovery | 38.986 |
| dev-8 | no_change | — |

Two test runs over all 8 dev cases produce byte-identical outputs.
A synthetic suite (linear/accelerating/two-stage rises, abrupt/ramp/
overshoot steps, small and large spikes, drift, transients, floor at
series start, insufficient-data shapes, and a 30,000-point series) also
classifies every case correctly.
