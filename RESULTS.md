# Results: evidence for the report (Team 19)

## 1. Why the word model is QAT 8-bit

`python compare_word_models.py`. Same data, seed and training as the notebook. *Clips*: accuracy on 72 held-out
clips (one clip = 1.4 points). *Stream*: our final settings, average of days 1 and 3-8, out of 258 actions.

| Model | Clips | How sure (mean top probability) | Stream F1 | Right / wrong actions | Weight bytes on the board |
|---|---|---|---|---|---|
| float | 0.833 | 0.96 | 0.893 | 218 / 12 | 172,440 |
| PTQ 8 | 0.833 | 0.96 | 0.893 | 218 / 12 | 43,416 |
| **QAT 8 (ours)** | **0.861** | 0.96 | **0.898** | 219 / 11 | 43,416 |
| PTQ 4 | 0.833 | 0.96 | 0.895 | 218 / 11 | 43,416 |
| QAT 4 | 0.847 | 0.97 | 0.889 | 217 / 13 | 43,416 |
| PTQ 3 | 0.847 | 0.97 | 0.894 | 218 / 12 | 43,416 |
| QAT 3 | 0.847 | 0.97 | 0.898 | 219 / 11 | 43,416 |
| PTQ 2 | 0.444 | 0.48 | 0.747 | 163 / 15 | 43,416 |
| QAT 2 | 0.778 | 0.85 | 0.886 | 213 / 10 | 43,416 |

- From 8 down to 3 bits the differences are one or two clips: too small to rank the models.
- 8-bit is 4x smaller than float and can use ESP-NN. Fewer bits save nothing here, because every weight is
  still stored in one byte. So there is no reason to go below 8.
- 2 bits is where it breaks: PTQ collapses and is unsure of itself; QAT recovers most of it.
- We chose QAT 8 first (the kit's default) and made this comparison afterwards. It supports the choice; it did not drive it.

## 2. Cost breakdown

| Stage | Memory (bytes) | Time per run | Runs per second | Share of processor | Energy above idle |
|---|---|---|---|---|---|
| MFCC features (A2) | 13,252 SRAM + 41,120 PSRAM | 1,776.2 us | 50.00 | 8.880 % | 1,608.8 mJ |
| Word model (A3) | 43,416 weights sram + 2,548 window + 2,048 activations* | 692.1 us | 9.97 | 0.690 % | 275.3 mJ |
| Gesture model (A4) | 41,048 weights sram + 2,400 window + same activations* | 634.3 us | 4.97 | 0.315 % | 125.8 mJ |
| Detection + door rules | under 200 B | 1.4 us | 14.94 | 0.002 % | 0.4 mJ |
| Sending results | 256 (USB send buffer) | 30.6 us | 0.28 | 0.001 % | 0.2 mJ |
| Framing, CRC, buffers | 35,853 SRAM | - | - | 15.922 % | 2,884.5 mJ |
| **Total busy** | | | | **25.81 %** | **4.89 J** |
| Link: board to hub | USB | 2,037 bytes per day | | | |
| Battery model (A1) | laptop | 12.9 ms | per decision | | |
| Reply (template) | laptop | under 0.1 ms (measured 0.00) | per decision | | |

\* one pair of 1,024-byte activation buffers, shared by both models


- energy of the day: idle 157.1 mW x 300 s = 47.1 J, plus stages 4.89 J = 52.0 J; both models 0.40 J, models + MFCC 2.01 J
- bytes: 10,170,013 in, 2,037 out; raw sound would be 9,600,000 out (4,713 x more)
- always listening, without the USB work: 164 mW = 50 mA; an ASSUMED 2,000 mAh battery lasts 40 h

Where the numbers come from:
- Times, runs and bytes: measured on the board (`run_19_final.json`, day 1). Laptop rows: `run_19_day9_hubcheck.json`.
- Memory: counted from the arrays in the sketch. The PSRAM entry follows from the core's setting that sends
  allocations over 4,096 bytes to PSRAM; we did not measure its address.
- Energy: an estimate. ESP32-S3 Series Datasheet v2.2, Table 5-9, 240 MHz, radio off, 3.3 V, all peripheral clocks
  on: idle 47.6 mA; one core with 32-bit data 65.9 mA; one core with 128-bit data (used for simd) 87.9 mA.
- Two limits: the datasheet table is for chips without PSRAM (ours has 8 MB), and our sketch keeps checking for data
  while it waits, so the real idle power is higher than the table's idle row.

What it shows:
- Unpacking the USB stream is 62 % of the busy time. It exists only because the laptop plays the microphone.
- SRAM + simd cut the two models from 0.76 J to 0.40 J a day, but idling costs 47 J, so the whole day changes by under 1 %.
- Battery: a doorbell that listens all day at about 50 mA would empty an assumed 2,000 mAh battery in under 2 days. Our
  Assignment 1 model says about 47 days for day 1's readings before any visitor. It only sees voltage, temperature,
  rings, Wi-Fi and age, so it cannot see this cost. Our compute also barely depends on visitors: the models run all the
  time, and one decision costs microseconds.

## 3. Three mistakes, from what the model saw (one gesture run every 0.2 s)

**A. Day 1, 109.9 s: a knock was ignored, and the "go" after it was lost.**
The model said knock 0.90, then knock 0.31, then knock 0.85, then circle 0.96. We need two in a row above 0.70, and the
weak one in the middle broke the run. The door stayed asleep, so the ring at 112.8 s was ignored too. All 3 missed
visitors on day 1 and 3 of the 4 on day 2 were knocks: a knock is too short for this rule.

**B. Day 2, 187.4 s: a wave was ignored although the model was certain.**
The wave began like a circle (0.94, 0.91), so "circle" fired first. Its 3 s cool-down then blocked 8 runs in a row of
wave at 0.97-1.00, and the "cancel" at 189.9 s was lost. This is the same flaw our tilt fix removes, but only for tilts.
Removing it for every gesture caused 3 false urgents on one validation day, so we kept the narrow fix.

**C. Day 2, 203.2 s: a tilt that never happened, caused by our own fix.**
At the end of a real circle the model said tilt 0.76 and 0.82, just over the threshold. The kit's cool-down would have
blocked it; our fix let it through. Do not disturb went ON. At 223.7 s the owner really tilted to switch it on, which
switched it OFF instead. The ring at 278.5 s would then have disturbed an owner who had asked for quiet. The hub's reply
tells the owner the state after every tilt, so they can notice and undo it.

## 4. Domain shift: the kit's demo models at our door

The demo models in the kit's sketch were trained at another door. We read their weights from the kit's header files and
ran them on the twin with the kit's settings. (The same reader, given our headers, reproduces all 44 board detections.)

| Day 1 | Words right | Words never said | Gestures right | Correct / wrong actions |
|---|---|---|---|---|
| First 60 s, demo models | 0 of 3 | 5 | 5 of 5 | 6 / 1 of 7 |
| First 60 s, our models | 2 of 3 | 2 | 5 of 5 | 7 / 0 of 7 |
| Full day, demo models | 2 of 15 | 14 | 22 of 27 | 25 / 7 of 39 |
| Full day, our models | 11 of 15 | 5 | 21 of 27 | 27 / 3 of 39 |

The sound suffers and the motion does not: our door's hum, whine and noise differ from the demo door's.
