"""
cost_table.py -- our cost breakdown: memory, time, bytes and energy of one board run.

    python cost_table.py run_19_final.json run_19_day9_hubcheck.json      # board run, run with the hub

Times, runs and bytes are MEASURED by the board. Memory is counted from the arrays in the sketch.
Energy is an ESTIMATE from datasheet currents, not a measurement.
"""
import json
import sys

import numpy as np

# ESP32-S3 Series Datasheet v2.2, Table 5-9 (Modem-sleep: CPU running, radio off), 240 MHz, 3.3 V, 25 C,
# column Typ2 (all peripheral clocks on). The table is for chips without PSRAM; ours has 8 MB, so a real
# board draws somewhat more.
V = 3.3
IDLE, ACTIVE, SIMD = 47.6, 65.9, 87.9    # mA: both cores idle; one core, 32-bit data; one core, 128-bit data
extra = lambda ma: (ma - IDLE) * V / 1000                                    # W above idle

r, h = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
s, info, T = r["summary"], r["info"], r["seconds"]
WORD, GEST = info["word_bytes"], info["gesture_bytes"]
# features.h: window 480, re 512, im 512, power 257, mel weights 40x257, mel 40, cos 256, sin 256, DCT 13x40 (floats).
# malloc over 4,096 B goes to PSRAM in this core (CONFIG_SPIRAM_MALLOC_ALWAYSINTERNAL): that is the mel weights.
mel = 4 * 40 * 257
mfcc_sram = 4 * (480 + 512 + 512 + 257 + 40 + 256 + 256 + 13 * 40) + 4 * 480          # + the 480-sample frame
word_win, gest_win, act = 4 * 49 * 13, 4 * 100 * 6, 2 * 1024                           # act: shared by both models
framing = 32768 + (9 + 2048 + 4) + 1024                                                # USB queue, frame, CRC table
us = lambda k: s[k] / 1e6
sends = s["events"] + s["actions"]
named = sum(us(k) for k in ("feat_total_us", "word_total_us", "gest_total_us", "detect_total_us", "send_total_us"))
simd = lambda m: SIMD if info[f"{m}_kernel"] == "simd" else ACTIVE
rows = [  # stage, memory, seconds busy, runs, mA while busy
    ("MFCC features (A2)", f"{mfcc_sram:,} SRAM + {mel:,} PSRAM", us("feat_total_us"), s["feat_frames"], ACTIVE),
    ("Word model (A3)", f"{WORD:,} weights {info['word_place']} + {word_win:,} window + {act:,} activations*", us("word_total_us"), s["word_runs"], simd("word")),
    ("Gesture model (A4)", f"{GEST:,} weights {info['gesture_place']} + {gest_win:,} window + same activations*", us("gest_total_us"), s["gest_runs"], simd("gesture")),
    ("Detection + door rules", "under 200 B", us("detect_total_us"), s["word_runs"] + s["gest_runs"], ACTIVE),
    ("Sending results", "256 (USB send buffer)", us("send_total_us"), sends, ACTIVE),
    ("Framing, CRC, buffers", f"{framing:,} SRAM", us("busy_total_us") - named, None, ACTIVE),
]
print(f"run {sys.argv[1]}: {T:.0f} s, word {info['word_place']}/{info['word_kernel']}, gesture {info['gesture_place']}/{info['gesture_kernel']}\n")
print("| Stage | Memory (bytes) | Time per run | Runs per second | Share of processor | Energy above idle |\n|---|---|---|---|---|---|")
E = 0
for name, mem, t, n, ma in rows:
    e = t * extra(ma); E += e
    per = f"{1e6 * t / n:,.1f} us" if n else "-"
    print(f"| {name} | {mem} | {per} | {f'{n / T:.2f}' if n else '-'} | {100 * t / T:.3f} % | {1000 * e:,.1f} mJ |")
busy = us("busy_total_us"); Eidle = IDLE * V / 1000 * T
print(f"| **Total busy** | | | | **{100 * busy / T:.2f} %** | **{E:.2f} J** |")
t = [x["timings_ms"] for x in h["hub_replies"]]
print(f"| Link: board to hub | USB | {s['bytes_out']:,} bytes per day | | | |")
print(f"| Battery model (A1) | laptop | {np.mean([x['battery'] for x in t]):.1f} ms | per decision | | |")
print(f"| Reply (template) | laptop | under 0.1 ms (measured {np.mean([x['reply'] for x in t]):.2f}) | per decision | | |")
print("\n* one pair of 1,024-byte activation buffers, shared by both models\n")
print(f"energy of the day: idle {IDLE * V:.1f} mW x {T:.0f} s = {Eidle:.1f} J, plus stages {E:.2f} J = {Eidle + E:.1f} J; "
      f"both models {sum(x[2] * extra(x[4]) for x in rows[1:3]):.2f} J, models + MFCC {sum(x[2] * extra(x[4]) for x in rows[:3]):.2f} J")
print(f"bytes: {s['bytes_in']:,} in, {s['bytes_out']:,} out; raw sound would be {s['audio_samples'] * 2:,} out ({s['audio_samples'] * 2 / s['bytes_out']:,.0f} x more)")
# a real doorbell listening all day: no USB stream to unpack, so without the framing row
P = IDLE * V / 1000 + sum(x[2] * extra(x[4]) for x in rows[:5]) / T
print(f"always listening, without the USB work: {1000 * P:.0f} mW = {1000 * P / V:.0f} mA; an ASSUMED 2,000 mAh battery lasts {2000 / (1000 * P / V):.0f} h")
