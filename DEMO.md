# Demo day runbook (Team 19, ByteCrew)

How to run an unseen day at the door end to end, on Windows, with our board, our hub and our Assignment 1 battery model.

## 1. Board

- Board: ESP32-S3-DevKitC-1 N16R8, esp32 core **3.3.12** (3.3.3 gave the same detections but lost replies to commands).
- Our final build is already on the board and tested: nothing to install or upload.
- Plug a data cable into the socket marked **USB**. With our build the other socket does not work. On our laptop the board is **COM10**.
- Close the Arduino Serial Monitor (it holds the port), then check:

```
python board_link.py --port COM10 info
python board_check.py --port COM10 --team 19 --stress 2
```

The stress check plays two full days (over 10 minutes): run it the day before, not just before the demo.

`info` should show `word_model=qat8 gesture_model=qat8 espnn=yes tilt_free=1 word_hop=5 gest_thr=0.700 gest_cool=3.00`.

Do not run `pip install` on the demo laptop: there it installs into Anaconda, not the Python we tested with. Everything is already installed.

Only if the board ever has to be re-flashed: open `doorbell_system/doorbell_system.ino`, Tools **ESP32S3 Dev Module**, **USB CDC On Boot: Enabled**, **PSRAM: OPI PSRAM**, then Upload.

## 2. Three terminals

**Terminal 1: battery model (Assignment 1 repo, Kathan1010/EdgeAI)**

```
python -m uvicorn app.main:app --host 127.0.0.1 --port 8001
```

**Terminal 2: hub (this repo)**

```
$env:A1_URL="http://127.0.0.1:8001"
python -m uvicorn hub.app:app --host 127.0.0.1 --port 8000
```

Use `python -m uvicorn`, not plain `uvicorn`: plain `uvicorn` starts from Anaconda on our laptop.

**Terminal 3: the unseen day (this repo).** Replace `N` with the day number given:

```
python door_scene.py --team 19 --day N
python play_scene.py --team 19 --port COM10 --day N --hub http://127.0.0.1:8000 --place word=sram gesture=sram --kernel word=simd gesture=simd --tag demo
python score_scene.py run_19_demo.json
```

## 3. Things that matter

- Use `127.0.0.1`, not `localhost`: on Windows `localhost` added about 2 s to hub replies.
- Keep `--place` and `--kernel`: opening the port resets the board to flash and kernel `c`.
- `RUN INVALID` is a link problem (cable, port, laptop), not the models: run it again.

| You see | Do this |
| --- | --- |
| `no PONG` | Cable in the socket marked USB, a data cable, port COM10, Serial Monitor closed, press RST |
| `BATTERY MODEL IS NOT REACHABLE` | Start terminal 1, then restart terminal 2 |
| `ERR ... no ESP-NN` | Wrong core: drop the `--kernel` flags and run with `c` |
