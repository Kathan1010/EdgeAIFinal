# Demo day runbook (Team 19, ByteCrew)

How to run an unseen day at the door end to end, on Windows, with our board, our hub and our Assignment 1 battery model.

## 1. Board (once)

- Board: ESP32-S3-DevKitC-1 N16R8. Arduino IDE with **esp32 by Espressif Systems 3.x** (we use 3.3.12).
- Open `doorbell_system/doorbell_system.ino`. Tools: **ESP32S3 Dev Module**, **USB CDC On Boot: Enabled**, **PSRAM: OPI PSRAM**. Upload.
- Close the Serial Monitor (it holds the port), then check:

```
pip install -r requirements.txt
python board_link.py ports
python board_link.py --port COM5 info
```

`info` should show `word_model=qat8 gesture_model=qat8 espnn=yes tilt_free=1 word_hop=5 gest_thr=0.700 gest_cool=3.00`.

## 2. Three terminals

**Terminal 1: battery model (Assignment 1 repo, Kathan1010/EdgeAI)**

```
uvicorn app.main:app --host 127.0.0.1 --port 8001
```

**Terminal 2: hub (this repo)**

```
$env:A1_URL="http://127.0.0.1:8001"
uvicorn hub.app:app --host 127.0.0.1 --port 8000
```

**Terminal 3: the unseen day (this repo).** Replace `N` with the day number given and `COM5` with the board's port:

```
python door_scene.py --team 19 --day N
python play_scene.py --team 19 --port COM5 --day N --hub http://127.0.0.1:8000 --place word=sram gesture=sram --kernel word=simd gesture=simd --tag demo
python score_scene.py run_19_demo.json
```

## 3. Things that matter

- Use `127.0.0.1`, not `localhost`: on Windows `localhost` added about 2 s to hub replies.
- Keep `--place` and `--kernel`: opening the port resets the board to flash and kernel `c`.
- `RUN INVALID` is a link problem (cable, port, laptop), not the models: run it again.

| You see | Do this |
| --- | --- |
| `no PONG` | Other USB-C port or another data cable, close the Serial Monitor, press RST |
| `BATTERY MODEL IS NOT REACHABLE` | Start terminal 1, then restart terminal 2 |
| `ERR ... no ESP-NN` | Wrong core: drop the `--kernel` flags and run with `c` |
