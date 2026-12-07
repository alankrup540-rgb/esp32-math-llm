# esp32-math-llm: a tiny math AI that runs on an ESP32-S3 and answers on your phone

A 4.2 million parameter language model, trained from scratch on your PC, that runs **on an ESP32-S3 microcontroller**.
The board makes its own Wi-Fi network. You join it on your phone, open a web page, and ask math questions.
No internet, no cloud, no app.

It is a **toy**: it answers a fixed set of question types in a fixed format (below), and it is not a calculator.
It was built as a learning project.

```
phone ──Wi-Fi "MathBoard"──> ESP32-S3 (model in PSRAM) ──> answer
```

## What it can do

Always end a question with `=` and use numbers with up to 3 digits (0.100 to 999).

| Type | Example | Answer | Score* |
|---|---|---|---|
| natural log | `ln 7.30=` | `1.988` | 100% |
| log base 10 | `lg 250=` | `2.398` | 100% |
| square root | `sq 12.5=` | `3.536` | 100% |
| e to the x (x from -5 to 5) | `ex -0.85=` | `0.4274` | 100% |
| log with base 2 to 9 | `l7 4.00=` | `0.712` | about 94% |
| solve b^x = n | `2^x=9.00 x=` | `3.170` | about 95% |
| solve ax+b=c (a 2 to 9, whole-number answer) | `3x+5=20 x=` | `5` | 100% |
| add | `123+456=` | `579` | 100% |
| subtract | `50-72=` | `-22` | about 87% |
| divide | `355/113=` | `3.142` | about 46% |
| multiply | `12*34=` | `408` | about 35% |

*Score = exact-match rate on about 60 random test questions per type, from the same question generator it trained on.
The log questions come from a small fixed set of inputs, so part of that is memorization. It will guess on anything outside these formats.
Division and multiply are weak, and a wrong answer looks just as confident as a right one.

## What you need
- An **ESP32-S3 board with 8 MB of PSRAM and at least 8 MB of flash** (for example "ESP32-S3-DevKitC-1 N8R8" or N16R8) and a USB data cable.
  A plain ESP32 does not have enough memory. This project was tested on an N16R8 board.
- A Windows PC with **Python 3.10+** (the commands below are for Windows PowerShell; on Linux/Mac use `python3 -m venv .venv`, `.venv/bin/python`, and flash with `esptool` the same way).
- To train your own model: about 3 hours on a normal CPU. You can skip this and use the ready-made model in `models/`.
- To build the board program yourself: [arduino-cli](https://arduino.github.io/arduino-cli/) or the Arduino IDE with the "esp32 by Espressif" boards package (version 3.x).

## Quick start (use the ready-made model)

1. Download or clone this repo, open PowerShell in the repo folder.
2. Install the Python tools (one time):
```powershell
python -m venv .venv
.venv\Scripts\python -m pip install esptool
```
3. Build and flash the board program. **With the Arduino IDE:** open `esp32/mathboard/mathboard.ino`, then in the Tools menu choose
   Board **ESP32S3 Dev Module**, PSRAM **OPI PSRAM**, Flash Size **8MB (64Mb)** (or your board's size), and click Upload.
   (`partitions.csv` next to the sketch is used automatically. It reserves a 5 MB "model" area.)
   **With arduino-cli:**
```powershell
arduino-cli compile --fqbn "esp32:esp32:esp32s3:PSRAM=opi,FlashSize=8M" esp32/mathboard
arduino-cli upload --fqbn "esp32:esp32:esp32s3:PSRAM=opi,FlashSize=8M" -p COM5 esp32/mathboard
```
4. Put the model on the board. Find your board's port number, then flash (change `COM5` to your port):
```powershell
.venv\Scripts\python -m esptool chip-id
esp32\mathboard\flash_model.bat COM5
```
   If the board does not connect, hold the **BOOT** button, tap **RESET**, release both, and try again.
5. Unplug the board and plug it back in. Wait 30 seconds.
6. On your phone: Wi-Fi settings, join **MathBoard** (no password). If asked, stay connected even without internet, and turn off mobile data.
7. Open `http://192.168.4.1` (this is the board's own address, the same for every board) and ask a question.

## Train your own model

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python train.py            # about 3 hours; saves ckpt_v3.pt every 1000 steps; Ctrl+C is safe
.venv\Scripts\python export.py           # makes mathllm.bin (about 4.3 MB) and checks int8 matches the full model
esp32\mathboard\flash_model.bat COM5     # puts mathllm.bin on the board
```
`train.py --steps 300` is a quick test. `train.py --resume` continues from the saved file.
Keep other heavy programs closed while training, or it can slow down a lot.

## How it works
- **Model** (`model.py`): a small character-level transformer (7 layers, width 224, 7 heads, about 4.2M parameters, no biases, RMSNorm, ReLU).
- **Data** (`common.py`): there is no dataset. Questions are generated endlessly and the model is trained only on the answer characters.
  Answers to add, subtract and multiply are written with the digits **backwards** during training (579 becomes `975`), which small models learn far better. The board flips them back.
- **Shrinking** (`export.py`): weights become int8 with one scale per row, about 4.3 MB.
- **On the board** (`esp32/mathboard/mathboard.ino`): the model sits in its own flash partition, is copied into PSRAM at start, and the board runs the transformer in plain C. It also serves the web page.
- **`run.c`**: the same inference code as a plain C program for a PC or Raspberry Pi (`gcc -O2 -o run run.c -lm`, then `./run mathllm.bin "ln 7.30="`). It has not been tested.

## Making it better (ideas)
- Train longer or with more multiply/divide examples (they are the weakest).
- Add more question types by editing `make_sample` in `common.py`, then retrain.
- A bigger model (up to about 5 million parameters fits the 5 MB model area): `train.py --d 256 --layers 6 --heads 8 --ff 1024`.
- Longer numbers, and step-by-step answers ("scratchpad") for harder problems.

## Notes
- The board's Wi-Fi is open (no password) and has no internet, so only phones next to it can reach the page. Do not put your home Wi-Fi details in the code.
- Not tested: `run.c`, boards other than the one above, Linux/Mac.
- Licensed under the MIT License (see `LICENSE`): free to use, change and share.
