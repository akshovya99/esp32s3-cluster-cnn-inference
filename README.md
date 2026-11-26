# Distributed CNN inference on a low-cost ESP32-S3 cluster

Code, tools and measurement logs for the bachelor's thesis
**"Distributed CNN Inference on a Low-Cost ESP32-S3 Cluster for Offline Plant Disease Classification"**
(Shrestha Akshovya, Dept. of Smart Computing, Kyungdong University Global, 2026; advisor Prof. Hussein).

Four ESP32-S3-N16R8 boards (one Coordinator and up to three Workers) classify PlantVillage leaf images with an
INT8 CNN whose convolution and fully connected layers are sharded by output channel. The boards are joined by a
shared SPI bus (20 MHz) and, for comparison, by ESP-NOW. The same network and golden images are run on one
ESP32-S3 and on a Raspberry Pi 4 Model B (4 GB).

![Cluster](docs/cluster_photo.jpg)

## What is here

| Folder | Contents |
|---|---|
| `host/` | `plant_cnn.py` (training, INT8 quantisation, reference model, C header export), `eval_accuracy.py` (full test-split accuracy with Wilson intervals) |
| `models/` | `model_A.h`, `model_B.h`: INT8 weights, golden images and golden logits (Model A 12/24/48 channels, Model B 24/48/96) |
| `firmware/spi/` | Coordinator and Worker firmware for the wired SPI cluster (ESP-IDF v6.1): `cluster.h` (reliable transfers), `spi_link.h` (SPI link layer), `cnn_int8.h` (INT8 kernels) |
| `firmware/espnow/` | Coordinator and Worker firmware for the ESP-NOW cluster (same sharding code) |
| `pi/` | `pi_bench.c`, the same kernel and golden images on the Raspberry Pi 4, and `build_and_run.sh` |
| `tools/` | `auto_capture.py` / `auto_capture_pi.py` (read the serial or SSH log and photograph the USB meter at every phase boundary through the IP Webcam phone app), `pi_power.sh` (idle and busy phases on the Pi) |
| `data/energy/` | Serial logs and event tables of every energy run (photos are in the release assets) |
| `docs/` | Photo of the cluster, SPI wiring diagram, result figures |

## Wiring (SPI cluster)

| Signal | Coordinator | Worker |
|---|---|---|
| MOSI / SCK / MISO | GPIO 11 / 12 / 13 (shared) | GPIO 11 / 12 / 13 |
| CS, Workers 1/2/3 | GPIO 4 / 5 / 6 | GPIO 10 |
| READY, Workers 1/2/3 | GPIO 15 / 16 / 17 | GPIO 15 |
| Ground | common | common |

The bus works at 10 MHz and 20 MHz with three Workers; transfers failed at 30 MHz and 40 MHz on breadboard wiring.

## Main results

| | Model A (12/24/48) | Model B (24/48/96) |
|---|---|---|
| INT8 test accuracy (full 5,431-image split) | 65.14% | 80.61% |
| Single ESP32-S3 latency | 377.7 ms | 1320 ms |
| Three Workers over SPI | 203.2 ms (1.86 times) | 530 ms (2.49 times) |
| Raspberry Pi 4, one core, 1.8 GHz | see thesis, Table 5.7 | 20.4 ms |

Measured energy per inference, Model B (inline KCX-017 USB meter, mAh counter read by photograph at the start
and end of each timed phase; E = mAh x V x 3.6):

| Configuration | With hub (J) | Net of idle (J) |
|---|---|---|
| ESP32-S3 single board | 0.78 | 0.18 |
| ESP32-S3, 3 Workers | 0.75 | 0.15 |
| Raspberry Pi 4, one core, clock capped at 1.2 GHz (31.0 ms per inference) | 0.13 (no hub) | 0.02 |

The cluster is faster than a single board but not more energy-efficient. The Pi was capped at 1.2 GHz because the
meter's voltage drop made it throttle at the default clock. The full tables, the method and the limits are in the thesis.

## Reproduce

**Model and reference (host).** Needs Python with TensorFlow and `tensorflow_datasets`
(`plant_village`, seed 0, 80/10/10 split):

```
python host/plant_cnn.py train          # writes export/ with model_A.h and model_B.h
python host/plant_cnn.py selftest       # numpy reference against the C kernels (needs gcc)
python host/eval_accuracy.py models/model_A.h models/model_B.h
```

**Firmware.** ESP-IDF v6.1, target `esp32s3`. Copy `model_A.h` and `model_B.h` into the Coordinator and Worker
`main` folders, then in each of `firmware/spi/coordinator` and `firmware/spi/worker`:

```
idf.py set-target esp32s3
idf.py -p COMx flash monitor
```

Flash the Workers first, then the Coordinator. `MODEL_SEL` selects Model A or B and `POWER_TEST` switches the
Coordinator into the energy-measurement mode (idle, single-board and cluster phases).

**Raspberry Pi.**

```
cd pi && sh build_and_run.sh              # latency, golden check
echo 1200000 | sudo tee /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq   # cap at 1.2 GHz, valid until reboot
./pi_power.sh 300 300 30                  # copy tools/pi_power.sh next to bench_B first
```

**Energy runs.** Put the KCX-017 meter between the power source and the board, start the IP Webcam app on a phone
that sees the meter, then for the ESP32-S3 cluster

```
python tools/auto_capture.py --port COM5 --url http://PHONE_IP:8080 --out runX
```

and for the Pi

```
python tools/auto_capture_pi.py --ssh USER@PI_IP --cmd "cd ~/bench && ./pi_power.sh 300 300 30" --url http://PHONE_IP:8080 --out runPi
```

## Energy data

`data/energy/` holds the logs only: `serial_log.txt` (every line with the PC time) and `events.csv` (one row per
phase start and end). The meter photographs are attached to the release as zip files.

| Run | What it is |
|---|---|
| `runB` | Model B, four boards powered: idle, single board, 1, 2 and 3 Workers (600 s phases). Its single-board phase ran at 4 s per inference and was discarded. |
| `runC` | First attempt with the Coordinator alone (slow single-board loop, discarded). |
| `runE` | Single-board repeat after the loop fix (1.48 s per inference). |
| `runPi` | Raspberry Pi 4, idle phase (300 s). The busy phase of this run was interrupted when the SSH link dropped. |
| `runPi2` | Raspberry Pi 4, busy phase (300 s, 9,900 inferences, 0 mismatches). |

## Hardware cost

Four ESP32-S3-N16R8 boards, 39,320 KRW in total (9,830 KRW each); Raspberry Pi 4 Model B 4 GB, 120,000 KRW;
powered USB hub, 15,400 KRW; KCX-017 inline USB meter, 9,050 KRW.

## Licence and AI use

MIT licence (see `LICENSE`). The thesis lists in Appendix D which parts of the code were written or debugged with
the help of a generative AI tool (Claude, Anthropic).
