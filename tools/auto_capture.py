#!/usr/bin/env python3
"""
auto_capture.py - logs the Coordinator's serial output and takes a phone-camera photo of the USB meter
at every "POWER phase=... START/END" line, so nobody has to stand next to the meter.

Phone: Android with the free "IP Webcam" app (Start server). PC and phone on the same Wi-Fi.
Run inside the ESP-IDF PowerShell (pyserial is already installed there).

  python auto_capture.py --test  --url http://192.168.0.23:8080            # one test photo -> out/test.jpg
  python auto_capture.py --port COM5 --url http://192.168.0.23:8080 --out runB

Do NOT keep idf.py monitor open at the same time: only one program can use the serial port.
Output folder: photos (NN_PHASE_wK_START/END_a/b.jpg), periodic/ (backup photo every --every s),
serial_log.txt (every line with PC time) and events.csv (one row per START/END with the firmware's text).
"""
import argparse, csv, os, re, sys, threading, time, urllib.request
from datetime import datetime

try:
    import serial
except ImportError:
    sys.exit("pyserial is missing. Open the ESP-IDF PowerShell, or run: pip install pyserial")

PHASE_RE = re.compile(r"POWER phase=(\w+) workers=(\d+) (START|END)")


def stamp():
    return datetime.now().strftime("%H-%M-%S")


def grab(base, endpoint, path, tries=3):
    err = None
    for _ in range(tries):
        try:
            with urllib.request.urlopen(base.rstrip("/") + "/" + endpoint, timeout=10) as r:
                data = r.read()
            if len(data) > 2000:
                with open(path, "wb") as f:
                    f.write(data)
                return True
            err = "tiny reply (%d bytes)" % len(data)
        except Exception as e:
            err = e
        time.sleep(0.5)
    print("   [camera] FAILED: %s -> %s" % (path, err), flush=True)
    return False


def shoot_later(base, endpoint, folder, label, delays=(0.0, 2.0)):
    def run():
        for i, d in enumerate(delays):
            time.sleep(d if i == 0 else d - delays[i - 1])
            p = os.path.join(folder, "%s_%s_%s.jpg" % (label, "ab"[i], stamp()))
            ok = grab(base, endpoint, p)
            print("   [camera] %s %s" % ("saved" if ok else "MISSING", os.path.basename(p)), flush=True)
    threading.Thread(target=run, daemon=True).start()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", help="serial port of the Coordinator, e.g. COM5")
    ap.add_argument("--url", required=True, help="IP Webcam address, e.g. http://192.168.0.23:8080")
    ap.add_argument("--out", default="capture", help="output folder")
    ap.add_argument("--endpoint", default="photo.jpg", help="photo.jpg (full-res, autofocus) or shot.jpg (video frame)")
    ap.add_argument("--every", type=float, default=60, help="backup photo every N seconds (0 = off)")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--no-reset", action="store_true", help="do not reset the board when the script starts")
    ap.add_argument("--test", action="store_true", help="take one photo, save out/test.jpg and exit")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    if a.test:
        p = os.path.join(a.out, "test.jpg")
        ok = grab(a.url, a.endpoint, p)
        print("test photo saved: %s" % os.path.abspath(p) if ok else "could not reach the phone. Check the IP/port and Wi-Fi.")
        return 0 if ok else 1
    if not a.port:
        sys.exit("--port is required (e.g. --port COM5)")

    per = os.path.join(a.out, "periodic")
    os.makedirs(per, exist_ok=True)
    log = open(os.path.join(a.out, "serial_log.txt"), "a", encoding="utf-8", buffering=1)
    ev = open(os.path.join(a.out, "events.csv"), "a", newline="", encoding="utf-8")
    evw = csv.writer(ev)
    if ev.tell() == 0:
        evw.writerow(["pc_time", "n", "phase", "workers", "kind", "firmware_line"])

    ser = serial.Serial()
    ser.port, ser.baudrate, ser.timeout = a.port, a.baud, 0.5
    try:
        ser.dtr = False
        ser.rts = False
    except Exception:
        pass
    ser.open()
    if not a.no_reset:                      # pulse EN so the power test starts from the beginning
        try:
            ser.rts = True
            time.sleep(0.15)
            ser.rts = False
        except Exception as e:
            print("(could not pulse reset: %s - press RST on the Coordinator)" % e)
    print("Reading %s ... photos go to %s  (Ctrl+C to stop)" % (a.port, os.path.abspath(a.out)), flush=True)

    stop = threading.Event()
    if a.every > 0:
        def periodic():
            n = 0
            while not stop.wait(a.every):
                n += 1
                grab(a.url, a.endpoint, os.path.join(per, "p%04d_%s.jpg" % (n, stamp())))
        threading.Thread(target=periodic, daemon=True).start()

    n_events = 0
    buf = b""
    try:
        while True:
            chunk = ser.read(256)
            if not chunk:
                continue
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                text = line.decode("utf-8", "replace").rstrip("\r")
                t = datetime.now().strftime("%H:%M:%S.%f")[:-3]
                log.write("%s  %s\n" % (t, text))
                if "POWER" in text or "error" in text.lower() or "inference" in text.lower():
                    print(t, text, flush=True)
                m = PHASE_RE.search(text)
                if m:
                    ph, w, kind = m.groups()
                    n_events += 1
                    label = "%02d_%s_w%s_%s" % ((n_events + 1) // 2, ph, w, kind)
                    evw.writerow([t, (n_events + 1) // 2, ph, w, kind, text.strip()])
                    ev.flush()
                    shoot_later(a.url, a.endpoint, a.out, label)
                if "POWER test done" in text:
                    shoot_later(a.url, a.endpoint, a.out, "99_done", delays=(1.0,))
                    time.sleep(4)
                    print("Test finished. Photos and logs are in %s" % os.path.abspath(a.out))
                    return 0
    except KeyboardInterrupt:
        print("stopped.")
    finally:
        stop.set()
        ser.close()
        log.close()
        ev.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
