# -*- coding: utf-8 -*-
"""
Robust Windows dual-USB-camera recorder.

Records from N cameras simultaneously (default: the two Arducam USB3 units),
one capture+encode thread per camera so a stall on one never blocks the other.

- Fixed FPS (default 10), per-camera pacing
- Automatic file splitting (default 30 min), per camera
- Long default duration (see HOURS below; changeable via --hours)
- Codec fallback: mp4v -> MJPG -> avc1
- Disk-space preflight, scaled by camera count
- Side-by-side preview window (press 'q' to skip ahead / stop)
- Preview-only mode (--preview-only or PREVIEW_ONLY below): live view for framing /
  setting camera distance, with no recording and no files written
- Per-camera logging of dropped frames and part stats
- Auto-reopen of a camera that stops delivering frames
- Email notification each time a part file finishes, on by default (see DEFAULT_EMAIL_CONFIG
  below; disable with --no-email)

No CLI args are required -- running with none (e.g. VS Code's Run button) uses the module
constants below (HOURS, DEFAULT_BASENAME, DEFAULT_EMAIL_CONFIG, etc.) for a full real run.

Machine notes (measured on this PC, 2026-08-07):
    Cameras : index 0 = Arducam B0496 (USB3 2MP)
              index 1 = Integrated Webcam   <- laptop cam, auto-selection skips it
              index 2 = Arducam B0496 (USB3 2MP)
    The two Arducams expose exactly ONE mode: 1280x720 YUY2, fixed 10 fps.
    There is no 1920x1080 and no MJPG mode on them, so --width/--height default
    to 1280x720 and --fourcc defaults to 'auto'. Overriding those is ignored by
    the driver, which silently returns 1280x720 anyway.
    Output  : D:\\recordings  (SanDisk "Extreme SSD", exFAT, ~2.9 TB free)
    Per-camera output folders are named via CAMERA_FOLDER_NAMES below (edit that dict to
    rename), with --basename appended, e.g. --outdir's default of
    D:\\recordings\\FMS25Aug26_T2\\CamA_FMS25Aug26_T2\\ (see DEFAULT_BASENAME below).

Runs with the lid closed:
    Requires BOTH of the following (the script only does #2):
    1. Windows "when I close the lid" set to "Do nothing" on AC power:
           powercfg /setacvalueindex SCHEME_CURRENT SUB_BUTTONS LIDACTION 0
           powercfg /setactive SCHEME_CURRENT
       (already applied on this machine as of 2026-08-09; it's a hidden setting so it
       won't show in `powercfg /query` even though it's in effect.)
    2. The process calls SetThreadExecutionState (see prevent_sleep/allow_sleep below)
       so Windows' own idle-sleep and display-timeout logic don't kick in either.

Email notifications (on by default, reads DEFAULT_EMAIL_CONFIG below):
    Uses Python's built-in smtplib -- no extra package to install. A plain-text email (no
    video attached -- parts run 1-2+ GB) is sent every time a camera finishes a part file
    (i.e. every --split-min), with the camera label, part number, file path/size, and
    frame/dropped counts, to the config file's "to_addr". If DEFAULT_EMAIL_CONFIG doesn't exist,
    the recording still runs -- email is just skipped with a warning. Pass --no-email to
    turn it off deliberately, or --email-config/--email-to to point elsewhere.
    One-time setup for a Gmail sending account:
    1. Enable 2-Step Verification on the sending Gmail account (myaccount.google.com/security).
    2. Create an App Password at myaccount.google.com/apppasswords (choose "Mail" / "Other").
       Copy the 16-character password it gives you.
    3. Save {"smtp_host": "smtp.gmail.com", "smtp_port": 587, "username": "you@gmail.com",
       "password": "the 16-char app password", "to_addr": "recipient@example.edu"}
       to DEFAULT_EMAIL_CONFIG's path below.

Typical use:
    python record_cam.py                                       # just uses the defaults below
    python record_cam.py --list-cams
    python record_cam.py --preview-only --cams 1                # live view only, no recording
    python record_cam.py --basename walle --hours 12          # auto-picks cams 0 and 2
    python record_cam.py --cams 0,2 --basename walle --hours 12   # pin the indices explicitly
    python record_cam.py --basename walle --hours 12 --no-email
"""

import cv2
import numpy as np
import os
import time
import logging
import argparse
import shutil
import threading
import queue
import json
import smtplib
from email.message import EmailMessage
from datetime import datetime, timedelta
from pathlib import Path
import signal
import sys
import subprocess
import re
import ctypes
import atexit

# Cameras to ignore when auto-selecting (substring match, case-insensitive).
DEFAULT_EXCLUDE = "integrated,internal,virtual,obs"

# Email notifications are ON by default (so hitting VS Code's Run button just works) and
# read this config file; override with --email-config, or turn them off with --no-email.
# The recipient comes from "to_addr" in that file (kept out of the repo so no address is
# published); --email-to overrides it for one run.
DEFAULT_EMAIL_CONFIG = r"C:\Users\Admin\email_config.json"

# Edit these to change the defaults without typing --hours / --preview-min every run.
# Both can still be overridden on the command line.
HOURS = 72.0
PREVIEW_MIN = 1

# Set True (or pass --preview-only) to just show the live camera view -- e.g. for setting
# camera distance/framing -- with NO recording, no files written and no emails. The window
# stays open until you press 'q', close it, or hit Ctrl-C.
PREVIEW_ONLY = False

# Default --basename: <BASENAME_PREFIX><today's date><BASENAME_SUFFIX>, recomputed each run
# so it doesn't go stale. Edit the prefix/suffix, or override entirely with --basename.
BASENAME_PREFIX = "FRD4_test"
BASENAME_SUFFIX = "_T1"
DEFAULT_BASENAME = f"{BASENAME_PREFIX}{datetime.now().strftime('%d%b%y')}{BASENAME_SUFFIX}"

# Per-camera output folder name, keyed by OpenCV index (see --list-cams). Any index not
# listed here falls back to the auto-generated label (e.g. "cam0_Arducam..."). --basename
# is appended automatically, e.g. "CamA_FMS25Aug26_T2".
CAMERA_FOLDER_NAMES = {
    0: "CamA",
    2: "CamB",
}


# ------------ Keep the machine awake ------------
# Closing the lid still triggers Windows' "lid close action" directly, bypassing normal
# idle-sleep logic -- SetThreadExecutionState alone can't override that. This is paired
# with setting "when I close the lid" to "Do nothing" (on AC) via powercfg. Both are needed.
_ES_CONTINUOUS = 0x80000000
_ES_SYSTEM_REQUIRED = 0x00000001
_ES_DISPLAY_REQUIRED = 0x00000002


def prevent_sleep():
    if os.name == 'nt':
        ctypes.windll.kernel32.SetThreadExecutionState(
            _ES_CONTINUOUS | _ES_SYSTEM_REQUIRED | _ES_DISPLAY_REQUIRED)


def allow_sleep():
    if os.name == 'nt':
        ctypes.windll.kernel32.SetThreadExecutionState(_ES_CONTINUOUS)


# ------------ Helpers ------------
def fourcc_code(code):
    """cv2.VideoWriter_fourcc moved to cv2.VideoWriter.fourcc in newer OpenCV."""
    try:
        return cv2.VideoWriter_fourcc(*code)
    except AttributeError:
        return cv2.VideoWriter.fourcc(*code)


def human_gb(bytes_val):
    return bytes_val / (1024**3)


def estimate_storage_gb(hours, fps, width, height, codec_name):
    base_scale = (width * height) / (1920 * 1080)
    fps_scale = fps / 10.0
    if codec_name == 'avc1':
        per_hour_gb = 2.2 * base_scale * fps_scale
    elif codec_name == 'mp4v':
        per_hour_gb = 4.0 * base_scale * fps_scale
    else:
        per_hour_gb = 40.0 * base_scale * fps_scale
    return per_hour_gb * hours


def safe_makedirs(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def setup_logger(outdir: Path, basename: str):
    log_file = outdir / f"{basename}_log.txt"
    logger = logging.getLogger("record_cam")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fh = logging.FileHandler(str(log_file), encoding="utf-8")
    fh.setFormatter(logging.Formatter(
        "%(asctime)s - %(threadName)s - %(levelname)s - %(message)s"))
    logger.addHandler(fh)
    logger.info("Logger initialized.")
    logger.log_file = log_file
    return logger


def append_script_source(logger):
    """Append a copy of this script's own source to the end of the log file, for
    provenance -- so the log is self-contained proof of exactly what code produced it."""
    try:
        script_path = Path(__file__).resolve()
        source = script_path.read_text(encoding="utf-8")
        with open(logger.log_file, "a", encoding="utf-8") as f:
            f.write("\n\n" + "=" * 80 + "\n")
            f.write(f"Full script source ({script_path.name}) as run:\n")
            f.write("=" * 80 + "\n\n")
            f.write(source)
            f.write("\n")
    except Exception as e:
        logger.warning(f"Could not append script source to log: {e}")


def open_writer(filename, fps, size, codec, logger):
    writer = cv2.VideoWriter(str(filename), fourcc_code(codec), fps, size)
    if not writer.isOpened():
        logger.error(f"Could not open VideoWriter for {filename} with codec {codec}")
        return None
    logger.info(f"Opened VideoWriter: {filename} (codec={codec}, size={size[0]}x{size[1]})")
    return writer


def pick_codec_and_ext(preferred_codecs):
    mapping = {'avc1': '.mp4', 'mp4v': '.mp4', 'MJPG': '.avi', 'XVID': '.avi'}
    return [(c, mapping.get(c, '.mp4')) for c in preferred_codecs]


def create_part_filename(outdir: Path, basename: str, part_number: int, ext: str):
    return outdir / f"{basename}_part{part_number:04d}{ext}"


def sanitize(name: str):
    return re.sub(r'[^A-Za-z0-9_.-]+', '_', name).strip('_') or "cam"


# ------------ Camera discovery ------------
def dshow_device_names():
    """
    DirectShow device names in the same order OpenCV's CAP_DSHOW uses for indices.
    Requires pygrabber (pip install pygrabber). Returns None if unavailable.
    """
    if os.name != 'nt':
        return None
    try:
        from pygrabber.dshow_graph import FilterGraph
    except ImportError:
        return None
    try:
        return list(FilterGraph().get_input_devices())
    except Exception:
        return None


def wmi_camera_names():
    """Fallback name listing via PnP (order does NOT necessarily match OpenCV indices)."""
    if os.name != 'nt':
        return []
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "Get-CimInstance Win32_PnPEntity | Where-Object { $_.PNPClass -eq 'Camera' } "
             "| Select-Object -ExpandProperty Name"],
            capture_output=True, text=True, timeout=25)
        return [l.strip() for l in out.stdout.splitlines() if l.strip()]
    except Exception:
        return []


def open_capture(index, args):
    """Open one camera and negotiate format. Returns (cap, (w, h)) or (None, None)."""
    if os.name == 'nt':
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(f"/dev/video{index}", cv2.CAP_V4L2)
    if not cap.isOpened():
        cap.release()
        return None, None

    # A compressed format must be requested BEFORE the resolution. Left at 'auto' the
    # driver's native mode is used -- correct for the Arducams, which offer YUY2 only.
    if args.fourcc and args.fourcc.lower() != "auto":
        cap.set(cv2.CAP_PROP_FOURCC, fourcc_code(args.fourcc))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, args.fps)
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # keep latency low; ignored by some drivers
    except Exception:
        pass

    ok, frame = cap.read()
    if not ok or frame is None:
        cap.release()
        return None, None
    h, w = frame.shape[:2]
    return cap, (w, h)


def probe_indices(args, max_index=8):
    """Brute-force probe of camera indices. Returns list of (index, w, h)."""
    found = []
    for i in range(max_index):
        cap, size = open_capture(i, args)
        if cap is not None:
            found.append((i, size[0], size[1]))
            cap.release()
    return found


def resolve_cameras(args, logger):
    """
    Decide which camera indices to record. Returns list of (index, label).
    """
    names = dshow_device_names()

    def label_for(idx):
        if names and idx < len(names):
            return f"cam{idx}_{sanitize(names[idx])}"
        return f"cam{idx}"

    # 1. Explicit indices win.
    if args.cams and args.cams.lower() != "auto":
        idxs = []
        for tok in args.cams.split(","):
            tok = tok.strip()
            if tok:
                idxs.append(int(tok))
        return [(i, label_for(i)) for i in idxs]

    # 2. Name-based auto-selection (needs pygrabber).
    if names:
        excl = [e.strip().lower() for e in args.exclude_name.split(",") if e.strip()]
        want = args.match_name.strip().lower() if args.match_name else None
        chosen = []
        for i, nm in enumerate(names):
            low = nm.lower()
            if want and want not in low:
                continue
            if not want and any(e in low for e in excl):
                continue
            chosen.append(i)
        if chosen:
            chosen = chosen[:args.num_cams]
            logger.info(f"Auto-selected cameras by name: "
                        f"{[(i, names[i]) for i in chosen]}")
            return [(i, label_for(i)) for i in chosen]
        logger.warning("Name-based auto-selection matched nothing; falling back to probing.")

    # 3. Probe fallback.
    print("[INFO] pygrabber not available (pip install pygrabber) -- probing camera indices...")
    found = probe_indices(args)
    if not found:
        return []
    chosen = [f[0] for f in found[:args.num_cams]]
    logger.info(f"Probe-selected camera indices: {chosen}")
    print(f"[WARN] Selected indices {chosen} by probe order. Verify with --list-cams "
          f"and pin them with --cams if the wrong camera is picked.")
    return [(i, label_for(i)) for i in chosen]


def do_list_cams(args):
    print("=== DirectShow devices (index order matches OpenCV --cams) ===")
    names = dshow_device_names()
    if names:
        for i, nm in enumerate(names):
            print(f"  [{i}] {nm}")
    else:
        print("  (pygrabber not installed -- run: pip install pygrabber)")
        wmi = wmi_camera_names()
        if wmi:
            print("  PnP camera names (order may NOT match OpenCV indices):")
            for nm in wmi:
                print(f"    - {nm}")

    print("\n=== Probing indices (opening each camera, please wait) ===")
    for i, w, h in probe_indices(args):
        nm = names[i] if names and i < len(names) else "?"
        print(f"  [{i}] opened at {w}x{h}   {nm}")
    print("\nPick two with e.g.:  --cams 1,2")


# ------------ Per-camera recorder thread ------------
class CameraRecorder(threading.Thread):
    def __init__(self, index, label, cap, size, args, root_outdir, codec, ext,
                 logger, stop_event, email_notifier=None):
        super().__init__(name=label, daemon=True)
        self.index = index
        self.label = label
        self.cap = cap
        self.size = size                       # (w, h) actually delivered
        self.args = args
        folder_name = CAMERA_FOLDER_NAMES.get(index, label)
        self.outdir = root_outdir / f"{folder_name}_{args.basename}"
        self.codec = codec
        self.ext = ext
        self.logger = logger
        self.stop_event = stop_event
        self.record_event = threading.Event()
        self.email_notifier = email_notifier
        self._current_part_path = None
        self.preview_only = getattr(args, "preview_only", False)

        self._lock = threading.Lock()
        self._latest = None

        self.writer = None
        self.part_number = 0
        self.part_frames = 0
        self.part_dropped = 0
        self.total_frames = 0
        self.total_dropped = 0
        self.read_fail_streak = 0
        self.reopens = 0
        self.black_frames = 0
        self.warned_black = False
        self.rec_start = None
        self.next_frame_time = None
        self.part_start_dt = None
        self.fatal = None

        if not self.preview_only:
            safe_makedirs(self.outdir)

    # ---- preview handoff ----
    def latest_frame(self):
        with self._lock:
            return None if self._latest is None else self._latest

    def start_recording(self):
        self.record_event.set()

    # ---- internals ----
    def _open_part(self):
        timestamp = self.part_start_dt.strftime("%Y-%m-%d_%H-%M-%S")
        name = self.outdir / f"{timestamp}{self.ext}"
        self._current_part_path = name
        w = open_writer(name, self.args.fps, self.size, self.codec, self.logger)
        if w is None:
            self.fatal = f"could not open part file {name}"
            self.stop_event.set()
        return w

    def _close_part(self):
        if self.writer is not None:
            self.writer.release()
            part_end_dt = datetime.now()
            self.logger.info(
                f"[{self.label}] Part {self.part_number:04d} finished | "
                f"Frames:{self.part_frames} Dropped:{self.part_dropped} | "
                f"Start:{self.part_start_dt} End:{part_end_dt}")
            if self.email_notifier is not None:
                self._notify_part_finished(part_end_dt)
            self.writer = None

    def _notify_part_finished(self, part_end_dt):
        path = self._current_part_path
        try:
            size_mb = path.stat().st_size / (1024**2)
        except OSError:
            size_mb = 0.0
        subject = (f"[record_cam] {self.label} part {self.part_number:04d} finished "
                  f"({self.args.basename})")
        body = (
            f"Camera: {self.label} (index {self.index})\n"
            f"Basename: {self.args.basename}\n"
            f"Part: {self.part_number:04d}\n"
            f"File: {path}\n"
            f"Size: {size_mb:.1f} MB\n"
            f"Frames: {self.part_frames}\n"
            f"Dropped: {self.part_dropped}\n"
            f"Start: {self.part_start_dt}\n"
            f"End: {part_end_dt}\n"
        )
        self.email_notifier.enqueue(subject, body)

    def _begin(self, now):
        self.rec_start = now
        self.next_frame_time = now
        self.part_number = 1
        self.part_frames = 0
        self.part_dropped = 0
        self.part_start_dt = datetime.now()
        self.writer = self._open_part()

    def _roll(self, want_part):
        self._close_part()
        self.part_number = want_part
        self.part_frames = 0
        self.part_dropped = 0
        self.part_start_dt = datetime.now()
        self.writer = self._open_part()

    def _reopen(self):
        self.logger.warning(f"[{self.label}] Reopening camera index {self.index} "
                            f"after {self.read_fail_streak} failed reads.")
        try:
            self.cap.release()
        except Exception:
            pass
        time.sleep(1.0)
        cap, size = open_capture(self.index, self.args)
        if cap is None:
            self.logger.error(f"[{self.label}] Reopen failed.")
            return False
        if size != self.size:
            # Writer is locked to the original size; scale incoming frames instead.
            self.logger.warning(f"[{self.label}] Reopened at {size} but writer expects "
                                f"{self.size}; frames will be resized.")
        self.cap = cap
        self.reopens += 1
        self.read_fail_streak = 0
        self.logger.info(f"[{self.label}] Reopen succeeded (reopen #{self.reopens}).")
        return True

    def run(self):
        interval = 1.0 / self.args.fps
        # Accept frames that arrive slightly early. Without this, a camera whose native
        # rate equals the target rate (the Arducams run at exactly 10 fps) loses a frame
        # every time jitter puts one a millisecond ahead of schedule.
        tolerance = interval * 0.5
        split_seconds = self.args.split_min * 60.0
        try:
            while not self.stop_event.is_set():
                ok, frame = self.cap.read()
                now = time.time()

                if not ok or frame is None:
                    self.read_fail_streak += 1
                    if self.record_event.is_set():
                        self.total_dropped += 1
                        self.part_dropped += 1
                    if self.read_fail_streak in (1, 50, 500):
                        self.logger.warning(
                            f"[{self.label}] Read failure streak={self.read_fail_streak}")
                    if self.read_fail_streak >= self.args.reopen_after:
                        if not self._reopen():
                            time.sleep(2.0)
                    else:
                        time.sleep(0.01)
                    continue

                self.read_fail_streak = 0

                if frame.shape[1] != self.size[0] or frame.shape[0] != self.size[1]:
                    frame = cv2.resize(frame, self.size)

                with self._lock:
                    self._latest = frame

                if frame.mean() < 2.0:
                    self.black_frames += 1
                    if self.black_frames == 50 and not self.warned_black:
                        self.warned_black = True
                        print(f"[WARN] {self.label}: frames appear black. "
                              f"Check --exposure / --gain or the lens cap.")
                        self.logger.warning(f"[{self.label}] Black frames detected.")

                if not self.record_event.is_set():
                    continue

                if self.writer is None and self.rec_start is None:
                    self._begin(now)
                if self.writer is None:
                    break

                elapsed = now - self.rec_start
                want_part = int(elapsed // split_seconds) + 1
                if want_part > self.part_number:
                    self._roll(want_part)
                    if self.writer is None:
                        break

                if now >= self.next_frame_time - tolerance:
                    self.writer.write(frame)
                    self.total_frames += 1
                    self.part_frames += 1
                    self.next_frame_time += interval
                    # If the camera stalled, don't burst-write to "catch up".
                    if self.next_frame_time < now:
                        self.next_frame_time = now + interval
        except Exception as e:
            self.fatal = str(e)
            self.logger.exception(f"[{self.label}] Recorder thread crashed: {e}")
        finally:
            self._close_part()
            try:
                self.cap.release()
            except Exception:
                pass
            self.logger.info(f"[{self.label}] Stopped. Total frames:{self.total_frames} "
                             f"Dropped:{self.total_dropped} Reopens:{self.reopens}")


# ------------ Preview ------------
def compose_preview(recorders, tile_height=420, max_width=1800):
    tiles = []
    for r in recorders:
        f = r.latest_frame()
        if f is None:
            tile = np.zeros((tile_height, int(tile_height * 16 / 9), 3), np.uint8)
            cv2.putText(tile, f"{r.label}: no frame", (12, tile_height // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        else:
            scale = tile_height / f.shape[0]
            tile = cv2.resize(f, (max(1, int(f.shape[1] * scale)), tile_height))
            cv2.putText(tile, r.label, (10, 26), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 255, 0), 2)
        tiles.append(tile)
    if not tiles:
        return None
    combo = np.hstack(tiles)
    if combo.shape[1] > max_width:
        s = max_width / combo.shape[1]
        combo = cv2.resize(combo, (max_width, max(1, int(combo.shape[0] * s))))
    return combo


def banner(combo, text):
    cv2.putText(combo, text, (10, combo.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (255, 255, 255), 2)
    return combo


def run_preview_only(recorders, stop_event):
    """Live view with no recording, until 'q', the window is closed, or Ctrl-C."""
    cv2.namedWindow("Preview", cv2.WINDOW_NORMAL)
    print("[INFO] Preview-only mode: NOTHING is being recorded. "
          "Press 'q' in the window, close it, or Ctrl-C to quit.")
    shown = False
    try:
        while not stop_event.is_set():
            if all(not r.is_alive() for r in recorders):
                print("[ERROR] All camera threads have exited.")
                break
            combo = compose_preview(recorders)
            if combo is not None:
                cv2.imshow("Preview", banner(combo, "LIVE PREVIEW - not recording   [q] quit"))
                shown = True
            if (cv2.waitKey(30) & 0xFF) == ord('q'):
                break
            # Closing the window with its X button also quits.
            if shown and cv2.getWindowProperty("Preview", cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        stop_event.set()
        for r in recorders:
            r.join(timeout=10)
        cv2.destroyAllWindows()
        cv2.waitKey(1)
    print("[INFO] Preview closed.")


# ------------ Camera controls ------------
def apply_controls(cap, index, args, logger):
    try:
        if os.name != 'nt':
            dev = f"/dev/video{index}"

            def v4l2_set(ctrl, val):
                subprocess.run(["v4l2-ctl", "-d", dev, "--set-ctrl", f"{ctrl}={val}"],
                               check=False, stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL)
            if args.auto_exposure:
                v4l2_set("exposure_auto", 3)
            else:
                v4l2_set("exposure_auto", 1)
                v4l2_set("exposure_absolute", args.exposure_abs)
            v4l2_set("gain", args.gain)
            v4l2_set("brightness", args.brightness)
            v4l2_set("contrast", args.contrast)
            v4l2_set("backlight_compensation", 1)
            logger.info(f"[cam{index}] Applied v4l2 controls.")
        else:
            if args.auto_exposure:
                cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)
                logger.info(f"[cam{index}] Auto exposure requested.")
            else:
                # DSHOW: 1 = manual for most drivers (0.25 on some MSMF builds).
                cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)
                exposure_set = cap.set(cv2.CAP_PROP_EXPOSURE, args.exposure)
                if not exposure_set:
                    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)
                    logger.info(f"[cam{index}] Manual exposure rejected; using auto.")
                logger.info(f"[cam{index}] exposure_set={exposure_set}")
            cap.set(cv2.CAP_PROP_GAIN, args.gain)
        logger.info(f"[cam{index}] Reported: exposure={cap.get(cv2.CAP_PROP_EXPOSURE)}, "
                    f"gain={cap.get(cv2.CAP_PROP_GAIN)}, "
                    f"auto_exposure={cap.get(cv2.CAP_PROP_AUTO_EXPOSURE)}, "
                    f"fps={cap.get(cv2.CAP_PROP_FPS)}")
    except Exception as e:
        logger.warning(f"[cam{index}] Applying camera controls failed: {e}")


# ------------ Email notifications ------------
# Sends a plain-text email each time a part file finishes (one lands roughly every
# --split-min, default 30 min) from a background thread so a slow/stalled SMTP call
# never blocks frame capture. See the email setup notes in the module docstring above.
class EmailNotifier:
    def __init__(self, config_path, to_addr, logger):
        self.config_path = config_path
        self.to_addr = to_addr
        self.logger = logger
        self._cfg = None
        self.queue = queue.Queue()
        self.thread = threading.Thread(target=self._worker, name="EmailNotifier", daemon=True)
        self.thread.start()

    def enqueue(self, subject, body):
        self.queue.put((subject, body))

    def shutdown(self, timeout=60):
        self.logger.info("[Email] Waiting for pending emails to send...")
        joined = threading.Event()

        def _join():
            self.queue.join()
            joined.set()
        threading.Thread(target=_join, daemon=True).start()
        joined.wait(timeout)
        if not joined.is_set():
            self.logger.warning(f"[Email] {self.queue.qsize()} email(s) still pending "
                                f"after {timeout}s; exiting anyway.")

    # ---- internals ----
    def _load_config(self):
        with open(self.config_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        cfg.setdefault("from_addr", cfg["username"])
        cfg.setdefault("smtp_port", 587)
        self._cfg = cfg

    def _worker(self):
        while True:
            subject, body = self.queue.get()
            try:
                self._send_one(subject, body)
            except Exception as e:
                self.logger.error(f"[Email] Giving up on '{subject}': {e}")
            finally:
                self.queue.task_done()

    def _send_one(self, subject, body):
        if self._cfg is None:
            self._load_config()

        to_addr = self.to_addr or self._cfg.get("to_addr")
        if not to_addr:
            raise ValueError(f"no recipient: add \"to_addr\" to {self.config_path} "
                             f"or pass --email-to")

        msg = EmailMessage()
        msg["Subject"] = subject
        msg["From"] = self._cfg["from_addr"]
        msg["To"] = to_addr
        msg.set_content(body)

        delay = 5.0
        for attempt in range(1, 4):
            try:
                with smtplib.SMTP(self._cfg["smtp_host"], self._cfg["smtp_port"],
                                  timeout=30) as smtp:
                    smtp.starttls()
                    smtp.login(self._cfg["username"], self._cfg["password"])
                    smtp.send_message(msg)
                self.logger.info(f"[Email] Sent: {subject}")
                return
            except Exception as e:
                self.logger.warning(f"[Email] Attempt {attempt} failed for "
                                    f"'{subject}': {e}")
                if attempt == 3:
                    raise
                time.sleep(delay)
                delay = min(delay * 2, 60)


# ------------ Main ------------
def main():
    parser = argparse.ArgumentParser(description="Robust Windows dual USB camera recorder")
    parser.add_argument("--hours", type=float, default=HOURS)
    parser.add_argument("--fps", type=float, default=10.0)
    # The Arducam B0496 units on this PC expose exactly one mode: 1280x720 YUY2 @ 10 fps.
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--split-min", type=float, default=30.0)
    parser.add_argument("--preview-min", type=float, default=PREVIEW_MIN)
    parser.add_argument("--preview-only", action="store_true", default=PREVIEW_ONLY,
                        help="Only show the live camera view; record nothing, write no "
                             "files, send no email. Quit with 'q' or Ctrl-C.")

    parser.add_argument("--cams", type=str, default="auto",
                        help="Comma-separated OpenCV indices, e.g. '1,2'. 'auto' selects by name.")
    parser.add_argument("--num-cams", type=int, default=2,
                        help="How many cameras to use when auto-selecting.")
    parser.add_argument("--match-name", type=str, default=None,
                        help="Only auto-select cameras whose name contains this (e.g. 'arducam').")
    parser.add_argument("--exclude-name", type=str, default=DEFAULT_EXCLUDE,
                        help="Comma-separated substrings to skip when auto-selecting.")
    parser.add_argument("--list-cams", action="store_true",
                        help="List cameras and exit.")

    parser.add_argument("--outdir", type=str, default=fr"D:\recordings\{DEFAULT_BASENAME}")
    parser.add_argument("--basename", type=str, default=DEFAULT_BASENAME)
    parser.add_argument("--force", action="store_true",
                        help="Proceed even if the disk-space preflight fails.")
    parser.add_argument("--codec-order", type=str, default="mp4v,MJPG,avc1")
    parser.add_argument("--fourcc", type=str, default="auto",
                        help="Capture format to request: 'auto' (driver default, correct for "
                             "the YUY2-only Arducams) or a code such as MJPG.")

    parser.add_argument("--exposure", type=float, default=-4.0,
                        help="Windows DSHOW exposure (log scale, e.g. -8..-2).")
    parser.add_argument("--exposure-abs", type=int, default=5000,
                        help="Linux v4l2 exposure_absolute.")
    parser.add_argument("--gain", type=float, default=100)
    parser.add_argument("--brightness", type=int, default=64)
    parser.add_argument("--contrast", type=int, default=32)
    parser.add_argument("--auto-exposure", action="store_true",
                        help="Let the driver run auto exposure instead of manual.")

    parser.add_argument("--reopen-after", type=int, default=200,
                        help="Consecutive failed reads before reopening a camera.")
    parser.add_argument("--show", action="store_true",
                        help="Keep the preview window open during recording.")

    parser.add_argument("--no-email", action="store_true",
                        help="Disable the part-finished notification emails (on by default).")
    parser.add_argument("--email-config", type=str, default=DEFAULT_EMAIL_CONFIG,
                        help="Path to a JSON file with smtp_host, smtp_port, username, "
                             "password, and optionally from_addr.")
    parser.add_argument("--email-to", type=str, default=None,
                        help="Recipient for part-finished emails (default: \"to_addr\" "
                             "in the email config file).")

    args = parser.parse_args()

    if args.list_cams:
        do_list_cams(args)
        return

    outdir = Path(args.outdir)
    if args.preview_only:
        # No output folder or log file -- preview-only mode must not write anything.
        logger = logging.getLogger("record_cam")
        logger.handlers.clear()
        logger.addHandler(logging.NullHandler())
        logger.propagate = False
    else:
        safe_makedirs(outdir)
        logger = setup_logger(outdir, args.basename)
        logger.info(f"Args: {vars(args)}")

    # ---- Email notification setup ----
    # On by default so hitting VS Code's Run button (no CLI args) just works. A missing/
    # broken config only disables email for this run -- it never blocks the recording,
    # since email is a nice-to-have and the camera capture is the point of the script.
    email_notifier = None
    if args.preview_only:
        pass
    elif args.no_email:
        logger.info("Email notifications disabled (--no-email).")
    elif not args.email_config or not Path(args.email_config).exists():
        print(f"[WARN] Email config not found ({args.email_config}); "
              f"continuing without email notifications.")
        logger.warning(f"Email config not found: {args.email_config}; email disabled.")
    else:
        email_notifier = EmailNotifier(args.email_config, args.email_to, logger)
        print(f"[INFO] Email notifications enabled -> "
              f"{args.email_to or 'to_addr in ' + args.email_config} "
              f"(sent as each part finishes, every --split-min={args.split_min} min).")
        logger.info(f"Email notifications enabled: config={args.email_config} "
                    f"to={args.email_to}")

    prevent_sleep()
    atexit.register(allow_sleep)
    logger.info("Sleep/display idle timers suppressed for this process.")

    # ---- Skip avc1 on Windows when the OpenH264 DLL is missing ----
    if os.name == 'nt':
        dll = Path(sys.executable).parent / "openh264-1.8.0-win64.dll"
        original = [c.strip() for c in args.codec_order.split(",") if c.strip()]
        if "avc1" in original and not dll.exists():
            filtered = [c for c in original if c != "avc1"]
            if filtered:
                args.codec_order = ",".join(filtered)
                print(f"[INFO] {dll.name} not found; skipping avc1. "
                      f"Using codec-order={args.codec_order}")
            else:
                print(f"[WARN] Only avc1 requested but {dll.name} is missing. "
                      f"Use --codec-order mp4v,MJPG or install the DLL.")
                sys.exit(3)

    # ---- Resolve and open cameras ----
    selection = resolve_cameras(args, logger)
    if not selection:
        print("Error: no cameras could be opened. Run --list-cams to inspect.")
        logger.error("No cameras resolved.")
        sys.exit(1)

    opened = []
    for index, label in selection:
        cap, size = open_capture(index, args)
        if cap is None:
            print(f"Error: could not open camera index {index} ({label}).")
            logger.error(f"Could not open camera index {index}.")
            for c, _, _, _ in opened:
                c.release()
            sys.exit(1)
        if size != (args.width, args.height):
            print(f"[WARN] {label}: requested {args.width}x{args.height} but camera "
                  f"delivered {size[0]}x{size[1]}; recording at the delivered size.")
            logger.warning(f"[{label}] Size fallback to {size}.")
        apply_controls(cap, index, args, logger)
        opened.append((cap, index, label, size))
        print(f"[INFO] Opened [{index}] {label} at {size[0]}x{size[1]}")

    # ---- Preview-only: live view, no codec probe / disk check / recording ----
    if args.preview_only:
        stop_event = threading.Event()
        recorders = []
        for cap, index, label, size in opened:
            r = CameraRecorder(index, label, cap, size, args, outdir, None, None,
                               logger, stop_event)
            r.start()
            recorders.append(r)
        signal.signal(signal.SIGINT, lambda _s, _f: stop_event.set())
        run_preview_only(recorders, stop_event)
        return

    # ---- Choose a codec (probe once with a throwaway file) ----
    codec_plan = pick_codec_and_ext(
        [c.strip() for c in args.codec_order.split(",") if c.strip()])
    probe_size = opened[0][3]
    chosen_codec, ext = None, ".mp4"
    for c, e in codec_plan:
        test_name = create_part_filename(outdir, f"{args.basename}_probe", 0, e)
        w = open_writer(test_name, args.fps, probe_size, c, logger)
        if w:
            w.release()
            try:
                os.remove(test_name)
            except OSError:
                pass
            chosen_codec, ext = c, e
            break
    if not chosen_codec:
        print("Error: No supported codec. Try --codec-order mp4v,MJPG or install ffmpeg/DLL.")
        logger.error("No codec opened.")
        for cap, _, _, _ in opened:
            cap.release()
        sys.exit(1)
    print(f"[INFO] Codec: {chosen_codec} ({ext})")
    logger.info(f"Chosen codec {chosen_codec}{ext}")

    # ---- Disk-space preflight (scaled by camera count) ----
    need_gb = sum(
        estimate_storage_gb(args.hours, args.fps, s[0], s[1], chosen_codec)
        for _, _, _, s in opened)
    free_gb = human_gb(shutil.disk_usage(str(outdir)).free)
    print(f"[INFO] Estimated need: {need_gb:.1f} GB for {len(opened)} camera(s) "
          f"over {args.hours} h | Free on {outdir.drive or outdir}: {free_gb:.1f} GB")
    logger.info(f"Preflight: need={need_gb:.1f} GB free={free_gb:.1f} GB")
    if need_gb > free_gb:
        msg = (f"Not enough disk space: need ~{need_gb:.1f} GB, free {free_gb:.1f} GB. "
               f"Reduce --hours/--fps or use --force.")
        logger.error(msg)
        if not args.force:
            print(f"Error: {msg}")
            for cap, _, _, _ in opened:
                cap.release()
            sys.exit(2)
        print(f"[WARN] {msg} Continuing because --force was given.")

    # ---- Start recorder threads (streaming, not yet writing) ----
    stop_event = threading.Event()
    recorders = []
    for cap, index, label, size in opened:
        r = CameraRecorder(index, label, cap, size, args, outdir, chosen_codec, ext,
                           logger, stop_event, email_notifier)
        r.start()
        recorders.append(r)

    def _sigint(_sig, _frm):
        print("\n[INFO] Stop requested (Ctrl-C).")
        stop_event.set()
    signal.signal(signal.SIGINT, _sigint)

    # ---- Preview phase ----
    cv2.namedWindow("Preview", cv2.WINDOW_NORMAL)
    logger.info("Preview started.")
    early = False

    preview_end = time.time() + args.preview_min * 60.0
    print(f"[INFO] Preview for {args.preview_min} min (press 'q' to start recording now).")
    while time.time() < preview_end and not stop_event.is_set():
        combo = compose_preview(recorders)
        if combo is not None:
            cv2.imshow("Preview", banner(
                combo, f"preview {int(preview_end - time.time())}s   [q] record now"))
        if (cv2.waitKey(1) & 0xFF) == ord('q'):
            print("[INFO] Preview ended by user.")
            logger.info("Preview ended by user.")
            early = True
            break

    if not args.show:
        cv2.destroyAllWindows()
        cv2.waitKey(1)
    logger.info(f"Preview ended (early={early}); transitioning to recording.")

    if stop_event.is_set():
        for r in recorders:
            r.join(timeout=10)
        print("Aborted before recording started.")
        return

    # ---- Recording ----
    start_time = time.time()
    for r in recorders:
        r.start_recording()
    print(f"[INFO] Recording {len(recorders)} camera(s) -> {outdir}  (Ctrl-C to stop)")
    logger.info(f"Recording started with codec {chosen_codec} on "
                f"{[r.label for r in recorders]}")

    last_report = 0.0
    try:
        while (time.time() - start_time) < (args.hours * 3600.0):
            if stop_event.is_set():
                break
            if all(not r.is_alive() for r in recorders):
                print("[ERROR] All recorder threads have exited.")
                logger.error("All recorder threads exited.")
                break

            if args.show:
                combo = compose_preview(recorders)
                if combo is not None:
                    el = int(time.time() - start_time)
                    cv2.imshow("Preview", banner(combo, f"REC {el}s   [q] stop"))
                if (cv2.waitKey(1) & 0xFF) == ord('q'):
                    print("[INFO] Stop requested from preview window.")
                    break
            else:
                time.sleep(0.5)

            now = time.time()
            if now - last_report >= 60.0:
                last_report = now
                el = now - start_time
                parts = "  ".join(
                    f"{r.label}: {r.total_frames}f/{r.total_dropped}d/part{r.part_number}"
                    for r in recorders)
                print(f"[{timedelta(seconds=int(el))}] {parts}")
                logger.info(f"Status @{int(el)}s | {parts}")
    finally:
        stop_event.set()
        for r in recorders:
            r.join(timeout=30)
        cv2.destroyAllWindows()
        cv2.waitKey(1)

        print(f"\nDone. Files saved under {outdir}")
        for r in recorders:
            print(f"  {r.label}: {r.total_frames} frames, {r.total_dropped} dropped, "
                  f"{r.part_number} part(s), {r.reopens} reopen(s)"
                  + (f"  [FATAL: {r.fatal}]" if r.fatal else ""))
            logger.info(f"Final [{r.label}] frames={r.total_frames} "
                        f"dropped={r.total_dropped} parts={r.part_number} "
                        f"reopens={r.reopens} fatal={r.fatal}")

        if email_notifier is not None:
            email_notifier.shutdown()

        logger.info("Recording finished.")
        append_script_source(logger)


if __name__ == "__main__":
    main()
