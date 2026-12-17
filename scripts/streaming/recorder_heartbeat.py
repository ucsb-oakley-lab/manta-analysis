#!/usr/bin/env python3
"""Write a heartbeat for the recording Mac to the NAS.

Runs from cron on eemb-micro-room every 5 minutes, all day:

    */5 * * * * /usr/local/Caskroom/miniforge/base/envs/walle/bin/python /Users/oakley/recorder-heartbeat/recorder_heartbeat.py >> /Users/oakley/Library/Logs/recorder_heartbeat.log 2>&1

The script lives outside ~/Documents, and /usr/sbin/cron has Full Disk Access
(System Settings > Privacy & Security), because macOS otherwise blocks cron jobs
from ~/Documents and from network volumes such as the NAS. Commands are called
by full path because cron's PATH leaves out /usr/sbin.

Each run replaces aquarium/heartbeat/<host>.json on the NAS with the time and a
snapshot of the recorder: whether camIP12h.py and ffmpeg are running, whether the
camera answers, the newest clip, and free disk space. On monocle,
tank-bioluminescence-scan/recording_watch.py alerts when the file goes stale, so
a heartbeat that cannot be written (Mac down, asleep, off the network, or NAS
unmounted) shows up as an alert. The script never mounts the NAS or touches the
recording; it only reads and reports. Standard library only, and it must run on
the Mac's walle environment, which is Python 3.6.
"""
import json
import os
import socket
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

MOUNT_POINT = Path("/Volumes/oakley_lab")
RECORDING_ROOT = MOUNT_POINT / "aquarium" / "2026Pan"
HEARTBEAT_DIR = MOUNT_POINT / "aquarium" / "heartbeat"
CAMERA = ("10.1.4.207", 554)
VIDEO_SUFFIXES = {".mp4", ".mkv", ".mov", ".ts"}


def log(message):
    stamp = datetime.now().astimezone().isoformat(timespec="seconds")
    print(f"{stamp} {message}", flush=True)


def command_output(*command):
    """Run a command and return its stdout (Python 3.6 on the Mac: no capture_output)."""
    return subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                          universal_newlines=True, timeout=10)


def running(*pgrep_args):
    try:
        result = command_output("/usr/bin/pgrep", *pgrep_args)
    except (OSError, subprocess.SubprocessError):
        return None
    return result.returncode == 0


def camera_reachable():
    try:
        with socket.create_connection(CAMERA, timeout=3):
            return True
    except OSError:
        return False


def boot_time():
    try:
        out = command_output("/usr/sbin/sysctl", "-n", "kern.boottime").stdout
        # "{ sec = 1765900000, usec = 0 } Tue Dec 16 ..."
        return int(out.split("sec =")[1].split(",")[0])
    except (OSError, subprocess.SubprocessError, IndexError, ValueError):
        return None


def power_source():
    try:
        out = command_output("/usr/bin/pmset", "-g", "batt").stdout
        return out.splitlines()[0].split("'")[1]  # "Now drawing from 'AC Power'"
    except (OSError, subprocess.SubprocessError, IndexError):
        return None


def newest_clip():
    try:
        nights = sorted(p for p in RECORDING_ROOT.iterdir() if p.is_dir() and p.name.isdigit())
        if not nights:
            return None
        clips = [p for p in nights[-1].iterdir() if p.suffix.lower() in VIDEO_SUFFIXES]
        if not clips:
            return {"folder": nights[-1].name, "name": None}
        clip = max(clips, key=lambda p: p.stat().st_mtime)
        stat = clip.stat()
        return {"folder": nights[-1].name, "name": clip.name, "bytes": stat.st_size, "mtime": int(stat.st_mtime)}
    except OSError as error:
        return {"error": str(error)}


def main():
    if not os.path.ismount(MOUNT_POINT):
        log(f"NAS is not mounted at {MOUNT_POINT}; no heartbeat written.")
        sys.exit(1)

    now = time.time()
    usage = os.statvfs("/")
    beat = {
        "host": socket.gethostname().split(".")[0],
        "time": int(now),
        "time_local": datetime.fromtimestamp(now).astimezone().isoformat(timespec="seconds"),
        "boot_time": boot_time(),
        "recorder_running": running("-f", "camIP12h.py"),
        "ffmpeg_running": running("-x", "ffmpeg"),
        "camera_reachable": camera_reachable(),
        "newest_clip": newest_clip(),
        "disk_free_gb": round(usage.f_bavail * usage.f_frsize / 1e9, 1),
        "power_source": power_source(),
    }

    HEARTBEAT_DIR.mkdir(parents=True, exist_ok=True)
    target = HEARTBEAT_DIR / f"{beat['host']}.json"
    temporary = target.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(beat, indent=1) + "\n")
    os.replace(temporary, target)


if __name__ == "__main__":
    main()
