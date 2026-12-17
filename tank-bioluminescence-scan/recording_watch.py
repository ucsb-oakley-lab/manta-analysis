#!/usr/bin/env python3
"""Watch the overnight recorder (the Mac eemb-micro-room) from monocle.

The Mac writes a heartbeat to the NAS every 5 minutes
(scripts/streaming/recorder_heartbeat.py). This script reads it and the video
folders, and sends Slack messages through the manta report bot (the same token
and DM as daily_report.py, from ~/.config/manta-analysis/report.env):

    recording_watch.py heartbeat    every 5 min: one alert when the heartbeat is
                                    more than 15 min old, one all-clear when it
                                    comes back
    recording_watch.py started      at 18:00: always one message, "recording started"
                                    or an alert, so silence means monocle (or Slack)
                                    is down
    recording_watch.py first-clip   at 19:00: alert if tonight's first clip didn't
                                    finish or the recording has stopped
    recording_watch.py summary      print the recording summary for a night
                                    (daily_report.py adds it to the morning report)

Add --dry-run to print messages instead of sending them. Cron on monocle:

    */5 * * * * $HOME/miniconda3/envs/manta/bin/python $HOME/github/manta-analysis/tank-bioluminescence-scan/recording_watch.py heartbeat >> $HOME/.local/state/manta-analysis/recording_watch/watch.log 2>&1
    0 18 * * *  $HOME/miniconda3/envs/manta/bin/python $HOME/github/manta-analysis/tank-bioluminescence-scan/recording_watch.py started >> $HOME/.local/state/manta-analysis/recording_watch/watch.log 2>&1
    0 19 * * *  $HOME/miniconda3/envs/manta/bin/python $HOME/github/manta-analysis/tank-bioluminescence-scan/recording_watch.py first-clip >> $HOME/.local/state/manta-analysis/recording_watch/watch.log 2>&1

Standard library only, so alerts keep working if the analysis environment breaks.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import socket
import statistics
import sys
import time
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

MAC_HOST = "eemb-micro-room.eemb.ucsb.edu"
NAS = Path.home() / "labdata"
HEARTBEAT = NAS / "aquarium" / "heartbeat" / "eemb-micro-room.json"
VIDEO_ROOT = NAS / "aquarium" / "2026Pan"
CONFIG = Path.home() / ".config" / "manta-analysis" / "report.env"
STATE = Path.home() / ".local" / "state" / "manta-analysis" / "recording_watch" / "state.json"

STALE_MIN = 15            # alert when the heartbeat is older than this
RECORDING_START = (17, 55)  # local time the Mac's cron starts the recorder
FRESH_CLIP_MIN = 10       # during recording, the newest clip must have changed this recently
MIN_FIRST_CLIP_BYTES = 100_000_000  # a finished 30-min clip is about 1 GB
GAP_SEC = 120             # space between one clip's end and the next one's start counted as a gap
VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".mts", ".wmv", ".m4v", ".ts"}
CLIP_NAME = re.compile(r"^(\d{8}T\d{6}Z)_([0-9a-f]+)_(\d+)")  # 20261216T015509Z_6a91a514_001.mp4: start, run, attempt


def log(message: str) -> None:
    print(f"{datetime.now().isoformat(timespec='seconds')} {message}", flush=True)


def hhmm(epoch: float) -> str:
    return datetime.fromtimestamp(epoch).strftime("%H:%M")


def duration(seconds: float) -> str:
    minutes = round(seconds / 60)
    return f"{minutes // 60}h{minutes % 60:02d}m" if minutes >= 60 else f"{minutes} min"


# --- Slack ------------------------------------------------------------------

def read_config() -> dict[str, str]:
    settings = {}
    if CONFIG.is_file():
        for line in CONFIG.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                settings[key.strip()] = value.strip().strip("'\"")
    return {**settings, **{k: v for k, v in os.environ.items() if k.startswith("SLACK_")}}


def slack_call(token: str, method: str, **fields) -> dict:
    request = urllib.request.Request(
        f"https://slack.com/api/{method}",
        data=json.dumps(fields).encode(),
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json; charset=utf-8"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        reply = json.load(response)
    if not reply.get("ok"):
        raise RuntimeError(f"Slack {method} failed: {reply.get('error')}")
    return reply


def send(text: str, dry_run: bool) -> None:
    if dry_run:
        print("--- would send ---\n" + text)
        return
    settings = read_config()
    token, channel = settings.get("SLACK_BOT_TOKEN"), settings.get("SLACK_CHANNEL")
    if not (token and channel):
        sys.exit(f"No Slack settings: set SLACK_BOT_TOKEN and SLACK_CHANNEL in {CONFIG}.")
    if channel.startswith(("U", "W")):  # a member ID: send as a direct message
        channel = slack_call(token, "conversations.open", users=channel)["channel"]["id"]
    slack_call(token, "chat.postMessage", channel=channel, text=text, unfurl_links=False)
    log(f"sent: {text.splitlines()[0]}")


# --- state between runs -----------------------------------------------------

def load_state() -> dict:
    try:
        return json.loads(STATE.read_text())
    except (OSError, ValueError):
        return {}


def save_state(state: dict) -> None:
    STATE.parent.mkdir(parents=True, exist_ok=True)
    temporary = STATE.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, indent=1) + "\n")
    os.replace(temporary, STATE)


# --- heartbeat --------------------------------------------------------------

def read_heartbeat() -> dict | None:
    try:
        return json.loads(HEARTBEAT.read_text())
    except (OSError, ValueError):
        return None


def mac_answers() -> bool:
    try:
        with socket.create_connection((MAC_HOST, 22), timeout=5):
            return True
    except OSError:
        return False


def describe(beat: dict | None) -> list[str]:
    """Bullet lines about the recorder from its last heartbeat."""
    if not beat:
        return []
    yes_no = {True: "yes", False: "no", None: "unknown"}
    lines = [f"• recorder running: {yes_no[beat.get('recorder_running')]}, "
             f"ffmpeg: {yes_no[beat.get('ffmpeg_running')]}, "
             f"camera answers: {yes_no[beat.get('camera_reachable')]}"]
    clip = beat.get("newest_clip") or {}
    if clip.get("name"):
        lines.append(f"• newest clip: {clip['folder']}/{clip['name']}, last written {hhmm(clip['mtime'])}")
    if beat.get("power_source"):
        lines.append(f"• power: {beat['power_source']}; disk free {beat.get('disk_free_gb')} GB")
    return lines


def check_heartbeat(dry_run: bool) -> None:
    state = load_state()
    now = time.time()

    if not os.path.ismount(NAS):
        if not state.get("monocle_nas_down"):
            send(f":warning: monocle can't see the NAS at `{NAS}`, so it can't check the recorder heartbeat. "
                 "Remount it on monocle.", dry_run)
            state["monocle_nas_down"] = now
            save_state(state)
        return
    if state.pop("monocle_nas_down", None):
        log("NAS visible again on monocle")
        save_state(state)

    beat = read_heartbeat()
    age = now - beat["time"] if beat else None
    stale = age is None or age > STALE_MIN * 60
    alerted = state.get("heartbeat_alert")

    if stale and not alerted:
        if beat:
            first = f":rotating_light: Recording Mac: no heartbeat for {duration(age)} (last at {hhmm(beat['time'])})."
        else:
            first = f":rotating_light: Recording Mac: no heartbeat file at `{HEARTBEAT}`."
        if mac_answers():
            cause = ("The Mac answers on the network, so it is on: most likely the NAS is unmounted on the Mac "
                     "(the recorder can't save either) or its cron isn't running.")
        else:
            cause = "The Mac doesn't answer on the network: it may be off, crashed, asleep, or off the network."
        lines = [first, cause]
        if beat:
            lines += ["Last heartbeat said:", *describe(beat)]
        send("\n".join(lines), dry_run)
        state["heartbeat_alert"] = {"sent": now, "last_beat": beat["time"] if beat else None,
                                    "boot_time": beat.get("boot_time") if beat else None}
        if not dry_run:
            save_state(state)
    elif not stale and alerted:
        lines = [f":white_check_mark: Recording Mac heartbeat is back ({hhmm(beat['time'])})."]
        if alerted.get("last_beat"):
            lines[0] = lines[0][:-1] + f"; none from {hhmm(alerted['last_beat'])} to {hhmm(beat['time'])}."
        if beat.get("boot_time") and alerted.get("boot_time") and beat["boot_time"] != alerted["boot_time"]:
            lines.append(f"The Mac restarted at {hhmm(beat['boot_time'])}.")
        lines += describe(beat)
        send("\n".join(lines), dry_run)
        del state["heartbeat_alert"]
        if not dry_run:
            save_state(state)


# --- clips ------------------------------------------------------------------

def list_clips(folder: Path) -> list[dict]:
    """Clips in a night folder, sorted by start time; start is None if the name doesn't parse."""
    clips = []
    for path in folder.iterdir():
        if path.suffix.lower() not in VIDEO_SUFFIXES:
            continue
        stat = path.stat()
        match = CLIP_NAME.match(path.name)
        start = (datetime.strptime(match.group(1), "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc).timestamp()
                 if match else None)
        clips.append({"name": path.name, "start": start, "end": stat.st_mtime, "bytes": stat.st_size,
                      "run": (match.group(2), match.group(3)) if match else None})
    return sorted(clips, key=lambda c: (c["start"] or c["end"], c["name"]))


def check_tonight(dry_run: bool, started: bool) -> None:
    """Check tonight's clips.

    started=True (18:00): always send a message, so silence means monocle or Slack is down.
    started=False (19:00): alert only if the first clip didn't finish or the recording stopped.
    """
    today = date.today()
    folder = VIDEO_ROOT / today.strftime("%Y%m%d")
    start = datetime.combine(today, datetime.min.time()).replace(hour=RECORDING_START[0],
                                                                 minute=RECORDING_START[1]).timestamp()
    now = time.time()
    problems = []
    clips = []

    if not os.path.ismount(NAS):
        problems.append(f"monocle can't see the NAS at `{NAS}`, so it can't check the clips.")
    elif not folder.is_dir():
        problems.append(f"There is no folder for tonight (`{folder.relative_to(NAS)}`): the recorder didn't start.")
    else:
        clips = [c for c in list_clips(folder) if (c["start"] or c["end"]) >= start - 600]
        if not clips:
            problems.append(f"Tonight's folder `{folder.relative_to(NAS)}` has no clips.")
        else:
            first, newest = clips[0], max(clips, key=lambda c: c["end"])
            if not started and len(clips) == 1 and first["bytes"] < MIN_FIRST_CLIP_BYTES:
                problems.append(f"Only one clip so far ({first['name']}, {first['bytes'] / 1e6:.0f} MB).")
            if now - newest["end"] > FRESH_CLIP_MIN * 60:
                problems.append(f"No clip has been written since {hhmm(newest['end'])}: the recording has stopped.")

    beat = read_heartbeat()
    if problems:
        when = "18:00" if started else "19:00"
        lines = [f":rotating_light: Tonight's recording check ({when}) failed.", *problems]
        if beat:
            lines += [f"Recorder heartbeat at {hhmm(beat['time'])}:", *describe(beat)]
        send("\n".join(lines), dry_run)
    elif started:
        first = clips[0]
        line = (f":movie_camera: Recording started at {hhmm(first['start'] or first['end'])}: "
                f"{first['bytes'] / 1e6:.0f} MB so far")
        if beat and beat.get("camera_reachable") is not None:
            line += f"; Mac heartbeat {hhmm(beat['time'])}, camera {'answers' if beat['camera_reachable'] else 'NOT answering'}"
        send(line + ".", dry_run)
    else:
        log(f"first-clip OK: {len(clips)} clip(s) in {folder.name}, newest written {hhmm(newest['end'])}")


def recording_summary(night: str, video_root: Path = VIDEO_ROOT) -> str:
    """One line on how the night's recording went, for the morning report."""
    folder = video_root / night
    if not folder.is_dir():
        return f":warning: Recording: no folder `{night}`."
    clips = list_clips(folder)
    if not clips:
        return f":warning: Recording: folder `{night}` has no clips."

    timed = [c for c in clips if c["start"] is not None]
    total_gb = sum(c["bytes"] for c in clips) / 1e9
    parts = [f"{len(clips)} clips"]
    issues = []
    if timed:
        recorded = sum(max(0.0, c["end"] - c["start"]) for c in timed)
        parts.append(f"{hhmm(timed[0]['start'])}–{hhmm(max(c['end'] for c in timed))} "
                     f"({duration(recorded)} recorded)")
        gaps = [(a["end"], b["start"]) for a, b in zip(timed, timed[1:]) if b["start"] - a["end"] > GAP_SEC]
        if gaps:
            issues.append("gaps " + ", ".join(f"{hhmm(a)}–{hhmm(b)} ({duration(b - a)})" for a, b in gaps))
        # A new run ID (camIP12h restarted) or attempt number (ffmpeg restarted) starts a new segment.
        restarts = [b for a, b in zip(timed, timed[1:]) if b["run"] != a["run"]]
        if restarts:
            issues.append("recording restarted at " + ", ".join(hhmm(c["start"]) for c in restarts))
    parts.append(f"{total_gb:.1f} GB")
    typical = statistics.median(c["bytes"] for c in clips)
    # The last clip of a segment is cut short by the restart or the end of the night.
    segment_ends = {id(a) for a, b in zip(clips, clips[1:]) if a["run"] != b["run"]} | {id(clips[-1])}
    small = [c for c in clips if c["bytes"] < typical / 2 and id(c) not in segment_ends]
    if small:
        issues.append(f"{len(small)} clip(s) under half the usual size")
    if len(timed) < len(clips):
        issues.append(f"{len(clips) - len(timed)} clip name(s) not in the usual format")

    mark = ":warning:" if issues else ":movie_camera:"
    return f"{mark} Recording: {', '.join(parts)}; " + ("; ".join(issues) if issues else "no gaps") + "."


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["heartbeat", "started", "first-clip", "summary"])
    parser.add_argument("--night", default=(date.today() - timedelta(days=1)).strftime("%Y%m%d"),
                        help="night folder for summary, YYYYMMDD (default: yesterday)")
    parser.add_argument("--dry-run", action="store_true", help="print messages instead of sending them")
    args = parser.parse_args()

    if args.command == "heartbeat":
        check_heartbeat(args.dry_run)
    elif args.command in ("started", "first-clip"):
        check_tonight(args.dry_run, started=args.command == "started")
    else:
        print(recording_summary(args.night))


if __name__ == "__main__":
    main()
