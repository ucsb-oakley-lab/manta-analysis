"""Send the morning report for one night by Slack (or email).

Run by daily_run.sh after the notebook. The report starts with a line on how
the recording went (recording_watch.py), then lists the night's spots flagged as
possible new artifacts, with thumbnails and ready-to-paste entries. If no spot is
flagged, it sends the night's blob-over-time plot instead (blob_timeline.py, the
same plot as the notebook's, with moonrise, moonset and the moon's phase).
If the notebook run failed, it sends the end of the run log.

Delivery settings are read from the environment, normally from
~/.config/manta-analysis/report.env (kept out of Git):

    SLACK_BOT_TOKEN=xoxb-...   bot token with chat:write, files:write, im:write
    SLACK_CHANNEL=U0123ABCD    your Slack member ID (for a DM) or a channel ID

or, for email instead:

    SMTP_HOST, SMTP_PORT (default 465), SMTP_USER, SMTP_PASSWORD, REPORT_EMAIL

Try it without sending anything:

    python daily_report.py --night 20261212 --dry-run /tmp/report
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import os
import smtplib
import sys
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import date, timedelta
from email.message import EmailMessage
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import pandas as pd  # noqa: E402

ANALYSIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ANALYSIS_DIR))
from blob_timeline import plot_night_timeline, timestamped_detections  # noqa: E402
from nightly_bioluminescence import default_nas_output_dir, nas_mountpoint  # noqa: E402
from pulse_detail import suggested_artifact_entry  # noqa: E402
from sand_line import NEAR_SURFACE_PX, ZONES, line_y_at, zone_for_height  # noqa: E402
from recording_watch import recording_summary  # noqa: E402

VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".mts", ".wmv", ".m4v", ".ts"}
CANDIDATE_CLASSES = ("bottom_bioluminescence", "uncertain")


@dataclass
class Report:
    title: str
    lines: list[str] = field(default_factory=list)
    attachments: list[Path] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join([f"*{self.title}*", *self.lines])


def open_hotspots(pulse_dir: Path) -> pd.DataFrame:
    frames = [
        pd.read_csv(path, dtype=str).fillna("")
        for path in sorted(pulse_dir.glob("*_hotspots.csv"))
    ]
    spots = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["night", "reviewed_as"])
    return spots[spots["reviewed_as"].eq("")]


def entry_json(name: str, entry: dict) -> str:
    """A one-entry JSON object with one field per line, ready to paste."""
    fields = ",\n".join(f"    {json.dumps(key)}: {json.dumps(value)}" for key, value in entry.items())
    return f"{json.dumps(name)}: {{\n{fields}\n}}"


def hotspot_lines(spot: pd.Series) -> list[str]:
    reviewed = entry_json(f"reviewed_{spot['hotspot_id']}", {
        "nights": [spot["night"]],
        "roi": [int(spot["x0"]), int(spot["y0"]), int(spot["x1"]), int(spot["y1"])],
        "note": "Checked by eye: not an artifact because ...",
    })
    artifact = entry_json(f"new_artifact_{spot['night']}", suggested_artifact_entry(spot))
    return [
        f"• *{spot['hotspot_id']}*: x {spot['x0']}-{spot['x1']}, y {spot['y0']}-{spot['y1']}, "
        f"lit {spot['lit_sec']} s in {spot['videos']} video(s), "
        f"{spot['first_time'][:19]} to {spot['last_time'][:19]}; "
        f"{spot['candidate_rows']} candidate rows not measured",
        "If it is an artifact, add to `artifacts.json`:",
        f"```{artifact}```",
        "If it is not, add to `reviewed_hotspots.json`:",
        f"```{reviewed}```",
    ]


# Names shown in the report; the classifier's own names are unchanged for now.
REPORT_CLASS_NAMES = {"bottom_bioluminescence": "bioluminescence"}
# Bioluminescence events are split by pulse_kind from pulse_detail.py.
PULSE_KIND_ROWS = (("pulse", "  pulses"), ("steady_glow", "  steady glows"), ("no_pulse", "  no clear pulse"))


def night_counts(output_dir: Path, night: str) -> str:
    """A table of the night's detections by classification and place, the same size however busy the night.

    A flash is sampled in many frames, and classify_bioluminescence groups the frames
    of one flash into an event (event_id), so events are counted, each under the
    classification most of its frames have. Duration is an event's span from its
    first to its last sampled frame, so a flash seen in one frame counts as 0 s.
    Each event is placed on the sand, near the surface or in the water from the
    middle of its boxes and that night's sand line (sand_line.py), as in the
    notebook's sand-versus-water cells. Bioluminescence events are also split by
    pulse kind (pulse_detail.py: a pulse, a steady glow, or no clear pulse in the
    brightness trace). Frames with no event (reflection suspects are not grouped)
    are counted as frames only.
    """
    classified = output_dir / f"{night}_hits_classified.csv"
    if not classified.exists():
        return "No classified detections file for this night."
    df = pd.read_csv(classified, usecols=["classification", "event_id", "event_first_sec", "event_last_sec",
                                          "pulse_kind", "bbox_x", "bbox_y", "bbox_width", "bbox_height"],
                     dtype={"event_id": str})
    if df.empty:
        return "No detections."
    df["center_x"] = df["bbox_x"] + df["bbox_width"] / 2
    df["center_y"] = df["bbox_y"] + df["bbox_height"] / 2
    events = df.dropna(subset=["event_id"]).groupby("event_id").agg(
        classification=("classification", lambda s: s.mode().iloc[0]),
        kind=("pulse_kind", lambda s: s.mode().iloc[0] if s.notna().any() else "no_pulse"),
        frames=("classification", "size"),
        first=("event_first_sec", "min"),
        last=("event_last_sec", "max"),
        x=("center_x", "median"),
        y=("center_y", "median"),
    )
    events["duration"] = events["last"] - events["first"]
    line_path = output_dir / "sand_line" / f"{night}_sand_line.csv"
    if line_path.exists():
        height = line_y_at(pd.read_csv(line_path), events["x"]) - events["y"].to_numpy(float)
        events["zone"] = zone_for_height(height)
    else:
        events["zone"] = ""

    frames = df["classification"].value_counts()
    classes = [*CANDIDATE_CLASSES, *sorted(set(frames.index) - set(CANDIDATE_CLASSES))]
    def row(label: str, group: pd.DataFrame, frame_count: int) -> str:
        if group.empty:
            return f"{label:<22}{'–':>7}{frame_count:>8}{'–':>6}{'–':>6}{'–':>7}  –"
        zones = group["zone"].value_counts()
        places = "".join(f"{int(zones.get(zone, 0)) if line_path.exists() else '–':>{width}}"
                         for zone, width in zip(ZONES, (6, 6, 7)))
        stats = f"{group['duration'].min():.1f} / {group['duration'].mean():.1f} / {group['duration'].max():.1f}"
        return f"{label:<22}{len(group):>7}{frame_count:>8}{places}  {stats}"

    rows = [f"{'classification':<22}{'events':>7}{'frames':>8}{'sand':>6}{'near':>6}{'water':>7}"
            "  duration s (min / mean / max)"]
    for name in classes:
        group = events[events["classification"].eq(name)]
        rows.append(row(REPORT_CLASS_NAMES.get(name, name), group, int(frames.get(name, 0))))
        if name == "bottom_bioluminescence":
            for kind, label in PULSE_KIND_ROWS:
                part = group[group["kind"].eq(kind)]
                rows.append(row(label, part, int(part["frames"].sum())))
    note = ("near = up to "
            f"{NEAR_SURFACE_PX} px above the sand line" if line_path.exists() else "no sand line for this night")
    return f"Detections by classification ({note}):\n```" + "\n".join(rows) + "```"


def build_report(night: str, run_status: int | None, log_path: Path | None, work_dir: Path) -> Report:
    pretty = f"{night[:4]}-{night[4:6]}-{night[6:]}"
    if run_status not in (None, 0):
        report = Report(f":x: Bioluminescence scan for the night of {pretty} failed (exit {run_status})")
        if log_path and log_path.exists():
            tail = log_path.read_text(errors="replace").splitlines()[-30:]
            report.lines += [f"End of `{log_path}`:", "```" + "\n".join(tail) + "```"]
        return report

    output_dir = default_nas_output_dir()
    night_dir = nas_mountpoint() / "aquarium" / "2026Pan" / night
    if not night_dir.is_dir():
        return Report(f":grey_question: No video folder for the night of {pretty}", [f"Expected `{night_dir}`."])
    videos = sum(1 for p in night_dir.iterdir() if p.suffix.lower() in VIDEO_SUFFIXES)

    spots = open_hotspots(output_dir / "pulse_detail")
    tonight = spots[spots["night"].eq(night)]
    older = spots[~spots["night"].eq(night)]
    summary = f"{videos} videos. {night_counts(output_dir, night)}"

    if len(tonight):
        report = Report(
            f":warning: Night of {pretty}: {len(tonight)} spot(s) to check as possible new artifacts",
            [summary, ""],
        )
        for _, spot in tonight.iterrows():
            report.lines += hotspot_lines(spot)
            thumbnail = output_dir / "pulse_detail" / f"{spot['hotspot_id']}.jpg"
            if thumbnail.is_file():
                report.attachments.append(thumbnail)
        report.lines.append("After editing either file, rerun the notebook's classify cell.")
    else:
        report = Report(f":white_check_mark: Night of {pretty}: no new artifacts flagged", [summary])
        candidates = pd.read_csv(ANALYSIS_DIR / "results" / "bioluminescence_candidates.csv", dtype={"night": str})
        settings = pd.read_csv(output_dir / "simulator_log.csv").iloc[0]
        # The same plot as the notebook's timestamped-nights cell, drawn even when the night is empty.
        fig = plot_night_timeline(timestamped_detections(candidates, settings), night, settings)
        plot_path = work_dir / f"{night}_blob_timeline.png"
        fig.savefig(plot_path, dpi=110, bbox_inches="tight")
        report.attachments.append(plot_path)
    if len(older):
        report.lines.append(
            f"Still unreviewed from earlier nights: {', '.join(older['hotspot_id'])} (see the notebook's review cell)."
        )
    return report


def slack_call(token: str, method: str, **fields) -> dict:
    request = urllib.request.Request(
        f"https://slack.com/api/{method}",
        data=json.dumps(fields).encode(),
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json; charset=utf-8"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        reply = json.load(response)
    if not reply.get("ok"):
        raise RuntimeError(f"Slack {method} failed: {reply.get('error')} {reply.get('response_metadata', '')}")
    return reply


def slack_form_call(token: str, method: str, **fields) -> dict:
    request = urllib.request.Request(
        f"https://slack.com/api/{method}",
        data=urllib.parse.urlencode(fields).encode(),
        headers={"Authorization": f"Bearer {token}"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        reply = json.load(response)
    if not reply.get("ok"):
        raise RuntimeError(f"Slack {method} failed: {reply.get('error')}")
    return reply


def send_slack(report: Report, token: str, channel: str) -> None:
    if channel.startswith(("U", "W")):  # a member ID: send as a direct message from the bot
        channel = slack_call(token, "conversations.open", users=channel)["channel"]["id"]
    if not report.attachments:
        slack_call(token, "chat.postMessage", channel=channel, text=report.text, unfurl_links=False)
        return
    uploaded = []
    for path in report.attachments:
        data = path.read_bytes()
        target = slack_form_call(token, "files.getUploadURLExternal", filename=path.name, length=len(data))
        upload = urllib.request.Request(target["upload_url"], data=data, method="POST")
        with urllib.request.urlopen(upload, timeout=120):
            pass
        uploaded.append({"id": target["file_id"], "title": path.name})
    slack_call(token, "files.completeUploadExternal", files=uploaded, channel_id=channel,
               initial_comment=report.text)


def send_email(report: Report) -> None:
    message = EmailMessage()
    message["Subject"] = report.title.split(":", 2)[-1].strip()
    message["From"] = os.environ["SMTP_USER"]
    message["To"] = os.environ["REPORT_EMAIL"]
    message.set_content("\n".join(report.lines).replace("```", "\n"))
    for path in report.attachments:
        maintype, subtype = (mimetypes.guess_type(path.name)[0] or "application/octet-stream").split("/")
        message.add_attachment(path.read_bytes(), maintype=maintype, subtype=subtype, filename=path.name)
    with smtplib.SMTP_SSL(os.environ["SMTP_HOST"], int(os.environ.get("SMTP_PORT", 465)), timeout=60) as smtp:
        smtp.login(os.environ["SMTP_USER"], os.environ["SMTP_PASSWORD"])
        smtp.send_message(message)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--night", default=(date.today() - timedelta(days=1)).strftime("%Y%m%d"),
                        help="night folder name, YYYYMMDD (default: yesterday)")
    parser.add_argument("--run-status", type=int, help="exit status of the notebook run")
    parser.add_argument("--log", type=Path, help="notebook run log, quoted if the run failed")
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp"), help="where to write the plot")
    parser.add_argument("--dry-run", type=Path, metavar="DIR",
                        help="write the message and attachments to DIR instead of sending")
    args = parser.parse_args()

    work_dir = args.dry_run or args.work_dir
    work_dir.mkdir(parents=True, exist_ok=True)
    try:
        report = build_report(args.night, args.run_status, args.log, work_dir)
    except Exception as error:  # still tell the user something went wrong
        report = Report(f":x: Could not build the bioluminescence report for {args.night}",
                        [f"`{type(error).__name__}: {error}`"])
    try:  # how the recorder did that night, from the clips on the NAS
        report.lines.insert(0, recording_summary(args.night, nas_mountpoint() / "aquarium" / "2026Pan"))
    except Exception as error:
        report.lines.insert(0, f":warning: Could not summarize the recording: `{type(error).__name__}: {error}`")

    if args.dry_run:
        (args.dry_run / "message.txt").write_text(report.text + "\n")
        for path in report.attachments:
            if path.parent != args.dry_run:
                (args.dry_run / path.name).write_bytes(path.read_bytes())
        print(report.text)
        print("attachments:", *[p.name for p in report.attachments])
        return
    if os.environ.get("SLACK_BOT_TOKEN"):
        send_slack(report, os.environ["SLACK_BOT_TOKEN"], os.environ["SLACK_CHANNEL"])
    elif os.environ.get("SMTP_HOST"):
        send_email(report)
    else:
        sys.exit("No delivery configured: set SLACK_BOT_TOKEN and SLACK_CHANNEL, or SMTP_* and REPORT_EMAIL.")
    print("Report sent:", report.title)


if __name__ == "__main__":
    main()
