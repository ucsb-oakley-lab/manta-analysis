#!/usr/bin/env python3
"""Post who is feeding the aquarium tonight to a Slack channel.

Reads the feeding schedule from a Google Sheet that anyone with the link can
view. The sheet has one tab per month, named like "December 2026" (older tabs
leave out the space, e.g. "April2025"). In each tab the first column is the day
of the month, the second is the person, and an optional column headed "Notes"
is added to the message when it has text.

The message is a cheeky line for the date, taken from daily_lines.txt next to
this script (one line per day of the year, the same every year).

The feeder is @-mentioned in Slack when their sheet name is listed in
~/.config/aquarium-feeding/slack_ids.csv (columns: name,slack_id). To draft that
file from your Slack directory (needs the users:read scope):

    feeding_reminder.py --suggest-slack-ids

Settings come from the environment, normally from
~/.config/aquarium-feeding/feeding.env (kept out of Git):

    FEEDING_SHEET_ID=1Es2...          the long ID in the sheet's URL
    FEEDING_SLACK_BOT_TOKEN=xoxb-...  bot token with chat:write and users:read
    FEEDING_SLACK_CHANNEL=#channel    channel name or ID; invite the app to it

Examples:
    feeding_reminder.py --dry-run                     # print today's message
    feeding_reminder.py --dry-run --date 2026-12-24   # another day
    feeding_reminder.py --check-lines                 # validate daily_lines.txt
    feeding_reminder.py                               # post it
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta
from pathlib import Path

SHEETS = "https://docs.google.com/spreadsheets/d"
TAB_PATTERN = re.compile(r'\{name: "((?:[^"\\]|\\.)*)"[^}]*?gid: "(\d+)"')
SLACK_IDS = Path.home() / ".config" / "aquarium-feeding" / "slack_ids.csv"
TRIES = 3
RETRY_SECONDS = 60

DAILY_LINES = Path(__file__).resolve().parent / "daily_lines.txt"
FALLBACK_LINE = "{feeder} is feeding tonight. The fish thank you in advance."


class ScheduleProblem(Exception):
    """The schedule could not be read in a way people in the channel should hear about."""


def log(message: str) -> None:
    print(f"{datetime.now():%F %T} {message}", file=sys.stderr)


def fetch(url: str) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": "aquarium-feeding-reminder"})
    with urllib.request.urlopen(request, timeout=60) as reply:
        return reply.read().decode("utf-8")


def normalize(name: str) -> str:
    return re.sub(r"\s+", "", name).lower()


# --- Schedule ---------------------------------------------------------------

def list_tabs(sheet_id: str) -> list[tuple[str, str]]:
    """Return (tab name, gid) for every tab.

    Asking Google for a tab by name silently returns the first tab when the
    name does not exist, so the real tab list is read from the HTML view.
    """
    page = fetch(f"{SHEETS}/{sheet_id}/htmlview")
    tabs = [(json.loads(f'"{name}"'), gid) for name, gid in TAB_PATTERN.findall(page)]
    if not tabs:
        raise RuntimeError("Could not read the list of tabs; is the sheet still viewable by link?")
    return tabs


def month_tab_gid(sheet_id: str, day: date) -> tuple[str, str]:
    wanted = normalize(day.strftime("%B %Y"))
    matches = [(name, gid) for name, gid in list_tabs(sheet_id) if normalize(name) == wanted]
    if not matches:
        raise ScheduleProblem(f'There is no "{day:%B %Y}" tab in the feeding schedule yet.')
    if len(matches) > 1:
        names = ", ".join(f'"{name}"' for name, _ in matches)
        raise ScheduleProblem(f"The feeding schedule has more than one tab for {day:%B %Y}: {names}.")
    return matches[0]


def day_number(cell: str) -> int | None:
    cell = cell.strip()
    if cell.isdigit():
        return int(cell)
    for fmt in ("%m/%d/%Y", "%m/%d/%y", "%Y-%m-%d", "%m/%d"):
        try:
            return datetime.strptime(cell, fmt).day
        except ValueError:
            pass
    return None


def tab_rows(sheet_id: str, gid: str) -> tuple[list[list[str]], int | None]:
    """Return (day rows, index of the Notes column or None)."""
    rows = list(csv.reader(io.StringIO(fetch(f"{SHEETS}/{sheet_id}/export?format=csv&gid={gid}"))))
    notes_col = None
    if rows and day_number(rows[0][0] if rows[0] else "") is None:
        header = [cell.strip().lower() for cell in rows[0]]
        notes_col = header.index("notes") if "notes" in header else None
    return [row for row in rows if row and day_number(row[0]) is not None], notes_col


def feeder_for(sheet_id: str, day: date) -> tuple[str, str]:
    """Return (person, notes) for `day`; person is "" if the cell is blank."""
    tab, gid = month_tab_gid(sheet_id, day)
    rows, notes_col = tab_rows(sheet_id, gid)
    found = [row for row in rows if day_number(row[0]) == day.day]
    if not found:
        raise ScheduleProblem(f'Day {day.day} is missing from the "{tab}" tab.')
    if len(found) > 1:
        raise ScheduleProblem(f'Day {day.day} appears more than once in the "{tab}" tab.')
    row = found[0]
    person = row[1].strip() if len(row) > 1 else ""
    notes = row[notes_col].strip() if notes_col is not None and len(row) > notes_col else ""
    return person, notes


# --- Slack mentions -----------------------------------------------------------

def load_slack_ids(path: Path = SLACK_IDS) -> dict[str, str]:
    if not path.exists():
        return {}
    with path.open(newline="") as handle:
        return {normalize(row["name"]): row["slack_id"].strip()
                for row in csv.DictReader(handle) if row.get("name") and row.get("slack_id")}


def mention(person: str, slack_ids: dict[str, str]) -> str:
    slack_id = slack_ids.get(normalize(person))
    return f"<@{slack_id}>" if slack_id else f"*{person}*"


# --- The daily line -----------------------------------------------------------

def load_daily_lines(path: Path = DAILY_LINES) -> dict[str, str]:
    """Read "MM-DD line" entries; blank lines and lines starting with # are skipped."""
    lines = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        raw = raw.strip()
        if raw and not raw.startswith("#"):
            key, _, text = raw.partition(" ")
            lines[key] = text.strip()
    return lines


def check_daily_lines(path: Path = DAILY_LINES) -> list[str]:
    """Return a list of problems with the lines file (empty if it is fine)."""
    problems, seen = [], set()
    for number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        raw = raw.strip()
        if not raw or raw.startswith("#"):
            continue
        key, _, text = raw.partition(" ")
        try:
            datetime.strptime(f"2024-{key}", "%Y-%m-%d")  # 2024 is a leap year
        except ValueError:
            problems.append(f"line {number}: {key!r} is not a MM-DD date")
            continue
        if key in seen:
            problems.append(f"line {number}: {key} appears more than once")
        seen.add(key)
        if text.count("{feeder}") != 1:
            problems.append(f"line {number}: {key} must contain {{feeder}} exactly once")
    every_day = [f"{date(2024, 1, 1) + timedelta(days=i):%m-%d}" for i in range(366)]
    missing = [key for key in every_day if key not in seen]
    if missing:
        problems.append(f"no line for: {', '.join(missing)}")
    return problems


def daily_line(day: date) -> str:
    try:
        line = load_daily_lines().get(f"{day:%m-%d}", "")
    except OSError as error:
        log(f"could not read {DAILY_LINES}: {error}")
        line = ""
    return line if line.count("{feeder}") == 1 else FALLBACK_LINE


# --- The message --------------------------------------------------------------

def build_message(sheet_id: str, day: date) -> str:
    when = f"{day:%a %b} {day.day}"
    link = f"<{SHEETS}/{sheet_id}/edit|feeding schedule>"
    try:
        person, notes = feeder_for(sheet_id, day)
    except ScheduleProblem as problem:
        return f":warning: Tonight's feeding ({when}): {problem} Please check the {link}."
    if not person:
        return f":warning: No one is signed up to feed tonight ({when}). Please add a name to the {link}."

    line = daily_line(day)
    who = mention(person, load_slack_ids())
    message = f":ostracod: *Feeding tonight, {when}*\n{line.replace('{feeder}', who, 1)}"
    if notes:
        message += f"\nNote: {notes}"
    return message


# --- Slack --------------------------------------------------------------------

def slack_api(token: str, method: str, payload: dict | None = None, query: dict | None = None) -> dict:
    url = f"https://slack.com/api/{method}"
    if query:
        url += "?" + urllib.parse.urlencode(query)
    headers = {"Authorization": f"Bearer {token}"}
    data = None
    if payload is not None:
        data = json.dumps(payload).encode()
        headers["Content-Type"] = "application/json; charset=utf-8"
    with urllib.request.urlopen(urllib.request.Request(url, data=data, headers=headers), timeout=60) as reply:
        result = json.load(reply)
    if not result.get("ok"):
        raise RuntimeError(f"Slack {method} failed: {result.get('error')}")
    return result


def post_to_slack(token: str, channel: str, text: str) -> None:
    slack_api(token, "chat.postMessage", {"channel": channel, "text": text, "unfurl_links": False})


def suggest_slack_ids(sheet_id: str, token: str, months: int = 6) -> None:
    """Match recent sheet names to Slack users and print a draft slack_ids.csv."""
    tabs = list_tabs(sheet_id)[:months]  # newest tabs are listed first
    names: dict[str, str] = {}
    for _, gid in tabs:
        rows, _ = tab_rows(sheet_id, gid)
        for row in rows:
            if len(row) > 1 and row[1].strip():
                names.setdefault(normalize(row[1]), row[1].strip())

    users, cursor = [], ""
    while True:
        query = {"limit": 200, **({"cursor": cursor} if cursor else {})}
        result = slack_api(token, "users.list", query=query)
        users += [u for u in result["members"] if not u.get("deleted") and not u.get("is_bot")
                  and u.get("id") != "USLACKBOT"]
        cursor = result.get("response_metadata", {}).get("next_cursor", "")
        if not cursor:
            break

    def first_names(user: dict) -> set[str]:
        profile = user.get("profile", {})
        found = {normalize(profile.get("first_name", ""))}
        for field in (user.get("real_name", ""), profile.get("real_name", ""), profile.get("display_name", "")):
            if field.strip():
                found.add(normalize(field.split()[0]))
        return found - {""}

    print("name,slack_id")
    for key, name in sorted(names.items()):
        hits = [u for u in users if key in first_names(u)]
        if len(hits) == 1:
            print(f"{name},{hits[0]['id']}    # {hits[0].get('real_name', '')}")
        elif hits:
            options = "; ".join(f"{u['id']} {u.get('real_name', '')}" for u in hits)
            print(f"{name},    # several matches: {options}")
        else:
            print(f"{name},    # no Slack user with this first name")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--date", type=date.fromisoformat, default=date.today(),
                        help="day to report, YYYY-MM-DD (default: today)")
    parser.add_argument("--dry-run", action="store_true", help="print the message instead of posting it")
    parser.add_argument("--check-lines", action="store_true", help="check daily_lines.txt and exit")
    parser.add_argument("--suggest-slack-ids", action="store_true",
                        help="print a draft slack_ids.csv matching sheet names to Slack users")
    args = parser.parse_args()

    if args.check_lines:
        problems = check_daily_lines()
        print("\n".join(problems) if problems else f"{DAILY_LINES.name}: all 366 days OK")
        sys.exit(1 if problems else 0)

    sheet_id = os.environ.get("FEEDING_SHEET_ID")
    if not sheet_id:
        sys.exit("Set FEEDING_SHEET_ID (see the top of this file).")
    token = os.environ.get("FEEDING_SLACK_BOT_TOKEN", "")
    channel = os.environ.get("FEEDING_SLACK_CHANNEL", "")

    if args.suggest_slack_ids:
        if not token:
            sys.exit("Set FEEDING_SLACK_BOT_TOKEN.")
        suggest_slack_ids(sheet_id, token)
        return
    if not args.dry_run and not (token and channel):
        sys.exit("Set FEEDING_SLACK_BOT_TOKEN and FEEDING_SLACK_CHANNEL, or use --dry-run.")

    message = retry(lambda: build_message(sheet_id, args.date))
    if args.dry_run:
        print(message)
        return
    retry(lambda: post_to_slack(token, channel, message))
    print(f"{datetime.now():%F %T} posted: {message}")


def retry(step):
    """Run step(), retrying network trouble (Google or Slack briefly unreachable)."""
    for attempt in range(1, TRIES + 1):
        try:
            return step()
        except (urllib.error.URLError, TimeoutError, RuntimeError) as error:
            log(f"attempt {attempt} failed: {error}")
            if attempt < TRIES:
                time.sleep(RETRY_SECONDS)
    sys.exit(1)


if __name__ == "__main__":
    main()
