# Aquarium feeding reminder

Every day at 14:00, monocle posts who is feeding the aquarium that evening to
#aquaristcrew_covidays, for example:

> :ostracod: **Feeding tonight, Mon Mar 14**
> Happy Pi Day! The fish would like a slice too. @Nolan is serving their version tonight.

The name comes from the lab's feeding schedule Google Sheet (one tab per month,
named like "December 2026"; first column the day, second column the person,
optional "Notes" column). The cheeky line comes from `daily_lines.txt`: one line
for each date (Feb 29 included), the same every year. Edit it freely; each line
must contain `{feeder}` exactly once, and `--check-lines` confirms the file is
valid. The feeder is @-mentioned when their name is in `slack_ids.csv` (below).

If the month's tab is missing, the day is missing or listed twice, or no name
is filled in, a plain warning with a link to the sheet is posted instead.

This is separate from the bioluminescence bot: its own Slack app, settings and
cron line, and only the Python standard library (`/usr/bin/python3`).

## Setup

1. Create the Slack app at <https://api.slack.com/apps>: Create New App > From
   a manifest, pick the workspace, and paste `slack_manifest.yml`. Install it to
   the workspace, copy the Bot User OAuth Token (OAuth & Permissions), and invite
   it to the channel (`/invite @Aquarium Feeding`).
2. Fill in `~/.config/aquarium-feeding/feeding.env` (private, not in Git):

   ```
   FEEDING_SHEET_ID=...              # the long ID in the sheet's URL
   FEEDING_SLACK_BOT_TOKEN=xoxb-...
   FEEDING_SLACK_CHANNEL=#aquaristcrew_covidays
   ```

   The sheet must stay viewable by anyone with the link.
3. Map sheet names to Slack users. This prints a draft; check it, then save it
   as `~/.config/aquarium-feeding/slack_ids.csv`:

   ```bash
   set -a; source ~/.config/aquarium-feeding/feeding.env; set +a
   python3 feeding_reminder.py --suggest-slack-ids
   ```

   Add a line whenever a new person joins the schedule (`Name,U0123ABCD`; the
   member ID is under Profile > ⋯ > Copy member ID).
4. Add to cron (`crontab -e`):

   ```
   0 14 * * * /home/local/ADS/oakley/github/manta-analysis/aquarium-feeding/feeding_run.sh
   ```

## Testing

```bash
set -a; source ~/.config/aquarium-feeding/feeding.env; set +a
python3 feeding_reminder.py --dry-run                 # today's message, not sent
python3 feeding_reminder.py --check-lines             # after editing daily_lines.txt
python3 feeding_reminder.py --dry-run --date 2027-01-01
./feeding_run.sh                                               # really post today's message
```

Logs are in `~/.local/state/aquarium-feeding/` (one file per month).
