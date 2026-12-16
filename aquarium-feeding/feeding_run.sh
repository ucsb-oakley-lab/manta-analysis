#!/usr/bin/env bash
# Daily 14:00 job: post tonight's feeder to the aquarium Slack channel.
# Installed in cron on monocle:
#   0 14 * * * /home/local/ADS/oakley/github/manta-analysis/aquarium-feeding/feeding_run.sh
# Settings: ~/.config/aquarium-feeding/feeding.env. Logs: ~/.local/state/aquarium-feeding/.
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG="$HOME/.config/aquarium-feeding/feeding.env"
LOG_DIR="$HOME/.local/state/aquarium-feeding"
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/$(date +%Y%m).log"

if [[ ! -f "$CONFIG" ]]; then
    echo "$(date '+%F %T') missing $CONFIG" >> "$LOG"
    exit 2
fi
set -a; source "$CONFIG"; set +a

/usr/bin/python3 "$HERE/feeding_reminder.py" "$@" >> "$LOG" 2>&1

# Keep a year of monthly logs.
find "$LOG_DIR" -name '*.log' -mtime +365 -delete
