#!/usr/bin/env bash
# Morning job: run the bioluminescence notebook on new nights, then send the report
# for last night by Slack (or email). Installed in cron on monocle:
#   30 6 * * * /home/local/ADS/oakley/github/manta-analysis/tank-bioluminescence-scan/daily_run.sh
#
# The executed notebook is saved on the NAS in output/daily_runs/, so the copy in
# the repository is left unchanged. Logs go to ~/.local/state/manta-analysis/daily/.
set -u

ANALYSIS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_BIN="$HOME/miniconda3/envs/manta/bin"
CONFIG="$HOME/.config/manta-analysis/report.env"
NAS="$HOME/labdata"
VIDEO_ROOT="$NAS/aquarium/2026Pan"
OUTPUT_DIR="$NAS/analysis/manta-analysis/tank-bioluminescence-scan/output"
LOG_DIR="$HOME/.local/state/manta-analysis/daily"
WAIT_FOR_RECORDING_MIN=90   # give up waiting for the recorder after this long
QUIET_MIN=10                # the newest video must be unchanged for this long

NIGHT="$(date -d yesterday +%Y%m%d)"
STAMP="$(date +%Y%m%d_%H%M)"
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/${STAMP}_night_${NIGHT}.log"
WORK_DIR="$LOG_DIR/${STAMP}_files"
mkdir -p "$WORK_DIR"
export MPLBACKEND=Agg PATH="$ENV_BIN:/usr/bin:/bin"

# Slack or email settings (kept out of Git).
if [[ -f "$CONFIG" ]]; then
    set -a; source "$CONFIG"; set +a
fi

report() {  # report <status>
    "$ENV_BIN/python" "$ANALYSIS_DIR/daily_report.py" --night "$NIGHT" \
        --run-status "$1" --log "$LOG" --work-dir "$WORK_DIR" >> "$LOG" 2>&1
}

# Only one run at a time; a run still going from yesterday is left alone.
exec 9> "$LOG_DIR/.lock"
if ! flock -n 9; then
    echo "$(date '+%F %T') another run is still going; skipping" >> "$LOG"
    exit 0
fi

echo "$(date '+%F %T') starting; reporting on night $NIGHT" >> "$LOG"

if ! mountpoint -q "$NAS"; then
    echo "The NAS is not mounted at $NAS (was monocle restarted?). Mount it, then run $0 by hand." >> "$LOG"
    report 2
    exit 2
fi

# Wait until the recorder has finished last night's videos.
night_dir="$VIDEO_ROOT/$NIGHT"
waited=0
while [[ -d "$night_dir" ]]; do
    newest=$(find "$night_dir" -maxdepth 1 -type f -mmin "-$QUIET_MIN" | head -1)
    [[ -z "$newest" ]] && break
    if (( waited >= WAIT_FOR_RECORDING_MIN )); then
        echo "$(date '+%F %T') videos still changing after $waited min ($newest); running anyway" >> "$LOG"
        break
    fi
    echo "$(date '+%F %T') waiting for the recorder: $newest changed in the last $QUIET_MIN min" >> "$LOG"
    sleep 300
    waited=$((waited + 5))
done

mkdir -p "$OUTPUT_DIR/daily_runs"
cd "$ANALYSIS_DIR"
"$ENV_BIN/jupyter" nbconvert --to notebook --execute \
    --ExecutePreprocessor.timeout=-1 \
    --output-dir "$OUTPUT_DIR/daily_runs" --output "${STAMP}_bioluminescence_scan" \
    bioluminescence_scan.ipynb >> "$LOG" 2>&1
status=$?
echo "$(date '+%F %T') notebook finished with status $status" >> "$LOG"

report "$status"
echo "$(date '+%F %T') done" >> "$LOG"

# Keep 60 days of logs and plots.
find "$LOG_DIR" -mindepth 1 -maxdepth 1 -mtime +60 -exec rm -rf {} +
