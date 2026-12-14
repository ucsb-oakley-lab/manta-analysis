# Bioluminescence scan data

The scanner and nightly notebook keep full-size intermediate data on the Oakley
NAS, not in Git. Mount the share at `~/labdata` on Linux or
`/Volumes/oakley_lab` on macOS before running the notebook or scanner without an
explicit `--output` path. The default NAS output directory is
`analysis/manta-analysis/tank-bioluminescence-scan/output/` relative to the
mounted share. If the share is not mounted, the scanner exits with an error
instead of writing large files into the repository.

The NAS output directory contains raw and fully classified detections,
combined CSVs, lighting records, and sand-reference masks. The repository
keeps only the curated prospective detections in
`results/bioluminescence_candidates.csv` (`bottom_bioluminescence` and
`uncertain` classes), along with compact provenance in `provenance/`. Sand
region summaries and the simulator log are retained; per-night mask images and
full reflection classifications stay on the NAS.

The notebook refreshes the candidate CSV and provenance files when it
classifies or reclassifies nights. Keep the NAS mounted while running it.

## Fixed-camera artifacts

`artifacts.py` provides a separate, registry-driven workflow for equipment or
other stationary features that should not be treated as biological signals.
Definitions in `artifacts.json` can apply to one or more nights and can
optionally be restricted to named videos. Generate and inspect a mask before
applying it:

```bash
python artifacts.py build-mask temperature_probe_20261128 \
  --video-root ~/labdata/aquarium/2026Pan \
  --output-dir ~/labdata/analysis/manta-analysis/tank-bioluminescence-scan/output/artifact_masks
```

The `apply` command writes a new CSV and leaves its input unchanged. Rows whose
bounding boxes overlap an approved mask are relabeled `excluded_artifact` and
record the responsible artifact name and overlap fraction.

The notebook classification cell also checks the registry by night. For each
registered artifact whose `<artifact-name>_mask.png` exists in the NAS
`output/artifact_masks/` directory, it applies the mask to that night's
classified CSV. Nights without available masks are skipped. Masks are not
reapplied unless the night was reclassified, the artifact columns are absent,
or a mask is newer than the classified CSV.

## New-artifact check and pulse traces

`pulse_detail.py` runs inside the notebook's classify cell, after known artifact
masks are applied. It handles every night that is new or has changed since its
last run; the first run backfills all nights.

1. **New-artifact check.** Candidate rows (`bottom_bioluminescence` and
   `uncertain`) are binned into 24-pixel cells. A spot lit for 120 s or more in
   one night (counting its 3×3 neighbourhood) is flagged as a possible new
   artifact. Real flashes so far total under ~40 s per spot per night; the PVC
   pipe was lit for thousands of seconds on its first night. Events in a
   flagged spot are not measured. The notebook's review cell shows a thumbnail
   and two ready-to-paste entries for each flagged spot: one for
   `artifacts.json` if it is an artifact, and one for `reviewed_hotspots.json`
   if it is not. After either edit, rerun the classify cell.
2. **Events.** The scan samples 2.5 frames per second, so one flash is often
   caught in two or more samples, and a blob that grows or drifts can land in
   different 12-pixel `spatial_track` cells. Candidate rows in the same video
   that are at most 1 s apart, with boxes at most 16 px apart, are merged into
   one event (`assign_events` in `classify_bioluminescence.py`). Each candidate
   row gets `event_id` (`<video stem>_f<first frame>`), `event_rows`,
   `event_first_sec` and `event_last_sec`. Events are regrouped here, after
   artifact masks, because masks can remove rows. Classification itself still
   uses the `spatial_track` cells for its persistence checks.
3. **Pulse traces.** For each remaining candidate event, the video is read at
   full frame rate from 5 s before to 5 s after the event's brightest sample.
   A window covers the event's rows within that time window whose boxes are
   within 16 px of the peak's box, and its box covers just those rows. An event
   that lasts longer, or wanders away from its peak, gets more windows: the
   brightest row not yet covered starts the next one, until every row is
   covered. Each
   candidate row's window is in `pulse_window_id`, which matches `track_id` in
   the pulse outputs (the first window's id is the `event_id`; later ones add
   `_w2`, `_w3`...).
   Each frame's maximum and mean brightness in the window's box, the count of
   pixels at or above 150, and the median of the surrounding ring are saved.
   Summary measurements are added to the classified and candidate CSVs as
   `pulse_*` columns: background before and after, peak, lift, saturated
   seconds, full width at half maximum, rise and fall times, number of
   separate pulses, and `pulse_truncated` when the measured (brightest) pulse
   is still above the spot's own background at an edge of the window, so its
   real duration is longer than measured. A spot that is bright for the whole
   window, or a second pulse at the edge, does not count.
   `pulse_kind` is `pulse` when a pulse was found, `steady_glow` when none was
   found and the box's median brightness is at least 200 both before and after
   the peak (lit for the whole window, not a flash), and `no_pulse` otherwise.

Outputs on the NAS, in `output/pulse_detail/`:

- `<night>_pulse_traces.csv.gz`: one row per frame per event (`track_id` is the `event_id`).
- `<night>_pulse_summary.csv`: one row per event.
- `<night>_hotspots.csv` and `<night>_hotspot<N>.jpg`: flagged spots.
- `<night>_state.json`: what the last run saw, so unchanged nights are skipped.

Pulse measurements are recomputed from the saved traces on every run, so
changing them (bump `METHOD_VERSION`) takes seconds and reads no video. Only a
change to the window or box (bump `TRACE_VERSION`) reads the videos again, at
about 1.3 s per event. Videos recorded under `/Volumes/oakley_lab/` paths are
found on the mounted share.

Command-line use:

```bash
python pulse_detail.py --dry-run                   # list flagged spots, read no video, write nothing
python pulse_detail.py --nights 20261211           # detail one night
python pulse_detail.py --nights 20261115 --redo    # re-run a night that is up to date
```

## Morning run and Slack report

On monocle, cron runs `daily_run.sh` at 06:30 every day:

```
30 6 * * * /home/local/ADS/oakley/github/manta-analysis/tank-bioluminescence-scan/daily_run.sh
```

It waits until last night's newest video has been unchanged for 10 minutes
(giving up after 90), then runs the whole notebook in the `manta` conda
environment. The executed copy is saved to `output/daily_runs/` on the NAS, so
the notebook in the repository is not changed. When the run finishes,
`daily_report.py` sends a Slack message about last night:

- if spots were flagged as possible new artifacts: each spot's thumbnail and the
  two ready-to-paste entries from the review cell;
- otherwise: the blob-over-time plot (blob height with moonrise and moonset) for
  that night;
- if the run failed, or the NAS is not mounted: the end of the run log.

Run logs and plots are kept for 60 days in `~/.local/state/manta-analysis/daily/`.
The NAS is mounted by hand, so after monocle restarts the report will say it
is missing until it is mounted again.

Delivery settings live in `~/.config/manta-analysis/report.env`, outside Git.
For Slack, create an app at <https://api.slack.com/apps> ("From scratch"),
add the bot token scopes `chat:write`, `files:write` and `im:write`, install it
to the workspace, and set:

```
SLACK_BOT_TOKEN=xoxb-...
SLACK_CHANNEL=U0123ABCD   # your member ID for a direct message, or a channel ID
```

To post in a channel instead of a DM, invite the app to the channel first. Email
works instead if `SLACK_BOT_TOKEN` is empty and `SMTP_HOST`, `SMTP_PORT`,
`SMTP_USER`, `SMTP_PASSWORD` and `REPORT_EMAIL` are set.

To preview a report without sending it, or to send one by hand:

```bash
python daily_report.py --night 20261212 --dry-run /tmp/report
set -a; source ~/.config/manta-analysis/report.env; set +a
python daily_report.py --night 20261212
```

## Pulses on the sand versus in the water

The camera looks down on the sand, so the sand surface is the bright band at the
bottom of the tank, rising to the right where the sand is mounded. The sand is
rearranged between nights, so `sand_line.py` traces the surface again for every
night from a lit frame near the start of the night's video. The classify cell
runs it for nights without a line. Outputs, in `output/sand_line/`:

- `<night>_sand_line.csv`: the line as `x, y` points every 10 px.
- `<night>_sand_line.jpg`: the traced frame with the line drawn (green) and the
  near-surface band (orange), to check by eye.

`add_sand_zone` gives each pulse its height above that night's line and a zone:
`sand` (below the line), `near_surface` (up to 40 px above) or `water`. Without
3D data, a pulse low in the water near the front glass can appear over the sand
behind it, so the sand count is an upper estimate. To trace a night again, add
it to `sand_redo_nights` in the classify cell or run
`python sand_line.py --nights <night> --redo`.
