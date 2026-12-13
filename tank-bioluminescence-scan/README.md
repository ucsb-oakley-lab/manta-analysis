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
   pipe was lit for thousands of seconds on its first night. Tracks in a
   flagged spot are not measured. The notebook's review cell shows a thumbnail
   and two ready-to-paste entries for each flagged spot: one for
   `artifacts.json` if it is an artifact, and one for `reviewed_hotspots.json`
   if it is not. After either edit, rerun the classify cell.
2. **Pulse traces.** For each remaining candidate track, the video is read at
   full frame rate from 5 s before to 5 s after the track's brightest sample.
   Each frame's maximum and mean brightness in the blob's box, the count of
   pixels at or above 150, and the median of the surrounding ring are saved.
   Summary measurements are added to the classified and candidate CSVs as
   `pulse_*` columns: background before and after, peak, lift, saturated
   seconds, full width at half maximum, rise and fall times, number of
   separate pulses, and `pulse_truncated` when the glow runs past the window.

Outputs on the NAS, in `output/pulse_detail/`:

- `<night>_pulse_traces.csv.gz`: one row per frame per track.
- `<night>_pulse_summary.csv`: one row per track.
- `<night>_hotspots.csv` and `<night>_hotspot<N>.jpg`: flagged spots.
- `<night>_state.json`: what the last run saw, so unchanged nights are skipped.

Pulse measurements are recomputed from the saved traces on every run, so
changing them (bump `METHOD_VERSION`) takes seconds and reads no video. Only a
change to the window or box (bump `TRACE_VERSION`) reads the videos again, at
about 1.3 s per track. Videos recorded under `/Volumes/oakley_lab/` paths are
found on the mounted share.

Command-line use:

```bash
python pulse_detail.py --dry-run                   # list flagged spots, read no video, write nothing
python pulse_detail.py --nights 20261211           # detail one night
python pulse_detail.py --nights 20261115 --redo    # re-run a night that is up to date
```
