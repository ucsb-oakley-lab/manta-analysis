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
