# staggeredsunset — light-sensor logging

Firmware and tools for the ostracod light boxes: one Adafruit Feather ESP32 V2 per box,
a PCA9548 I²C multiplexer, and one TSL2591 light sensor per aquarium.

```
staggeredsunset/
  feather/                 files that live on the Feather
    code.py                firmware (runs automatically at power-up)
    config.json            per-box settings -> /config.json on the board
    lib/lightlogic.py      measurement logic (status, auto-gain, lux), unit-tested on the PC
    lib/adafruit_tca9548a.py   Adafruit multiplexer driver 0.8.6 (vendored, MIT)
  tools/
    deploy_to_feather.py   upload + verify files over USB serial
  logger/
    light_logger.py        Windows logger: serial -> timestamped CSV + live terminal view
    live_plot.py           live plot from the logger's CSVs
  analysis/
    led_manual_steps.py    LED calibration, you set each power %: prompts, records, summarizes
    led_stepdown.py        LED calibration from a logged ramp that holds each level >= 10 s
```

## LED power vs brightness calibration

Both scripts produce a summary CSV (one row per sensor × power level: median/mean
brightness, CV, brightness relative to the highest level, lux, settings used) and a figure
of power % against brightness on linear and log axes. Brightness is
`full / (gain_x × integration_ms / 100)`.

- **Manual** (any controller where you can set a fixed %), talking to the Feather directly.
  Don't run the logger on the same port at the same time.
  `python staggeredsunset/analysis/led_manual_steps.py --port COM3 --sensors L1`
  For each level (default 100, 90 … 10, 8, 6, 4, 2, 0): set the LED and press Enter.
  It waits 5 s for things to settle, then records 20 s. After each level it warns about
  saturation, errors, unstable light (CV > 5%), or a level that isn't dimmer than the
  previous one, and offers a redo. Redone attempts stay in the raw file with their own
  `attempt` number; only accepted ones go into the summary.
- **Logged ramp**, for a controller that holds each level for at least about 10 s:
  record with `light_logger.py`, then
  `python staggeredsunset/analysis/led_stepdown.py --session <session folder>`.
  It finds the plateaus and labels them in order. If the count doesn't match the
  expected levels, it stops and lists what it found instead of guessing.

Tests: `tests/test_staggeredsunset_lightlogic.py`, `tests/test_staggeredsunset_logger.py`.

## Logging on the PC

```
python staggeredsunset/logger/light_logger.py --port COM3
python staggeredsunset/logger/light_logger.py --port COM3 --port COM5 --duration-h 14
```

Requires only `pyserial`. Each run creates a session folder, by default under
`Documents\staggeredsunset_data\<YYYYMMDD_HHMMSS>\`, containing for each box:

- `<box_id>_light.csv`: one row per sensor reading. Columns: `timestamp` (start of the
  integration window, ISO 8601 with UTC offset), `pc_received`, `box_id`, `seq`,
  `sensor_id`, `channel`, `full`, `ir`, `gain_x`, `integration_ms`, `level`, `lux`,
  `status`, `t_start_ms`, `port`.
- `<box_id>_events.csv`: everything else, with PC timestamps. This covers the board's
  `#HELLO`/`#CONFIG` lines (the exact firmware version and settings in force),
  errors, sequence gaps, board restarts, disconnects and reconnects.

Behaviour for long unattended runs:

- **Boxes:** each Feather is identified by the `box_id` it reports, so data from
  several boxes never mixes, even if COM ports are renumbered.
- **Disk writes:** rows are flushed as they arrive and forced to disk every 10 s; a
  crash or power cut loses at most a few seconds.
- **Reconnects:** after a USB disconnect, or 10 s of silence, the logger keeps trying
  to reopen the port every 2 s. Gaps are recorded in the events file.
- **Board resets:** opening the port does not reset the board (DTR/RTS are held
  released).
- **Sleep:** the PC is kept from going to sleep while logging (the display may still
  turn off). Also set the laptop's power plan so it never sleeps or hibernates while
  plugged in, and disable USB selective suspend.

**Live plot.** In a second terminal, run
`python staggeredsunset/logger/live_plot.py --minutes 10` (needs `matplotlib`). It follows the newest
session's CSVs and plots each sensor as `full / (gain_x × integration_ms / 100)` on a log
axis, with saturated (▲), below-detection (▼) and error (×) readings marked. It only
reads the files, so closing it never affects logging.

**Python environment.** The repo's `.venv` (git-ignored) has everything needed:
`pyserial`, `esptool`, `matplotlib`, `pytest`. Run the scripts with
`.venv\Scripts\python.exe`, or activate it first with `.venv\Scripts\activate`.

**Timestamp accuracy.** The `timestamp` column is computed by mapping the board's own
millisecond clock onto the PC clock, which removes USB latency jitter. It is typically
within 10–20 ms of the true window start, *relative to the PC clock*. Absolute accuracy,
and agreement between the two field laptops and the cameras, depends on the PC clocks
themselves. Keep Windows time sync on and check it before each run with
`w32tm /query /status`. With no internet in the field, record the offset of each laptop
against one reference (e.g. a GPS clock or phone) at the start and end of each night.

## Board setup (once per Feather)

1. Flash CircuitPython 11.0.0 for `adafruit_feather_esp32_v2`
   (`python -m esptool --port COMx erase-flash`, then
   `python -m esptool --port COMx write-flash -z 0x0 <firmware .bin>`).
2. Edit a copy of `feather/config.json` for the box (`box_id`, sensor IDs).
3. `python staggeredsunset/tools/deploy_to_feather.py --port COMx --config <that config.json> --monitor 15`

To update the firmware later, run the same command without `--config`. The box keeps
its own `/config.json`.

The ESP32 Feather has no CIRCUITPY USB drive, so files can't be dragged onto it; the
deploy tool writes them through the serial console and checks each file's CRC32.

## Configuration (`config.json`)

| Key | Default | Meaning |
|---|---|---|
| `box_id` | `BOX1` | Written on every data line; must be unique across boxes. |
| `sensors` | L1–L3 on channels 0–2 | Sensor ID and multiplexer channel. |
| `interval_s` | 1.0 | Sampling interval. |
| `auto_gain` | true | Automatic gain/integration ranging (see below). |
| `fixed_gain`, `fixed_integration_ms` | 428, 200 | Used when `auto_gain` is false (1/25/428/9876; 100–600 ms). |
| `max_integration_ms` | 600 | Longest integration auto-gain may use; must be ≤ interval − 150 ms. |
| `low_counts` | 100 | Auto-gain steps up when full-spectrum counts fall below this. |
| `high_fraction` | 0.8 | Auto-gain steps down when either channel exceeds this fraction of full scale. |
| `dark_threshold_counts` | 10 | **Provisional.** Counts at or below this → `BELOW_DETECTION`. Set from a dark calibration. |
| `header_every_s` | 60 | How often the metadata lines repeat. |
| `watchdog_s` | 15 | Hardware watchdog: the board resets itself if the program hangs. 0 disables. |
| `reset_after_failed_cycles` | 60 | Reset the board after this many consecutive cycles with no sensor readable. |

An invalid or missing `config.json` is reported in an `#ERR` line every header period,
and the board runs on the built-in defaults (`box_id` `BOX0`).

## Serial output

115200 baud. `#` lines are metadata; `D,` lines are data, one per sensor per cycle:

```
#HELLO firmware=staggeredsunset-1.0.0 circuitpython=11.0.0 board=adafruit_feather_esp32_v2 uid=b87b4d1433d0 box=BOX1
#CONFIG {...the full active configuration...}
#COLUMNS D,box_id,seq,t_start_ms,sensor_id,channel,full,ir,gain_x,integration_ms,level,lux,status
D,BOX1,12,942812,L2,1,423,63,428,200,3,1.52371,OK
```

| Field | Meaning |
|---|---|
| `seq` | Cycle number since the board started. All sensors with the same `seq` were integrating at the same time. |
| `t_start_ms` | Board's monotonic clock when that sensor's integration began. For precise spacing between samples; the PC logger adds wall-clock time. |
| `full`, `ir` | Raw counts, channel 0 (visible+IR) and channel 1 (IR only), from the same integration. **Always kept.** |
| `gain_x`, `integration_ms`, `level` | Settings actually used for this reading. |
| `lux` | Approximate lux, blank unless `status` is `OK`. |
| `status` | `OK`, `SATURATED`, `BELOW_DETECTION`, or `ERROR` (sensor unreadable; values blank). |

Lines within one cycle can arrive in any order: each sensor is printed as soon as its
integration finishes.

## How acquisition works

Each cycle the firmware restarts integration on every sensor at once, so the three
integration windows run **in parallel**, not one after another. A 600 ms integration
therefore still fits a 1 s interval with three sensors. Each sensor is read as soon as
its "integration complete" flag (AVALID) is set, and both channels are read in one I²C
transaction so they come from the same integration. The Adafruit `adafruit_tsl2591`
driver is not used: it reads whatever the free-running sensor last produced, which can
be stale or straddle a gain change.

**Auto-gain** moves each sensor independently along this ladder (gain × integration time):

| level | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| gain | 1× | 25× | 25× | 428× | 428× | 9876× | 9876× |
| integration | 100 ms | 100 ms | 600 ms | 200 ms | 600 ms | 200 ms | 600 ms |

The sensor steps one level per cycle, so after a sudden change in light (lights on or off)
the first few readings may be `SATURATED` or low-count until it settles. They are still
logged with their settings. For calibration runs where every reading must use identical
settings, set `auto_gain` to false.

## Low-light limits of the TSL2591

- **Below detection is not darkness.** The most sensitive setting (9876×, 600 ms) still
  reports a few counts with no light at all: photodiode dark current, plus ADC offset.
  A reading at or below `dark_threshold_counts` only means the light is below what this
  sensor can resolve. Report it as "< detection limit", not as zero.
- **Measure the dark threshold yourself.** Cover each sensor completely (opaque cap or
  foil plus black tape, inside the dark box) with `auto_gain` false, `fixed_gain` 9876,
  `fixed_integration_ms` 600. Log for at least 30 minutes at the temperature you will run
  at, since dark current increases with temperature. Set `dark_threshold_counts` to
  something like the 99.9th percentile of those counts, per sensor if they differ.
  The current value of 10 is a placeholder.
- **Lux is approximate.** The lux formula assumes nominal gains and a generic spectrum.
  LED strips, and the light reaching a sensor through water and a cover, will not match
  that spectrum. Analyse the raw counts normalized by `gain_x × integration_ms`, and
  calibrate against a reference meter if absolute units are needed.
- **Nominal gains differ between chips.** The 25×/428×/9876× multipliers vary by several
  percent from chip to chip. The side-by-side comparison under identical light gives
  the per-sensor correction factors.
- **Integer counts.** At the faintest levels, differences of a few counts are dominated
  by counting noise. Averaging over many cycles helps; a single reading does not.
- **Covers.** Transparent splash covers reduce and can spectrally filter the light.
  Measure each sensor with and without its cover under the same light, at several
  intensities.

## LEDs

The firmware turns off the Feather's NeoPixel and red LED and disables CircuitPython's
status-light use of the NeoPixel. Some lights are outside software control:

- **The green power LED on each TSL2591 board, next to the sensor.** It lights the
  sensor's own surroundings and can raise dark readings. Newer revisions of #1980 have
  a jumper on the back marked **LED**: cut its trace to disable the LED. Without a
  jumper, cover the LED with opaque tape, keeping the tape off the sensor window.
- The multiplexer's power LED (check for an LED jumper too).
- The Feather's orange charge LED, which can flicker with no battery attached, and
  the brief NeoPixel flash at power-up, before `code.py` runs.

The Feather and multiplexer sit outside the dark box, but check in full darkness (eyes
dark-adapted, or the low-light camera) that no light leaks in along cables or seams.
