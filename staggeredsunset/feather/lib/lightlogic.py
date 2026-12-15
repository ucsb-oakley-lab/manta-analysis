"""Measurement logic for the staggeredsunset TSL2591 light loggers.

This module is deliberately plain Python with no CircuitPython-only imports, so the
same file runs on the Feather (copied to /lib) and can be unit-tested on the PC
(see tests/test_staggeredsunset_lightlogic.py).

Terminology
-----------
full        Raw count from TSL2591 channel 0 (visible + infrared photodiode).
ir          Raw count from TSL2591 channel 1 (infrared-only photodiode).
gain_x      Nominal analog gain multiplier: 1, 25, 428 or 9876.
            (These are the datasheet/Adafruit nominal values; real per-chip gains
            differ by several percent, which is one reason to cross-calibrate sensors.)
integration_ms  ADC integration time: 100, 200, ... 600 ms.
level       Index into the auto-gain ladder (0 = least sensitive).
"""

# Register codes for gain (CONTROL register bits 5:4), keyed by nominal multiplier.
GAIN_CODE = {1: 0x00, 25: 0x10, 428: 0x20, 9876: 0x30}

VALID_INTEGRATION_MS = (100, 200, 300, 400, 500, 600)

# Auto-gain ladder, least to most sensitive, as (gain_x, integration_ms).
# Relative sensitivity (gain x time): 100, 2.5k, 15k, 86k, 257k, 2.0M, 5.9M.
# No step is larger than 34x, so the step-up/step-down thresholds below leave
# wide hysteresis and the controller cannot oscillate between two levels.
FULL_LADDER = (
    (1, 100),
    (25, 100),
    (25, 600),
    (428, 200),
    (428, 600),
    (9876, 200),
    (9876, 600),
)

# Status values written with every reading.
OK = "OK"
SATURATED = "SATURATED"
BELOW_DETECTION = "BELOW_DETECTION"
ERROR = "ERROR"

# Lux formula constants, identical to the Adafruit Arduino and CircuitPython drivers.
_LUX_DF = 408.0
_LUX_COEFB = 1.64
_LUX_COEFC = 0.59
_LUX_COEFD = 0.86


def integration_code(integration_ms):
    """CONTROL register bits 2:0 for an integration time in ms."""
    if integration_ms not in VALID_INTEGRATION_MS:
        raise ValueError("integration_ms must be one of %r" % (VALID_INTEGRATION_MS,))
    return integration_ms // 100 - 1


def control_byte(gain_x, integration_ms):
    """Full CONTROL register value for a gain/integration pair."""
    if gain_x not in GAIN_CODE:
        raise ValueError("gain_x must be one of 1, 25, 428, 9876")
    return GAIN_CODE[gain_x] | integration_code(integration_ms)


def max_count(integration_ms):
    """Digital full-scale count for one channel. The 100 ms setting cannot reach
    65535 (fewer ADC cycles), so it has a lower ceiling; same values as the
    Adafruit drivers."""
    return 36863 if integration_ms == 100 else 65535


def build_ladder(max_integration_ms):
    """Ladder restricted to integration times that fit the sampling interval."""
    ladder = tuple(s for s in FULL_LADDER if s[1] <= max_integration_ms)
    if not ladder:
        raise ValueError("max_integration_ms must be at least 100")
    return ladder


def classify(full, ir, integration_ms, dark_threshold_counts):
    """Status for one reading.

    SATURATED        either channel at digital full scale -> value is a lower bound only.
    BELOW_DETECTION  full-spectrum counts at or below the dark threshold for these
                     settings -> indistinguishable from the sensor's own dark signal.
                     This is NOT proof of darkness; see the README.
    OK               otherwise.
    """
    mc = max_count(integration_ms)
    if full >= mc or ir >= mc:
        return SATURATED
    if full <= dark_threshold_counts:
        return BELOW_DETECTION
    return OK


def next_level(level, ladder, full, ir, integration_ms, low_counts, high_fraction):
    """Auto-gain decision for the next reading.

    Step down one level if either channel is above high_fraction of full scale
    (this includes saturation). Step up one level if the full-spectrum count is
    below low_counts. Otherwise stay.
    """
    limit = high_fraction * max_count(integration_ms)
    if (full >= limit or ir >= limit) and level > 0:
        return level - 1
    if full < low_counts and level < len(ladder) - 1:
        return level + 1
    return level


def lux(full, ir, gain_x, integration_ms):
    """Approximate lux using the Adafruit/ams empirical formula.

    Uncalibrated: it assumes nominal gains and a generic light spectrum. Not valid
    for LED light without calibration against a reference meter, and meaningless for
    saturated readings. Can be slightly negative at very low counts when ir is large
    relative to full; that is a property of the formula, not a negative light level.
    """
    cpl = (integration_ms * gain_x) / _LUX_DF
    lux1 = (full - _LUX_COEFB * ir) / cpl
    lux2 = (_LUX_COEFC * full - _LUX_COEFD * ir) / cpl
    return max(lux1, lux2)


def validate_config(cfg):
    """Raise ValueError describing the first problem in a config dict."""
    if not isinstance(cfg.get("box_id"), str) or not cfg["box_id"]:
        raise ValueError("box_id must be a non-empty string")
    if "," in cfg["box_id"]:
        raise ValueError("box_id must not contain commas")
    sensors = cfg.get("sensors")
    if not isinstance(sensors, list) or not sensors:
        raise ValueError("sensors must be a non-empty list")
    ids, chans = set(), set()
    for s in sensors:
        sid, ch = s.get("id"), s.get("channel")
        if not isinstance(sid, str) or not sid or "," in sid:
            raise ValueError("each sensor needs a string id without commas")
        if not isinstance(ch, int) or not 0 <= ch <= 7:
            raise ValueError("sensor %s: channel must be an integer 0-7" % sid)
        if sid in ids or ch in chans:
            raise ValueError("duplicate sensor id or channel: %s / %d" % (sid, ch))
        ids.add(sid)
        chans.add(ch)
    interval_ms = int(cfg["interval_s"] * 1000)
    if interval_ms < 250:
        raise ValueError("interval_s must be at least 0.25")
    if cfg["max_integration_ms"] not in VALID_INTEGRATION_MS:
        raise ValueError("max_integration_ms must be one of %r" % (VALID_INTEGRATION_MS,))
    # Leave time after integration for polling, the I2C reads and the serial line.
    if cfg["max_integration_ms"] + 150 > interval_ms:
        raise ValueError("max_integration_ms + 150 ms must fit within interval_s")
    if not cfg["auto_gain"]:
        control_byte(cfg["fixed_gain"], cfg["fixed_integration_ms"])
        if cfg["fixed_integration_ms"] + 150 > interval_ms:
            raise ValueError("fixed_integration_ms + 150 ms must fit within interval_s")
    if not 0 < cfg["high_fraction"] <= 1:
        raise ValueError("high_fraction must be in (0, 1]")
    if cfg["low_counts"] < 1 or cfg["dark_threshold_counts"] < 0:
        raise ValueError("low_counts must be >= 1 and dark_threshold_counts >= 0")
