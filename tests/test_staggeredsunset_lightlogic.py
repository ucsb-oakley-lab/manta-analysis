"""Host-side tests for the staggeredsunset Feather measurement logic."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "staggeredsunset" / "feather" / "lib"))
import lightlogic as LL  # noqa: E402


def base_config(**over):
    cfg = {
        "box_id": "BOX1",
        "sensors": [{"id": "L1", "channel": 0}, {"id": "L2", "channel": 1}],
        "interval_s": 1.0,
        "auto_gain": True,
        "fixed_gain": 428,
        "fixed_integration_ms": 200,
        "max_integration_ms": 600,
        "low_counts": 100,
        "high_fraction": 0.8,
        "dark_threshold_counts": 10,
    }
    cfg.update(over)
    return cfg


def test_control_byte_matches_adafruit_constants():
    assert LL.control_byte(25, 100) == 0x10
    assert LL.control_byte(9876, 600) == 0x35
    with pytest.raises(ValueError):
        LL.control_byte(100, 100)
    with pytest.raises(ValueError):
        LL.control_byte(25, 150)


def test_classify():
    assert LL.classify(36863, 10, 100, 10) == LL.SATURATED
    assert LL.classify(36862, 10, 100, 10) == LL.OK
    assert LL.classify(100, 65535, 200, 10) == LL.SATURATED
    assert LL.classify(10, 0, 600, 10) == LL.BELOW_DETECTION
    assert LL.classify(11, 0, 600, 10) == LL.OK


def test_ladder_is_monotonic_with_bounded_steps():
    sens = [g * t for g, t in LL.FULL_LADDER]
    ratios = [b / a for a, b in zip(sens, sens[1:])]
    assert all(r > 1 for r in ratios)
    # Step-up from just below low_counts must land below the step-down threshold.
    assert max(ratios) * 100 < 0.8 * 36863


def test_build_ladder_respects_max_integration():
    assert all(t <= 300 for _, t in LL.build_ladder(300))
    assert LL.build_ladder(600) == LL.FULL_LADDER


def test_next_level():
    ladder = LL.FULL_LADDER
    assert LL.next_level(3, ladder, 60000, 100, 200, 100, 0.8) == 2   # too bright
    assert LL.next_level(3, ladder, 50, 5, 200, 100, 0.8) == 4        # too dim
    assert LL.next_level(3, ladder, 5000, 500, 200, 100, 0.8) == 3    # fine
    assert LL.next_level(0, ladder, 36863, 0, 100, 100, 0.8) == 0     # floor
    assert LL.next_level(6, ladder, 0, 0, 600, 100, 0.8) == 6         # ceiling


def test_auto_gain_converges_without_oscillation():
    """Simulate a constant light level across 8 decades; the controller must settle."""
    for photons in (0.01, 0.1, 1, 10, 1e2, 1e3, 1e4, 1e5):
        level, history = 1, []
        for _ in range(20):
            g, t = LL.FULL_LADDER[level]
            mc = LL.max_count(t)
            full = min(mc, int(photons * g * t / 100))
            level = LL.next_level(level, LL.FULL_LADDER, full, full // 5, t, 100, 0.8)
            history.append(level)
        assert len(set(history[-5:])) == 1, (photons, history)


def test_lux_matches_adafruit_driver_formula():
    # Values from the first bench reading (25x, 100 ms): driver reported 5.555328.
    assert LL.lux(57, 14, 25, 100) == pytest.approx(5.555328, rel=1e-6)


def test_validate_config():
    LL.validate_config(base_config())
    with pytest.raises(ValueError):
        LL.validate_config(base_config(max_integration_ms=600, interval_s=0.5))
    with pytest.raises(ValueError):
        LL.validate_config(base_config(sensors=[{"id": "L1", "channel": 0},
                                                {"id": "L2", "channel": 0}]))
    with pytest.raises(ValueError):
        LL.validate_config(base_config(box_id="BOX,1"))
    with pytest.raises(ValueError):
        LL.validate_config(base_config(auto_gain=False, fixed_gain=3))
