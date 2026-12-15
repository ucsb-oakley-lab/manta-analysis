"""staggeredsunset light-logger firmware.

Hardware: Adafruit Feather ESP32 V2 (#5400) -> PCA9548 I2C multiplexer (#5626)
          -> TSL2591 light sensors (#1980), one per multiplexer channel.
Runtime:  CircuitPython 11.x. Needs /lib/adafruit_tca9548a.py and /lib/lightlogic.py
          (adafruit_bus_device is built into the firmware). Settings live in
          /config.json; see staggeredsunset/feather/config.json in the repo.

Every sampling cycle (default once per second):
  1. All sensors start a fresh integration at the same moment (their integration
     windows run in parallel, not one after another).
  2. Each sensor is read as soon as it reports a completed integration.
  3. One CSV line per sensor is printed to the USB serial port.

Serial output (115200 baud). Lines starting with '#' are metadata, 'D,' lines are data:
  #HELLO / #CONFIG / #COLUMNS   repeated at startup and every header_every_s seconds
  #ERR ... / #WARN ...          problems (the matching D line carries status ERROR)
  D,box_id,seq,t_start_ms,sensor_id,channel,full,ir,gain_x,integration_ms,level,lux,status

  t_start_ms is the board's monotonic clock (ms) when the integration started. The PC
  logger adds wall-clock timestamps; t_start_ms gives drift-free spacing between samples.
  lux is blank unless status is OK. full and ir are always the raw counts.
"""

import json
import os
import time

import board
import digitalio
import microcontroller
import neopixel_write
from adafruit_bus_device.i2c_device import I2CDevice

import adafruit_tca9548a
import lightlogic as LL

FIRMWARE_VERSION = "1.0.0"
CONFIG_PATH = "/config.json"

DEFAULT_CONFIG = {
    "box_id": "BOX0",
    "sensors": [
        {"id": "L1", "channel": 0},
        {"id": "L2", "channel": 1},
        {"id": "L3", "channel": 2},
    ],
    "interval_s": 1.0,
    "auto_gain": True,
    "fixed_gain": 428,
    "fixed_integration_ms": 200,
    "max_integration_ms": 600,
    "low_counts": 100,
    "high_fraction": 0.8,
    "dark_threshold_counts": 10,
    "header_every_s": 60,
    "watchdog_s": 15,
    "reset_after_failed_cycles": 60,
}

COLUMNS = ("D,box_id,seq,t_start_ms,sensor_id,channel,full,ir,gain_x,"
           "integration_ms,level,lux,status")

# TSL2591 registers (ams datasheet). Command byte = 0xA0 | register.
_ADDR = 0x29
_CMD = 0xA0
_REG_ENABLE = 0x00
_REG_CONTROL = 0x01
_REG_ID = 0x12
_REG_STATUS = 0x13
_REG_C0DATAL = 0x14
_ENABLE_PON = 0x01
_ENABLE_AEN = 0x02
_STATUS_AVALID = 0x01

_keep = []  # pin objects that must stay alive to hold the LEDs off
_wdt = None


def now_ms():
    # monotonic_ns is exact integer time; float monotonic() loses precision after hours.
    return time.monotonic_ns() // 1000000


def meta(kind, text):
    print("#" + kind + " " + text)


class TSL2591:
    """Minimal register-level driver.

    The Adafruit adafruit_tsl2591 driver reads whatever result the free-running sensor
    last produced. For timing-critical science we instead restart integration on
    demand (start()), wait for the AVALID flag, and read both channels in a single
    I2C transaction so they come from the same integration cycle.
    """

    def __init__(self, i2c):
        self._dev = I2CDevice(i2c, _ADDR)
        self._buf = bytearray(5)
        if self._read8(_REG_ID) != 0x50:
            raise RuntimeError("device at 0x29 is not a TSL2591")
        self._write8(_REG_ENABLE, _ENABLE_PON)

    def _write8(self, reg, val):
        self._buf[0] = _CMD | reg
        self._buf[1] = val & 0xFF
        with self._dev as d:
            d.write(self._buf, end=2)

    def _read8(self, reg):
        self._buf[0] = _CMD | reg
        with self._dev as d:
            d.write_then_readinto(self._buf, self._buf, out_end=1, in_start=1, in_end=2)
        return self._buf[1]

    def start(self, gain_x, integration_ms):
        """Abort any running integration, apply settings, begin a fresh one."""
        self._write8(_REG_ENABLE, _ENABLE_PON)  # AEN off: stop the ADC, clear AVALID
        self._write8(_REG_CONTROL, LL.control_byte(gain_x, integration_ms))
        self._write8(_REG_ENABLE, _ENABLE_PON | _ENABLE_AEN)

    def ready(self):
        return bool(self._read8(_REG_STATUS) & _STATUS_AVALID)

    def read_raw(self):
        """(full, ir) from one 4-byte burst read starting at C0DATAL."""
        self._buf[0] = _CMD | _REG_C0DATAL
        with self._dev as d:
            d.write_then_readinto(self._buf, self._buf, out_end=1, in_start=1, in_end=5)
        b = self._buf
        return b[1] | (b[2] << 8), b[3] | (b[4] << 8)

    def stop(self):
        self._write8(_REG_ENABLE, _ENABLE_PON)


class Sensor:
    def __init__(self, sid, channel, mux_channel, cfg, ladder):
        self.id = sid
        self.channel = channel
        self.bus = mux_channel
        self.cfg = cfg
        self.ladder = ladder
        self.level = 1 if len(ladder) > 1 else 0
        self.dev = None
        self.retry_at = 0
        self.t_start = None
        self.deadline = None
        self.used = None

    def setting(self):
        if self.cfg["auto_gain"]:
            return self.ladder[self.level]
        return self.cfg["fixed_gain"], self.cfg["fixed_integration_ms"]

    def try_init(self, t):
        if self.dev is not None or t < self.retry_at:
            return
        try:
            self.dev = TSL2591(self.bus)
            meta("INFO", "sensor %s (channel %d) initialized" % (self.id, self.channel))
        except (OSError, RuntimeError, ValueError) as e:
            self.fail("init failed: %r" % (e,), t)

    def fail(self, why, t=None):
        self.dev = None
        self.retry_at = (t if t is not None else now_ms()) + 2000
        meta("ERR", "sensor %s (channel %d): %s" % (self.id, self.channel, why))


def load_config():
    cfg = dict(DEFAULT_CONFIG)
    try:
        with open(CONFIG_PATH) as f:
            user = json.load(f)
        unknown = [k for k in user if k not in DEFAULT_CONFIG]
        if unknown:
            raise ValueError("unknown config keys: %s" % ", ".join(unknown))
        cfg.update(user)
        LL.validate_config(cfg)
        return cfg, None
    except (OSError, ValueError) as e:
        return dict(DEFAULT_CONFIG), "%s unusable (%r); running on built-in defaults" % (
            CONFIG_PATH, e)


def leds_off():
    """Turn off the onboard NeoPixel and red LED (pin 13) and stop CircuitPython from
    using the NeoPixel as a status light. The orange charge LED and the sensor/mux
    power LEDs are hardware-controlled; see the README."""
    try:
        import supervisor
        supervisor.runtime.rgb_status_brightness = 0
    except (ImportError, AttributeError, ValueError):
        pass
    for name in ("NEOPIXEL", "LED"):
        pin_id = getattr(board, name, None)
        if pin_id is None:
            continue
        try:
            pin = digitalio.DigitalInOut(pin_id)
            pin.direction = digitalio.Direction.OUTPUT
            pin.value = False
            if name == "NEOPIXEL":
                neopixel_write.neopixel_write(pin, bytearray(3))
            _keep.append(pin)
        except (ValueError, RuntimeError) as e:
            meta("WARN", "could not turn off %s: %r" % (name, e))


def start_watchdog(seconds):
    global _wdt
    if not seconds:
        return
    try:
        from watchdog import WatchDogMode
        w = microcontroller.watchdog
        w.timeout = seconds
        w.mode = WatchDogMode.RESET
        w.feed()
        _wdt = w
    except Exception as e:  # watchdog support varies by port; logging is enough
        meta("WARN", "watchdog unavailable: %r" % (e,))


def stop_watchdog():
    global _wdt
    if _wdt is not None:
        try:
            _wdt.deinit()
        except Exception:
            pass
        _wdt = None


def feed():
    if _wdt is not None:
        _wdt.feed()


def print_headers(cfg, cfg_err):
    try:
        uid = "".join("%02x" % b for b in microcontroller.cpu.uid)
    except AttributeError:
        uid = "unknown"
    meta("HELLO", "firmware=staggeredsunset-%s circuitpython=%s board=%s uid=%s box=%s"
         % (FIRMWARE_VERSION, os.uname().version.split(" ")[0], board.board_id, uid,
            cfg["box_id"]))
    if cfg_err:
        meta("ERR", cfg_err)
    meta("CONFIG", json.dumps(cfg))
    meta("COLUMNS", COLUMNS)


def emit(cfg, seq, s, gain_x, integration_ms, full, ir, status):
    lux = ""
    if status == LL.OK:
        lux = "%.6g" % LL.lux(full, ir, gain_x, integration_ms)
    print("D,%s,%d,%s,%s,%d,%s,%s,%d,%d,%d,%s,%s" % (
        cfg["box_id"], seq, "" if s.t_start is None else s.t_start, s.id, s.channel,
        "" if full is None else full, "" if ir is None else ir,
        gain_x, integration_ms, s.level, lux, status))


def run_cycle(cfg, sensors, seq):
    """One synchronized acquisition. Returns the number of sensors read successfully."""
    t = now_ms()
    active = []
    for s in sensors:
        s.t_start = None
        s.try_init(t)
        if s.dev is None:
            continue
        gain_x, integration_ms = s.setting()
        try:
            s.dev.start(gain_x, integration_ms)
            s.t_start = now_ms()
            # The datasheet integration times are nominal; allow 25% + 50 ms slack.
            s.deadline = s.t_start + integration_ms * 5 // 4 + 50
            s.used = (gain_x, integration_ms)
            active.append(s)
        except (OSError, RuntimeError) as e:
            s.fail("start failed: %r" % (e,))

    if active:
        shortest = min(s.used[1] for s in active)
        time.sleep(max(0, shortest - 5) / 1000)

    done = []
    pending = list(active)
    while pending:
        t = now_ms()
        for s in list(pending):
            gain_x, integration_ms = s.used
            try:
                if s.dev.ready():
                    full, ir = s.dev.read_raw()
                    status = LL.classify(full, ir, integration_ms,
                                         cfg["dark_threshold_counts"])
                    emit(cfg, seq, s, gain_x, integration_ms, full, ir, status)
                    if cfg["auto_gain"]:
                        s.level = LL.next_level(s.level, s.ladder, full, ir, integration_ms,
                                                cfg["low_counts"], cfg["high_fraction"])
                    pending.remove(s)
                    done.append(s)
                elif t > s.deadline:
                    s.fail("no completed integration within %d ms" % (s.deadline - s.t_start))
                    pending.remove(s)
            except (OSError, RuntimeError) as e:
                s.fail("read failed: %r" % (e,))
                pending.remove(s)
        if pending:
            time.sleep(0.005)

    # Every configured sensor gets exactly one D line per cycle, failed ones included.
    for s in sensors:
        if s not in done:
            gain_x, integration_ms = s.setting()
            emit(cfg, seq, s, gain_x, integration_ms, None, None, LL.ERROR)
    return len(done)


def main():
    cfg, cfg_err = load_config()
    leds_off()
    print_headers(cfg, cfg_err)

    i2c = board.I2C()
    # Adafruit's PCA9548 guide uses the TCA9548A driver; the chips are register-compatible.
    mux = adafruit_tca9548a.TCA9548A(i2c)
    ladder = LL.build_ladder(cfg["max_integration_ms"])
    sensors = [Sensor(sc["id"], sc["channel"], mux[sc["channel"]], cfg, ladder)
               for sc in cfg["sensors"]]

    start_watchdog(cfg["watchdog_s"])
    interval = int(cfg["interval_s"] * 1000)
    header_every = int(cfg["header_every_s"] * 1000)
    next_tick = now_ms()
    next_header = next_tick + header_every
    seq = 0
    failed_cycles = 0

    while True:
        feed()
        t = now_ms()
        if t < next_tick:
            time.sleep((next_tick - t) / 1000)
        elif t - next_tick > interval:
            missed = (t - next_tick) // interval
            meta("WARN", "fell behind schedule; skipping %d cycle(s)" % missed)
            next_tick += missed * interval

        if now_ms() >= next_header:
            print_headers(cfg, cfg_err)
            next_header += header_every

        ok = run_cycle(cfg, sensors, seq)
        seq += 1
        next_tick += interval

        failed_cycles = 0 if ok else failed_cycles + 1
        if failed_cycles >= cfg["reset_after_failed_cycles"]:
            meta("ERR", "no sensor readable for %d cycles; resetting board" % failed_cycles)
            time.sleep(0.5)
            microcontroller.reset()


try:
    main()
except KeyboardInterrupt:
    # Ctrl-C from the serial console (used when uploading files): leave a usable REPL.
    stop_watchdog()
    raise
except Exception as e:  # anything unexpected: report, then restart cleanly
    meta("FATAL", repr(e))
    time.sleep(5)
    microcontroller.reset()
