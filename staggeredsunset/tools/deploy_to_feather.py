"""Upload the staggeredsunset firmware to a Feather ESP32 V2 over USB serial.

The ESP32 Feather has no CIRCUITPY drive, so files are written through CircuitPython's
raw REPL and verified with a CRC32 read-back. Uploading interrupts the running program;
it restarts automatically at the end.

Usage (from the repo root):
    python staggeredsunset/tools/deploy_to_feather.py --port COM3
    python staggeredsunset/tools/deploy_to_feather.py --port COM3 --config staggeredsunset/feather/config.json
    python staggeredsunset/tools/deploy_to_feather.py --port COM3 --monitor 20

By default only code.py and lib/*.py are uploaded. Each box keeps its own /config.json
(box ID etc.), which is uploaded only when you pass --config.
"""

import argparse
import base64
import sys
import time
import zlib
from pathlib import Path

import serial

FEATHER_DIR = Path(__file__).resolve().parent.parent / "feather"
CHUNK = 192          # bytes of file data per write statement
SEND_SLICE = 64      # bytes per serial write; the ESP32's input buffer is small


class RawRepl:
    def __init__(self, port):
        self.s = serial.Serial()
        self.s.port = port
        self.s.baudrate = 115200
        self.s.timeout = 0.2
        # Keep DTR/RTS released: on this board they are wired to reset/boot.
        self.s.dtr = False
        self.s.rts = False
        self.s.open()

    def _read_until(self, marker, timeout):
        buf = b""
        end = time.time() + timeout
        while time.time() < end:
            buf += self.s.read(4096)
            if marker in buf:
                return buf
        raise TimeoutError(f"timed out waiting for {marker!r}; got {buf[-300:]!r}")

    def enter(self):
        for _ in range(3):
            self.s.write(b"\r\x03")
            time.sleep(0.3)
        self.s.write(b"\r")              # "Press any key to enter the REPL"
        time.sleep(0.5)
        self.s.reset_input_buffer()
        self.s.write(b"\x01")            # Ctrl-A: raw REPL
        self._read_until(b"raw REPL; CTRL-B to exit\r\n>", 5)

    def exec(self, code, timeout=10):
        data = code.encode()
        for i in range(0, len(data), SEND_SLICE):
            self.s.write(data[i:i + SEND_SLICE])
            time.sleep(0.01)
        self.s.write(b"\x04")
        out = self._read_until(b"\x04>", timeout)
        # Response is: OK <stdout> \x04 <stderr> \x04>
        if not out.startswith(b"OK"):
            raise RuntimeError(f"raw REPL rejected code: {out[:200]!r}")
        stdout, _, rest = out[2:].partition(b"\x04")
        stderr = rest[:-2] if rest.endswith(b"\x04>") else rest
        if stderr.strip():
            raise RuntimeError(stderr.decode(errors="replace"))
        return stdout.decode(errors="replace")

    def put(self, local, remote):
        data = Path(local).read_bytes()
        self.exec(f"import binascii\nf = open({remote!r}, 'wb')")
        try:
            for i in range(0, len(data), CHUNK):
                b64 = base64.b64encode(data[i:i + CHUNK]).decode()
                self.exec(f"f.write(binascii.a2b_base64({b64!r}))")
        finally:
            self.exec("f.close()")
        out = self.exec(f"d = open({remote!r}, 'rb').read()\nprint(len(d), binascii.crc32(d))")
        size, crc = (int(x) for x in out.split())
        if (size, crc & 0xFFFFFFFF) != (len(data), zlib.crc32(data)):
            raise RuntimeError(f"verification failed for {remote}")
        print(f"  {remote:<28} {len(data):>6} bytes  verified")

    def soft_reboot(self):
        self.s.write(b"\x02")            # Ctrl-B: leave raw REPL
        time.sleep(0.2)
        self.s.write(b"\x04")            # Ctrl-D: soft reboot -> runs code.py

    def close(self):
        self.s.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--port", required=True, help="Serial port, e.g. COM3")
    ap.add_argument("--config", help="Local config.json to install as /config.json")
    ap.add_argument("--monitor", type=float, default=0,
                    help="After restarting, print the board's output for this many seconds")
    args = ap.parse_args()

    files = [(FEATHER_DIR / "code.py", "/code.py")]
    files += [(p, f"/lib/{p.name}") for p in sorted((FEATHER_DIR / "lib").glob("*.py"))]
    if args.config:
        files.append((Path(args.config), "/config.json"))

    repl = RawRepl(args.port)
    try:
        print(f"Connecting to {args.port} ...")
        repl.enter()
        repl.exec("import os\n'lib' in os.listdir('/') or os.mkdir('/lib')")
        # Upload code.py last so a half-finished upload never runs with stale libraries.
        ordered = [f for f in files if f[1] != "/code.py"] + [files[0]]
        for local, remote in ordered:
            repl.put(local, remote)
        if not args.config:
            has_cfg = "config.json" in repl.exec("import os\nprint(os.listdir('/'))")
            if not has_cfg:
                print("  NOTE: no /config.json on the board; it will run on built-in "
                      "defaults (box_id BOX0). Use --config to install one.")
        print("Restarting board ...")
        repl.soft_reboot()
        if args.monitor:
            end = time.time() + args.monitor
            while time.time() < end:
                line = repl.s.readline()
                if line:
                    # Bytes, not str: the CircuitPython banner contains an emoji that
                    # the default Windows console encoding cannot print.
                    sys.stdout.buffer.write(line)
                    sys.stdout.flush()
    finally:
        repl.close()


if __name__ == "__main__":
    main()
