"""Hardware monitor: runs beside any mode, for long unattended runs (site tests, demos).

    python -m wpu_client.monitor            run (what wpu-monitor.service does)
    python -m wpu_client.monitor --once     print one sample as JSON and exit

Independent of the slideshow units: it never opens the camera or the screen, so it runs
whether the Pi is in server, demo, diagnostic or slideshow-only mode, or none, and keeps
running across mode switches and app restarts.

Every `interval_s` it samples what the site-test telemetry samples (SoC temperature,
throttling and under-voltage flags, CPU clock and load, memory, the app's own memory and
CPU, disk, fan, active unit and its restart count) plus:

    sketch_ok / sketch_ms   demo mode: does demo_service_url answer /healthz, and how fast
    captures_gb             size of the capture store (refreshed every few minutes)
    enrol_done / enrol_failed / app_errors   counts today, from the app's journal

Written to <dir>/ (config `monitor`, default data/monitor/):

    YYYYMMDD.csv   one row per sample, one file per day, kept `keep_days` days
    events.log     state changes only: an alert raised, an alert cleared, a mode switch,
                   an app restart, each demo enrolment done or failed

and served read-only at http://<pi>:<http_port>/ (status page, refreshes itself),
/status.json, /today.csv and /events.

Nothing here may stop the loop: a failed sample is logged and the next one taken.
"""

import argparse
import csv
import html
import json
import logging
import os
import re
import shutil
import subprocess
import threading
import time
from collections import deque
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional

import psutil

from wpu_client.paths import PROJECT_ROOT
from wpu_client.sitetest import system, telemetry

logger = logging.getLogger("wpu_client.monitor")

EXTRA_FIELDS = [
    "clock_synced",
    "sketch_ok",
    "sketch_ms",
    "captures_gb",
    "enrol_done",
    "enrol_failed",
    "app_errors",
]
FIELDS = telemetry.FIELDS + EXTRA_FIELDS
SKETCH_EVERY_S = 30.0
CAPTURES_EVERY_S = 300.0
JOURNAL_EVERY_S = 30.0

_ENROL_DONE = re.compile(r"Demo enrol done: (\S+?),.*?(\d+(?:\.\d+)?)s$")
_ENROL_FAILED = re.compile(r"Demo enrol failed after (\d+(?:\.\d+)?)s: (.*)$")
_ERROR = re.compile(r" - ERROR - |Traceback \(most recent call last\)")


def _resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


# ── alerts ──────────────────────────────────────────────────────────────


class Alerts:
    """Conditions that are either on or off; only their changes are reported."""

    def __init__(self):
        self.active: dict[str, str] = {}

    def update(self, conditions: dict[str, Optional[str]]) -> list[tuple[str, str]]:
        """conditions: name -> message while it holds, None when it does not.
        Returns the (level, message) events for what changed."""
        out = []
        for name, msg in conditions.items():
            if msg and name not in self.active:
                self.active[name] = msg
                out.append(("ALERT", msg))
            elif not msg and name in self.active:
                out.append(("CLEARED", self.active.pop(name)))
            elif msg:
                self.active[name] = msg
        return out


def conditions(row: dict, cfg) -> dict[str, Optional[str]]:
    """The alert conditions for one sample row."""

    def num(key):
        try:
            return float(row.get(key))
        except (TypeError, ValueError):
            return None

    temp, disk, mem = num("temp_c"), num("disk_free_gb"), num("mem_used_pct")
    return {
        "temp_alert": f"temperature {temp:.1f} °C (≥ {cfg.temp_alert_c:g})"
        if temp is not None and temp >= cfg.temp_alert_c
        else None,
        "temp_warn": f"temperature {temp:.1f} °C (≥ {cfg.temp_warn_c:g})"
        if temp is not None and cfg.temp_warn_c <= temp < cfg.temp_alert_c
        else None,
        "throttled": "CPU throttled / frequency capped now"
        if row.get("throttled") == 1 or row.get("freq_capped") == 1
        else None,
        "under_voltage": "under-voltage now (power supply or cable)"
        if row.get("under_voltage") == 1
        else None,
        "disk_low": f"disk free {disk:.1f} GB (< {cfg.disk_warn_gb:g})"
        if disk is not None and disk < cfg.disk_warn_gb
        else None,
        "mem_high": f"memory {mem:.0f} % used (≥ {cfg.mem_warn_pct:g})"
        if mem is not None and mem >= cfg.mem_warn_pct
        else None,
        "no_unit": "no slideshow unit running" if row.get("unit") in (None, "", "none") else None,
        "sketch_down": "sketch server not answering (demo mode)" if row.get("sketch_ok") == 0 else None,
        "clock": "clock not synchronised (no time server): timestamps may be wrong"
        if row.get("clock_synced") == 0
        else None,
    }


# ── journal ─────────────────────────────────────────────────────────────


def scan_log(lines: list[str]) -> dict:
    """Demo enrolments and error lines in a batch of app log lines."""
    out = {"done": [], "failed": [], "errors": 0}
    for line in lines:
        m = _ENROL_DONE.search(line)
        if m:
            out["done"].append((m.group(1), float(m.group(2))))
            continue
        m = _ENROL_FAILED.search(line)
        if m:
            out["failed"].append((float(m.group(1)), m.group(2)[:200]))
            continue
        if _ERROR.search(line):
            out["errors"] += 1
    return out


def _journal(since: float, until: float) -> list[str]:
    if not shutil.which("journalctl"):
        return []
    cmd = ["journalctl", "--since", f"@{int(since)}", "--until", f"@{int(until)}", "-o", "cat", "--no-pager"]
    for unit in system.UNITS.values():
        cmd += ["-u", unit]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        return res.stdout.splitlines() if res.returncode == 0 else []
    except (OSError, subprocess.TimeoutExpired):
        return []


# ── the monitor ─────────────────────────────────────────────────────────


def clock_synced() -> Optional[int]:
    """1 if systemd says the clock is NTP-synchronised, 0 if not, None if unknown.
    A site without internet never syncs: timestamps then drift from the real time."""
    try:
        out = subprocess.run(
            ["timedatectl", "show", "-p", "NTPSynchronized", "--value"],
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return None
    return {"yes": 1, "no": 0}.get(out)


def _dir_gb(path: Path) -> Optional[float]:
    if not path.exists():
        return 0.0
    total = 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return round(total / 1e9, 2)


class Monitor:
    def __init__(self, settings):
        self.settings = settings
        self.cfg = settings.monitor
        self.dir = _resolve(self.cfg.dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.app = telemetry._AppProc()
        self.alerts = Alerts()
        self.lock = threading.Lock()
        self.latest: dict = {}
        self.recent_events: deque = deque(maxlen=200)
        self.day = ""
        self.peaks: dict = {}
        self.counts = {"enrol_done": 0, "enrol_failed": 0, "app_errors": 0, "enrol_seconds": []}
        self._last_unit: Optional[str] = None
        self._last_restarts: Optional[int] = None
        self._sketch = (None, None, 0.0)  # ok, ms, checked at
        self._captures = (None, 0.0)  # gb, checked at
        self._clock_state = (None, 0.0)  # synced, checked at
        self._journal_at = time.time()
        self._csv = None
        self._writer = None
        psutil.cpu_percent(None)

    # events
    def event(self, level: str, msg: str) -> None:
        line = f"{datetime.now():%Y-%m-%d %H:%M:%S} {level:7s} {msg}"
        with self.lock:
            self.recent_events.append(line)
        with open(self.dir / "events.log", "a") as f:
            f.write(line + "\n")
        (logger.warning if level == "ALERT" else logger.info)("%s %s", level, msg)

    # extra fields
    def _sketch_status(self, unit: str, now: float):
        ok, ms, at = self._sketch
        fr = self.settings.services.face_recognition
        if not (self.cfg.check_sketch_server and unit == "slideshow-demo" and fr.demo_service_url):
            return None, None
        if now - at >= SKETCH_EVERY_S:
            import httpx

            t0 = time.time()
            try:
                r = httpx.get(str(fr.demo_service_url).rstrip("/") + "/healthz", timeout=5)
                ok, ms = int(r.status_code == 200), round((time.time() - t0) * 1000)
            except Exception:
                ok, ms = 0, None
            self._sketch = (ok, ms, now)
        return ok, ms

    def _clock(self, now: float):
        synced, at = self._clock_state
        if now - at >= CAPTURES_EVERY_S or at == 0.0:
            synced = clock_synced()
            self._clock_state = (synced, now)
        return synced

    def _captures_gb(self, now: float):
        gb, at = self._captures
        cs = self.settings.services.face_recognition.capture_store
        if now - at >= CAPTURES_EVERY_S or gb is None:
            gb = _dir_gb(_resolve(cs.dir))
            self._captures = (gb, now)
        return gb

    def _scan_journal(self, now: float) -> None:
        if now - self._journal_at < JOURNAL_EVERY_S:
            return
        found = scan_log(_journal(self._journal_at, now))
        self._journal_at = now
        for slug, secs in found["done"]:
            self.counts["enrol_done"] += 1
            self.counts["enrol_seconds"].append(secs)
            self.event("INFO", f"demo enrol done: {slug} in {secs:.1f}s")
        for secs, why in found["failed"]:
            self.counts["enrol_failed"] += 1
            self.event("WARN", f"demo enrol failed after {secs:.1f}s: {why}")
        if found["errors"]:
            self.counts["app_errors"] += found["errors"]

    # one sample
    def sample(self) -> dict:
        now = time.time()
        row = telemetry.sample_row(self.app)
        unit = row.get("unit")
        row["sketch_ok"], row["sketch_ms"] = self._sketch_status(unit, now)
        row["captures_gb"] = self._captures_gb(now)
        row["clock_synced"] = self._clock(now)
        self._scan_journal(now)
        row["enrol_done"] = self.counts["enrol_done"]
        row["enrol_failed"] = self.counts["enrol_failed"]
        row["app_errors"] = self.counts["app_errors"]
        return row

    def _rotate(self) -> None:
        day = datetime.now().strftime("%Y%m%d")
        if day == self.day and self._csv:
            return
        if self._csv:
            self._csv.close()
        if self.day:  # a new day: counters and peaks start again
            self.counts = {"enrol_done": 0, "enrol_failed": 0, "app_errors": 0, "enrol_seconds": []}
            self.peaks = {}
        self.day = day
        path = self.dir / f"{day}.csv"
        new = not path.exists()
        self._csv = open(path, "a", newline="")
        self._writer = csv.DictWriter(self._csv, fieldnames=FIELDS, extrasaction="ignore")
        if new:
            self._writer.writeheader()
        cutoff = (datetime.now() - timedelta(days=self.cfg.keep_days)).strftime("%Y%m%d")
        for old in self.dir.glob("[0-9]" * 8 + ".csv"):
            if old.stem < cutoff:
                old.unlink(missing_ok=True)

    def _track(self, row: dict) -> None:
        unit = row.get("unit")
        if unit != self._last_unit:
            if self._last_unit is not None:
                self.event("INFO", f"mode: {self._last_unit} -> {unit}")
            self._last_unit = unit
            self._last_restarts = None
        try:
            restarts = int(row.get("restarts"))
        except (TypeError, ValueError):
            restarts = None
        if restarts is not None and self._last_restarts is not None and restarts > self._last_restarts:
            self.event(
                "ALERT", f"app ({unit}) restarted ({restarts - self._last_restarts}x; {restarts} since boot)"
            )
        self._last_restarts = restarts
        for level, msg in self.alerts.update(conditions(row, self.cfg)):
            self.event(level, msg)
        for key in ("temp_c", "cpu_pct", "mem_used_pct", "app_rss_mb", "load1"):
            try:
                v = float(row[key])
            except (KeyError, TypeError, ValueError):
                continue
            if v > self.peaks.get(key, (float("-inf"), ""))[0]:
                self.peaks[key] = (v, row.get("local", ""))
        if row.get("throttle_occurred") == 1:
            self.peaks["throttle_occurred_since_boot"] = (1, row.get("local", ""))
        if row.get("uv_occurred") == 1:
            self.peaks["under_voltage_since_boot"] = (1, row.get("local", ""))

    def step(self) -> dict:
        self._rotate()
        row = self.sample()
        self._writer.writerow(row)
        self._csv.flush()
        self._track(row)
        with self.lock:
            self.latest = row
        return row

    def run(self, stop: threading.Event) -> None:
        self.event("INFO", f"monitor started (every {self.cfg.interval_s:g}s, files in {self.dir})")
        while not stop.is_set():
            t0 = time.time()
            try:
                self.step()
            except Exception as e:  # a bad sample must not end a day-long log
                logger.exception("monitor sample failed: %s", e)
            stop.wait(max(1.0, self.cfg.interval_s - (time.time() - t0)))
        if self._csv:
            self._csv.close()

    # status
    def status(self) -> dict:
        with self.lock:
            secs = self.counts["enrol_seconds"]
            return {
                "now": datetime.now().isoformat(timespec="seconds"),
                "latest": dict(self.latest),
                "alerts": dict(self.alerts.active),
                "peaks_today": {k: {"value": v, "at": at} for k, (v, at) in self.peaks.items()},
                "today": {
                    "enrol_done": self.counts["enrol_done"],
                    "enrol_failed": self.counts["enrol_failed"],
                    "enrol_seconds_mean": round(sum(secs) / len(secs), 1) if secs else None,
                    "enrol_seconds_max": max(secs) if secs else None,
                    "app_errors": self.counts["app_errors"],
                },
                "events": list(self.recent_events)[-30:],
            }


# ── status page ─────────────────────────────────────────────────────────


def _shown(v) -> str:
    return "-" if v is None or v == "" else str(v)


def render_html(st: dict) -> str:
    row = st["latest"]
    alerts = st["alerts"]
    colour = "#b00020" if alerts else "#1b5e20"
    show = [
        ("mode", row.get("unit")),
        ("temperature °C", row.get("temp_c")),
        ("CPU %", row.get("cpu_pct")),
        ("load (1 min)", row.get("load1")),
        ("CPU MHz", row.get("arm_mhz")),
        ("memory %", row.get("mem_used_pct")),
        ("app memory MB", row.get("app_rss_mb")),
        ("app CPU %", row.get("app_cpu_pct")),
        ("disk free GB", row.get("disk_free_gb")),
        ("fan rpm", row.get("fan_rpm")),
        ("throttle flags", row.get("throttled_hex")),
        ("app restarts", row.get("restarts")),
        ("sketch server", {1: "ok", 0: "DOWN"}.get(row.get("sketch_ok"), "-")),
        ("sketch ms", row.get("sketch_ms")),
        ("captures GB", row.get("captures_gb")),
    ]
    cells = "".join(
        f"<tr><td>{html.escape(k)}</td><td><b>{html.escape(_shown(v))}</b></td></tr>" for k, v in show
    )
    peaks = "".join(
        f"<tr><td>{html.escape(k)}</td><td>{v['value']}</td><td>{html.escape(str(v['at']))}</td></tr>"
        for k, v in st["peaks_today"].items()
    )
    today = "".join(
        f"<tr><td>{html.escape(k)}</td><td>{v if v is not None else '-'}</td></tr>"
        for k, v in st["today"].items()
    )
    alert_html = "".join(f"<li>{html.escape(m)}</li>" for m in alerts.values()) or "<li>none</li>"
    events = html.escape("\n".join(reversed(st["events"])))
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><meta http-equiv="refresh" content="10">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>WPU monitor</title>
<style>body{{font-family:system-ui,sans-serif;margin:16px;max-width:900px}}td{{padding:2px 12px 2px 0}}
h2{{margin:18px 0 6px}}pre{{background:#f4f4f4;padding:8px;white-space:pre-wrap}}
.a{{color:{colour}}}</style></head>
<body><h1>WPU monitor <small>{html.escape(st["now"])}</small></h1>
<h2 class="a">Alerts</h2><ul class="a">{alert_html}</ul>
<h2>Now</h2><table>{cells}</table>
<h2>Today</h2><table>{today}</table>
<h2>Peaks today</h2><table>{peaks}</table>
<h2>Events</h2><pre>{events}</pre>
<p><a href="/status.json">status.json</a> · <a href="/today.csv">today.csv</a> ·
<a href="/events">events log</a></p>
</body></html>"""


def serve(monitor: Monitor, port: int) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, body: bytes, ctype: str):
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802
            path = self.path.split("?")[0]
            try:
                if path in ("/", "/index.html"):
                    self._send(render_html(monitor.status()).encode(), "text/html; charset=utf-8")
                elif path == "/status.json":
                    self._send(json.dumps(monitor.status(), indent=1).encode(), "application/json")
                elif path == "/today.csv":
                    p = monitor.dir / f"{datetime.now():%Y%m%d}.csv"
                    self._send(p.read_bytes() if p.exists() else b"", "text/csv")
                elif path == "/events":
                    p = monitor.dir / "events.log"
                    self._send(p.read_bytes()[-200_000:] if p.exists() else b"", "text/plain; charset=utf-8")
                else:
                    self.send_error(404)
            except Exception as e:  # noqa: BLE001
                self.send_error(500, str(e)[:100])

    httpd = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    threading.Thread(target=httpd.serve_forever, name="monitor-http", daemon=True).start()
    return httpd


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="WPU hardware monitor (runs beside any mode)")
    ap.add_argument("--once", action="store_true", help="print one sample as JSON and exit")
    ap.add_argument("--config", help="config file (default config/config.yaml)")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - monitor - %(levelname)s - %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # one line per sketch-server check otherwise
    from wpu_client.config.settings import Settings

    settings = Settings.load(a.config)
    mon = Monitor(settings)
    if a.once:
        mon.sample()
        time.sleep(1)
        print(json.dumps(mon.sample(), indent=1))
        return 0
    if not settings.monitor.enabled:
        logger.info("monitor disabled in config (monitor.enabled: false); exiting")
        return 0
    if settings.monitor.http_port:
        try:
            serve(mon, settings.monitor.http_port)
            logger.info("status page on port %d", settings.monitor.http_port)
        except OSError as e:
            logger.error("status page not started (port %d): %s", settings.monitor.http_port, e)
    stop = threading.Event()
    import signal

    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    mon.run(stop)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
