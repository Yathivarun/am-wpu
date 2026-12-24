from types import SimpleNamespace

from wpu_client import monitor
from wpu_client.config.settings import MonitorConfig, Settings


def test_alerts_report_changes_only():
    a = monitor.Alerts()
    assert a.update({"temp_warn": "hot", "disk_low": None}) == [("ALERT", "hot")]
    assert a.update({"temp_warn": "hot", "disk_low": None}) == []
    assert a.update({"temp_warn": None, "disk_low": None}) == [("CLEARED", "hot")]


def test_conditions():
    cfg = MonitorConfig()
    row = {
        "temp_c": 81.2,
        "throttled": 1,
        "freq_capped": 0,
        "under_voltage": 0,
        "disk_free_gb": 1.5,
        "mem_used_pct": 50,
        "unit": "slideshow-demo",
        "sketch_ok": 0,
    }
    c = monitor.conditions(row, cfg)
    assert c["temp_alert"] and not c["temp_warn"]
    assert c["throttled"] and not c["under_voltage"]
    assert c["disk_low"] and not c["mem_high"]
    assert c["sketch_down"] and not c["no_unit"]
    quiet = monitor.conditions(
        {
            "temp_c": 60,
            "disk_free_gb": 20,
            "mem_used_pct": 40,
            "unit": "slideshow-server",
            "sketch_ok": None,
            "throttled": "",
            "under_voltage": "",
        },
        cfg,
    )
    assert not any(quiet.values())


def test_scan_log():
    lines = [
        "2026 - x - INFO - Demo enrol done: demo-20261221-1, 10 character art(s), "
        "gender male (estimated), 8.4s",
        "2026 - x - ERROR - Demo enrol failed after 60.1s: HTTP 503: not ready",
        "2026 - x - ERROR - camera hiccup",
        "Traceback (most recent call last):",
        "2026 - x - INFO - nothing",
    ]
    out = monitor.scan_log(lines)
    assert out["done"] == [("demo-20261221-1", 8.4)]
    assert out["failed"][0][0] == 60.1 and "503" in out["failed"][0][1]
    assert out["errors"] == 2


def test_monitor_step_writes_csv_and_events(tmp_path, monkeypatch):
    s = Settings()
    s.monitor.dir = str(tmp_path / "mon")
    s.services.face_recognition.capture_store.dir = str(tmp_path / "cap")
    fake = {
        "t": 1.0,
        "local": "10:00:00",
        "temp_c": 76.0,
        "unit": "slideshow-demo",
        "restarts": 0,
        "throttled": 0,
        "freq_capped": 0,
        "under_voltage": 0,
        "disk_free_gb": 10,
        "mem_used_pct": 30,
    }
    monkeypatch.setattr(monitor.telemetry, "sample_row", lambda app: dict(fake))
    monkeypatch.setattr(monitor, "_journal", lambda a, b: [])
    m = monitor.Monitor(s)
    m._sketch_status = lambda unit, now: (1, 12)
    m.step()
    fake.update(temp_c=60.0, restarts=1)
    m.step()
    csvs = list((tmp_path / "mon").glob("*.csv"))
    assert len(csvs) == 1 and len(csvs[0].read_text().splitlines()) == 3
    ev = (tmp_path / "mon" / "events.log").read_text()
    assert "temperature 76.0" in ev and "CLEARED" in ev and "restarted" in ev
    st = m.status()
    assert st["peaks_today"]["temp_c"]["value"] == 76.0 and st["latest"]["sketch_ok"] == 1
    assert "WPU monitor" in monitor.render_html(st)


def test_sketch_check_only_in_demo():
    s = Settings()
    m = monitor.Monitor.__new__(monitor.Monitor)
    m.settings, m.cfg, m._sketch = s, s.monitor, (None, None, 0.0)
    assert m._sketch_status("slideshow-server", 100.0) == (None, None)


def test_units_include_demo():
    from wpu_client import health
    from wpu_client.sitetest import system

    assert "slideshow-demo.service" in system.UNITS.values()
    assert "slideshow-demo.service" in health.UNITS
    assert SimpleNamespace  # keep import used


def test_clock_condition():
    cfg = MonitorConfig()
    assert monitor.conditions({"clock_synced": 0, "unit": "slideshow-demo"}, cfg)["clock"]
    assert not monitor.conditions({"clock_synced": 1, "unit": "slideshow-demo"}, cfg)["clock"]
    assert not monitor.conditions({"clock_synced": None, "unit": "slideshow-demo"}, cfg)["clock"]
