# WPU Client

A Raspberry Pi kiosk that recognises visitors and shows them personalised
slides. It runs a fullscreen GTK4 slideshow and, alongside it, an on-device
face recognition loop. When someone is recognised, the slideshow switches from
the stock images to that person's own slides; when they leave, it switches back.

## How it works

```
camera ──► YuNet detect ──► MobileFaceNet embed (512-D)
                                     │
                                     ▼
                        server /identify  (or local gallery
                                     │     in diagnostic mode)
                                     ▼
                fetch SAU cutout + character art (+ FRU cutout if sent)
                                     │
                                     ▼
                    compose onto data/base_scenes/ backgrounds
                    (or use pre-composed scenes)
                                     │
                                     ▼
                              slideshow displays
```

Every visitor is stored as two transparent PNG cutouts — **SAU** (body) and
**FRU** (face) — not as finished pictures. The Pi composes the finished slides
itself, pasting those cutouts onto local scene backgrounds, using the same
placement rules as the server's image pipeline. One person in frame uses the
`*_single` scenes; two recognised people together use the `*_duo` scenes.
Ready-made scenes can be shown instead — see `scene_source` under
[Modes](#modes).

The two cutouts are placed by different mechanics and are never mixed into the
same slide:

- **SAU** — sized by the visitor's real height (so the photo's resolution
  doesn't matter), stood on a feet-line anchor, with a soft edge and a ground
  shadow.
- **FRU** — warped onto an eye anchor (scale + rotate + translate), with a thin
  outline ring.

The server embeds each cutout's placement data (canvas size, face landmarks)
in the PNG itself, so the Pi never has to detect a face on a sketch. Cutouts
without it still compose, with the canvas estimated and eyes found by YuNet.

## Requirements

- Raspberry Pi with a camera (Pi OS Bookworm or later)
- Python 3.11+
- System packages: `python3-picamera2`, `python3-gi`, GTK 4, GStreamer
- A reachable registration server for base mode

## Installation

```bash
git clone <repo> && cd am-wpu-client
./scripts/setup.sh
```

`setup.sh` installs the system packages, creates a `--system-site-packages`
venv (so `picamera2` and `gi` resolve from apt), installs the dependencies,
verifies the three ONNX models are present, installs the three systemd units,
enables server mode on boot, and finishes with a pre-flight check.

It installs but does not *start* anything, so the camera stays free and you
can fix the config before a kiosk goes live.

Steps can be run on their own — useful when re-applying one thing, and it is
how a deploy tool drives it:

```bash
./scripts/setup.sh --list                # perms apt venv dirs models config display units sudoers enable check
./scripts/setup.sh --skip-apt            # everything but the slow half
./scripts/setup.sh config units          # just these
WPU_USER=dreamvu ./scripts/setup.sh      # when running as root; the kiosk never runs as root
```

### Zuper LED wall

The Zuper LED controller asserts no HDMI hot-plug and sends no usable EDID, so on
a stock Pi the wall goes blank after the boot splash (the KMS driver turns HDMI
off and Wayland falls back to a headless output). Set the Pi up for it:

```bash
./scripts/setup.sh --display zuper              # full setup, or only: --display zuper display units
sudo reboot
```

This switches `/boot/firmware/config.txt` to firmware KMS (`vc4-fkms-v3d`) with
hot-plug forced, the EDID ignored and 1920x1080 @ 60 Hz (original kept as
`config.txt.wpu-orig`); switches the desktop session to X11; writes all
slideshow units with the X11 environment (`GDK_BACKEND=x11`, `DISPLAY=:0`);
and sets `scale_mode: fill`. `--display hdmi` restores the boot config for an
ordinary monitor. Re-running is safe.

Power the wall and set its input to HDMI (Zuper app) **before** the Pi boots. If
the wall restarts while the Pi runs, it comes back in its own playback mode and
the Pi does not pick it up again: set it back to HDMI, then reboot the Pi, or
run `DISPLAY=:0 xrandr --output HDMI-1 --auto` over ssh.

Then create a config and point it at your server:

```bash
cp config/config.yaml.example config/config.yaml
```

### Art assets

The repo tracks the smallest set that boots a working kiosk — one background
per scene directory, three stock images, and the models. The full collection
lives on an asset host:

```bash
ASSETS_URL=http://192.168.1.10/wpu ./scripts/fetch_assets.sh
./scripts/fetch_assets.sh --verify          # what is here, what is missing
```

`ASSETS_URL` may be `http(s)://`, `rsync://`, or a plain path (a mount, a USB
stick, another checkout). Every asset is checksummed in `data/assets.manifest`;
a file already present and correct is skipped, so a re-run resumes rather than
restarts, and nothing is ever deleted.

A unit that has not fetched still runs — it composes onto the backgrounds it
has. `--check` reports the gap as `scenes WARN — N config key(s) have no
image`.

Adding art: drop it in, then regenerate the manifest and pack it for the host.

```bash
./scripts/make_assets.sh                    # manifest + wpu-assets.tar.gz
./scripts/make_assets.sh --manifest         # manifest only
```

## Configuration

`config/config.yaml`. The full annotated template is
`config/config.yaml.example`. Three keys matter per device:

| Key | What to set it to |
|---|---|
| `api_endpoint`, `wpu_endpoint`, `sau_media_endpoint` | Your server's host — all three point at the same machine |
| `model` | `mobilenet` (MobileFaceNet, 512-D). This is the only gallery the server enrols into |
| `scale_mode` | `fill` for the 6:7 production panel, `fit` for an ordinary monitor |
| `camera_fov`, `camera_fov_offset` | Camera field of view, fraction of the full sensor (default `0.49`, about half the full width), and where it sits (`[x, y]`, -1..1, 0 = centred; `y > 0` looks lower) |

`camera_fov` below 1.0 crops the sensor at full resolution (3280x2464) rather
than the binned 1640x1232 readout, so the narrower view keeps its detail: at
0.49 faces are about 2x larger in the frame, from 1606x1206 sensor pixels
(measured about 7x sharper than cropping the binned readout). Below about 0.49
the crop is smaller than the detection frame and is upscaled.
The detection frame stays 1640x1232 and the preview shows the same view.
`1.0` is the previous full view.

`model: sface` selects the 128-D embedder and queries the server's `sface`
gallery, which is empty in production — it will recognise nobody. It exists
for local diagnostic use.

## Health check

Before starting anything — and any time a unit misbehaves — ask it what is
wrong:

```bash
python main.py --check
```

```
wpu-client v1.2.0 — pre-flight — kiosk-07 — base mode

  deps     OK    numpy 1.26.4, opencv 4.11.0, onnxruntime 1.29.0, ...
  system   OK    picamera2 + gtk4 import
  models   OK    3/3 present (45 MB)
  config   OK    host=10.0.0.5:8000 model=mobilenet scale_mode=fill
  scenes   OK    sau_single 6, sau_duo 4, fru_single 9, fru_duo 4, character_single 9, character_duo 4
  server   FAIL  10.0.0.5:8000 unreachable (ConnectError: ...)
  camera   OK    imx708 claimable
  identity OK    pi-100000003d1f9d2a (from /proc/cpuinfo serial)
  logs     OK    /var/log/wpu-client
  alloy    OK    shipping journal, config /etc/alloy/config.alloy
  disk     OK    41203 MB free of 61055 MB

FAIL — 1 check(s) failed: server
```

It starts no services, opens the camera only when no unit is holding it, and
**exits 1 if any check fails** — so a fleet tool can assert on it directly.
`--json` emits the same result as a machine-readable object on stdout:

```bash
python main.py --check --json
python main.py --check --diagnostic   # checks the gallery instead of the server
```

Warnings never fail the run. They flag a unit that works but probably not as
you intended — most often a missing `config/config.yaml`, which leaves the
client on built-in defaults pointing at a hardcoded host.

## Services

Four systemd units are installed by `setup.sh`. They are mutually exclusive:
the three recognition modes hold the camera, and all four drive the
fullscreen display, so starting one stops the others.

| Unit | What it runs | On boot |
|---|---|---|
| `slideshow-server.service` | Recognition + slideshow, identities from the server | **enabled** |
| `slideshow-diagnostic.service` | Recognition + slideshow, identities from the local gallery — fully offline | disabled |
| `slideshow-only.service` | Slideshow alone — no camera, no models, no server | disabled |
| `slideshow-demo.service` | Demo mode: enrol visitors on the spot, character art from sketch-service (see Demo mode) | disabled |

### Hardware monitor (`wpu-monitor.service`)

Runs beside whichever unit above is active, or none, and keeps running across mode switches,
app restarts and reboots (enabled and started by `setup.sh`). It holds neither the camera nor
the display. Every 10 s it logs SoC temperature, throttling and under-voltage flags, CPU clock
and load, memory, the app's own memory and CPU, disk, fan, the active mode and its restart
count; in demo mode also whether the sketch server answers. It also counts demo enrolments
(done, failed, seconds) and app error lines from the journal.

| Where | What |
|---|---|
| `http://<pi>:8099/` | Status page (refreshes itself): alerts, current values, today's peaks and counts, recent events |
| `/status.json`, `/today.csv`, `/events` | The same as JSON, today's samples, the events log |
| `data/monitor/YYYYMMDD.csv` | One row per sample, one file per day, kept 14 days |
| `data/monitor/events.log` | Changes only: alert raised / cleared, mode switch, app restart, enrolment done / failed |

Alerts: temperature ≥ 75 °C (warn) and ≥ 80 °C, throttling, under-voltage, disk < 2 GB, memory
≥ 90 %, no slideshow unit running, sketch server down (demo mode), clock not synchronised (no
time server: timestamps drift). Settings: `monitor:` in config/config.yaml (see the example).
`python -m wpu_client.monitor --once` prints one sample.

Only `slideshow-server` starts on boot. The others are installed ready to
go and turned on deliberately.

`scripts/switch-mode.sh` wraps the whole lifecycle:

```bash
scripts/switch-mode.sh server        # start server mode (stops the others)
scripts/switch-mode.sh diagnostic    # start offline mode
scripts/switch-mode.sh only          # start the display alone
scripts/switch-mode.sh demo          # start demo mode
scripts/switch-mode.sh stop          # stop all modes, release camera + display
scripts/switch-mode.sh status        # what is running, and what starts on boot
scripts/switch-mode.sh logs          # follow the running unit's log
scripts/switch-mode.sh logs diagnostic
scripts/switch-mode.sh enable only   # change which mode starts on boot
scripts/switch-mode.sh disable only
scripts/switch-mode.sh check         # pre-flight, same as main.py --check
```

The `systemctl` calls it makes are the only root access the kiosk user needs.
`setup.sh sudoers` grants exactly those, from `deploy/sudoers/wpu-client`, so
the blanket `NOPASSWD: ALL` that Pi OS gives its first user can be removed;
`--check` reports `privilege WARN` for as long as it is still there.
`sitetest.py` still needs full sudo — run it as an admin user.

`status` prints both axes, which are independent — a unit can be running now
without starting on boot, and vice versa:

```
UNIT                           ACTIVE     ON-BOOT
slideshow-server.service       active     enabled
slideshow-diagnostic.service   inactive   disabled
slideshow-only.service         inactive   disabled
slideshow-demo.service         inactive   disabled
```

`enable` switches which mode owns boot: it disables the others first, so
they can never race for the camera at startup.

Underneath it is ordinary systemd, if you prefer it directly:

```bash
sudo systemctl start|stop|restart slideshow-server.service
sudo systemctl status slideshow-server.service
sudo systemctl enable|disable slideshow-server.service
journalctl -u slideshow-server.service -f
journalctl -u slideshow-server.service --since "1 hour ago"
```

### Logs

Every mode logs to stdout — captured by journald, so `journalctl -u <unit>` is
the primary view — and to `/var/log/wpu-client/app.log` for a plain `tail -f`.
That file is rotated daily, seven days kept (`/etc/logrotate.d/wpu-client`).

Each line carries the **device id**, not the hostname:

```
2026-09-04 16:11:35 - pi-100000003d1f9d2a - wpu_client.services... - INFO - Local match: Varun
```

The fleet is imaged from one card, so every unit answers to the same hostname
and it identifies nothing. The device id is taken from the first of these that
answers:

| Source | When |
|---|---|
| `WPU_DEVICE_ID` in the environment | a deploy tool naming devices by position |
| `/etc/wpu-client/device-id` | the same, without touching the unit files |
| SoC serial from `/proc/cpuinfo` | **the default** — unique per board, no provisioning needed |
| hostname | off-Pi only; `--check` warns when it gets this far |

Nothing on the per-frame path logs at INFO. The recognition loop runs once a
second whether or not anyone is present, so INFO is reserved for transitions —
a person arriving, being identified, timing out, leaving. Everything else is
one level away:

```bash
python main.py --log-level DEBUG     # per-frame detail, for one run
```

Set `log_level` in `config/config.yaml` to change it for the service;
`--log-level` overrides the file when given.

### Shipping logs off the device

Optional, and separate from the app: a unit with no log shipping runs the
kiosk perfectly well. [Grafana Alloy](https://grafana.com/docs/alloy/) reads
this unit's journal and pushes it to Loki.

```bash
scripts/install-alloy.sh                                    # uses the default Loki
LOKI_URL=http://10.0.0.2:3100/loki/api/v1/push scripts/install-alloy.sh
```

It installs Alloy, renders `deploy/alloy/config.alloy.template` with this
unit's Loki URL and device id, and starts it. `main.py --check` reports it
under `alloy`.

The journal is shipped rather than `app.log` because it also carries what the
app cannot log about itself — import-time crashes, libcamera and GTK errors on
stderr, systemd restart loops — and because `unit` becomes a Grafana label, so
a query can tell the three modes apart:

```logql
{application="wpu-client", device="pi-100000003d1f9d2a"}
{application="wpu-client"} | unit = "slideshow-server.service"
{application="wpu-client"} |= "ERROR"
```

## Running by hand

Stop the services first; whichever is active holds the camera.

```bash
scripts/switch-mode.sh stop

python main.py                      # both services, server mode
python main.py --diagnostic         # offline mode, no server
python main.py --service slideshow  # slideshow only
python main.py --log-level DEBUG    # verbose
python main.py --config path.yaml   # alternate config
```

## Modes

**Base mode** (default) matches faces against the server and fetches each
person's cutouts from it.

**Diagnostic mode** (`--diagnostic`) is fully offline. Faces are matched
against a local gallery under `data/embeddings/`, seeded with:

```bash
python scripts/seed_face.py --name "Varun" --face varun.jpg
```

Each person's two cutouts go in `data/embeddings/<slug>/sketches/`. Which file
is the body and which is the face is worked out from `meta.json`, then the
filename, then the image's proportions — so `person.png` + `d6.png` resolve
correctly as they are. To pin it explicitly, add to `meta.json`:

```json
{ "name": "Varun", "gender": "male", "height_cm": 172, "sau": "person.png", "fru": "d2.png" }
```

Everything after the match — composition, caching, display — is the same code
as base mode, onto the same `data/base_scenes/` backgrounds. Only the source
of the identity and the cutouts differs.

**Demo mode** (`--demo`, or `demo_mode: true`) is diagnostic mode whose gallery
fills itself, for showing the character pipeline without the FRU/SAU stations or
the master server. Someone the unit does not know stands in front of it; after
`demo_auto_enrol_s` (default 2 s), or when the operator presses `demo_enrol_key`
(default `e`) on the wall display, the unit sends its best captures to
sketch-service (`demo_service_url`, `POST /v1/sketch/character/frames`). The
character art that comes back and the unit's own recognition vector become an
entry in `data/demo_gallery/`, and the person's character slides show on the
next frame.

- Captures are held in memory only; the art stays on the unit (folders 700,
  files 600). Nothing goes to the master server or MinIO.
- Entries are deleted when the service stops and after `demo_retention_h`.
- Single slides only, no duo.
- Gender: `demo_gender` if set, else sketch-service estimates it (demo only;
  production takes it from the registration record).
- sketch-service needs `SKETCH_SERVICE_DEMO_ENABLED=true`; `main.py --demo
  --check` reports whether the unit can reach it.

```bash
python main.py --service all --demo            # or demo_mode: true in config.yaml
scripts/switch-mode.sh demo                    # same, as the slideshow-demo service
```

### Composed on the Pi, or pre-composed

`scene_source` (face_recognition config) picks where a visitor's scene slides
come from:

| `scene_source` | Base mode | Diagnostic mode |
|---|---|---|
| `compose` (default) | composed on the Pi from the two cutouts | same, from the gallery cutouts |
| `precomposed` | the server's composed scenes (`scene_signed_urls` on `wpu_endpoint`) | images in `data/embeddings/<slug>/scenes/` |

With `scene_source_fallback: true` (default), a source that yields no slides
for a person falls through to the other — a unit composing locally still shows
something if its scene art is missing, and a unit showing pre-composed scenes
composes when the server has none. Diagnostic mode never contacts the server
either way. Duo slides only ever come from composing (nobody pre-composes
pairs). `use_legacy_final_images: true` is a deprecated alias for
`scene_source: precomposed`.

Bodies are scaled by the visitor's height — `height_cm` from the identify
response, or from `meta.json` in diagnostic mode — falling back to each
scene's reference height when unknown.

## Slide transitions

Image slides change with an animation, set by `slideshow.transition` (videos
start without one). Default `page-turn`: a plain paper sheet curls off from the
right edge while the new slide fades in underneath. The others: `fade`,
`fade-black`, `zoom`, `rotate`, `flip`, `cube`, `slide-*`, `push-*` and
`wipe-*` (each `-left`, `-right`, `-up`, `-down`), `random` (a different one
each change) and `none`. Length: `transition_duration_ms` (default 1600), within each slide's `advance_time`.

Measured on a Pi 4 at 1920x1080: 2D transitions and `page-turn` run at
23-34 fps, `flip` and `cube` (3D) at 17-20 fps.

The camera preview (bottom-left by default) is 320x240; `camera_preview_width`,
`camera_preview_height`, `camera_preview_position` and `camera_preview_enabled`
change it. The recognition text sits above the preview.

## Scenes

Backgrounds and their placement configs live in `data/base_scenes/`:

| Directory | Composes |
|---|---|
| `sau_single/` | one body |
| `sau_duo/` | two bodies |
| `fru_single/` | one face (optional: FRU sketch is off on the server by default) |
| `fru_duo/` | two faces (optional) |
| `character_single/` | one character art (config only; images in `data/stock_images/`) |
| `character_duo/` | two character arts (optional) |

The unit composes whatever the server sends for a person: SAU, character art, and an
FRU cutout only when the server produced one. Nothing on the unit has to be switched
when the server turns a pipeline on or off. `health` requires the SAU and
`character_single` scenes and only reports the others. Character art is placed from
the geometry the server sends with it; a scene that is a uniformly scaled copy of the
registry's scene is placed at the scaled box, any other size is skipped.

Each directory has numbered image files and a `scenes_config.json` whose keys
are the image filename stems. After adding, removing or renaming a background,
regenerate the derived `name` fields:

```bash
python scripts/sync_scene_names.py
```

See `data/base_scenes/README.md` for the config shapes, the gender rules and
how to tune anchors.

## Troubleshooting

| Symptom | Check |
|---|---|
| Stock images only, never a visitor | `onnxruntime` imported cleanly at startup; a failed import aborts the recognition thread |
| `NumPy 1.x cannot be run in NumPy 2.x` | `pip install --force-reinstall "numpy==1.26.4"` — picamera2 needs the 1.x ABI |
| Camera busy / cannot be opened | Another unit holds it: `scripts/switch-mode.sh stop` |
| Recognised, but no slides | No cutouts (or pre-composed scenes) came back, or no scene matched their gender — run with `--log-level DEBUG` and look for `compose` / `Pre-composed` lines |
| Nobody is ever recognised | `model` must be `mobilenet`; `sface` queries an empty gallery |
| Image is stretched or cropped wrong | `scale_mode` doesn't match the panel |
| Unit won't start, no useful error | `journalctl -u slideshow-server.service -n 50` |
| Wrong mode came up after a reboot | `scripts/switch-mode.sh status` — check the ON-BOOT column |

Start with `python main.py --check`; it covers most of the table above.

## Development

```bash
pip install -e '.[dev]'
pytest
ruff check .
```

## Layout

```
main.py                       entry point, --check, starts/supervises services
wpu_client/health.py          pre-flight checks behind main.py --check
wpu_client/device.py          this unit's identity (SoC serial, overridable)
config/                       config.yaml + annotated example
systemd/                      unit templates for the three service modes
deploy/alloy/                 Alloy config template — journal to Loki
deploy/logrotate/             rotation for /var/log/wpu-client/app.log
models/                       YuNet detector, MobileFaceNet + SFace embedders
data/base_scenes/             scene backgrounds + placement configs
data/stock_images/            idle slideshow content
data/embeddings/              diagnostic gallery (seeded people; fetched)
data/assets.manifest          the complete art set, checksummed
wpu_client/services/
  face_recognition/           detect, embed, identify, fetch, compose
  slideshow/                  GTK4 display
scripts/                      setup, mode switch, alloy install, assets, seeding
```
