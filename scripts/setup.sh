#!/usr/bin/env bash
set -euo pipefail
# WPU client setup — idempotent; safe to re-run for updates on an already-set-up Pi.
#
#   scripts/setup.sh                  every step, in order
#   scripts/setup.sh --skip-apt       everything but the apt step
#   scripts/setup.sh venv config      only those steps
#   scripts/setup.sh --list           what the steps are
#   scripts/setup.sh --display zuper  also set the Pi up for the Zuper LED wall (see step_display)
#
# Steps are separate functions so a deploy tool can call one without the rest:
# apt is the slow half and rarely needs re-running, while `config` or `units`
# are worth applying on their own after a change. Each step is independently
# idempotent, so any subset can be re-run at any time.
APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$APP_DIR"

STEPS=(perms apt venv dirs models config display units sudoers enable check)

usage() {
  echo "usage: scripts/setup.sh [--skip-apt] [--display hdmi|zuper] [--list] [step ...]"
  echo "steps: ${STEPS[*]}"
}

# Display profile: empty = leave the display setup as it is (step_display does nothing).
#   zuper  Zuper LED wall (6:7 panel behind a controller with no usable hot-plug/EDID)
#   hdmi   ordinary HDMI monitor or TV: undo the zuper boot settings
DISPLAY_PROFILE="${WPU_DISPLAY:-}"
BOOT_CONFIG="${WPU_BOOT_CONFIG:-/boot/firmware/config.txt}"
ZUPER_BEGIN="# >>> wpu-display: zuper (scripts/setup.sh --display zuper)"
ZUPER_END="# <<< wpu-display: zuper"

# ── who this is being set up for ────────────────────────────────────────
# Not `id -un`: under Ansible this script often runs as root, and the kiosk
# must not. WPU_USER is the explicit answer, SUDO_USER the one that is already
# correct when a human ran `sudo scripts/setup.sh`.
RUN_USER="${WPU_USER:-${SUDO_USER:-$(id -un)}}"
if [ "$RUN_USER" = "root" ]; then
  echo "refusing to install the kiosk as root — set WPU_USER=<login> and re-run" >&2
  exit 1
fi
if ! RUN_HOME="$(getent passwd "$RUN_USER" | cut -d: -f6)" || [ -z "$RUN_HOME" ]; then
  echo "no such user: $RUN_USER" >&2
  exit 1
fi
RUN_UID="$(id -u "$RUN_USER")"

# Already root under a deploy tool? Then there is no sudo to reach for, and on
# a minimal image there may be no sudo installed at all.
SUDO="sudo"
[ "$(id -u)" -eq 0 ] && SUDO=""

# Run something as the kiosk user. When this script *is* that user, that is
# just running it; when it is root, drop privileges so the venv and the data
# directories do not end up owned by root.
as_run_user() {
  if [ "$(id -un)" = "$RUN_USER" ]; then
    "$@"
  else
    $SUDO -u "$RUN_USER" "$@"
  fi
}

# ── steps ───────────────────────────────────────────────────────────────

step_perms() {
  echo "== perms: normalise file permissions"
  # Release zips have arrived on-device with the read bit stripped (mode 111),
  # which makes every script unrunnable: bash must *read* a script, not just
  # have +x on it. Re-assert sane modes on the unpacked tree.
  chmod -R u+rwX,go+rX .
  chmod +x scripts/*.sh
}

step_apt() {
  echo "== apt: system packages"
  # Runtime system deps (no cmake/g++/libboost — those were only ever needed to
  # compile dlib, which this project never actually depends on). GTK4 +
  # Picamera2 + OpenCV libs. libcap-dev is needed to build python-prctl
  # (a picamera2 dependency) — without it, `uv sync`/`pip install -e .` below
  # fails with "You need to install libcap development headers".
  $SUDO apt-get update
  $SUDO apt-get -y upgrade
  $SUDO apt-get install -y \
      python3 python3-venv python3-dev \
      libgtk-4-1 gir1.2-gtk-4.0 python3-gi python3-gi-cairo \
      python3-picamera2 \
      libgl1 libglib2.0-0 libcap-dev \
      gir1.2-gstreamer-1.0 gstreamer1.0-plugins-good gstreamer1.0-plugins-bad \
      gstreamer1.0-plugins-ugly gstreamer1.0-libav
}

step_venv() {
  echo "== venv: python environment"
  [ -d .venv ] || as_run_user python3 -m venv --system-site-packages .venv  # system-site for picamera2/gi
  as_run_user ./.venv/bin/python -m pip install --upgrade pip
  # Prefer uv if present; else pip. --frozen installs exactly what uv.lock pins;
  # without it uv is free to re-resolve and has pulled NumPy 2.x back in, which
  # breaks picamera2's C ABI on first import.
  #
  # Both branches need a raised timeout for the same reason: the opencv wheel
  # is ~42 MB, and over a slow link the defaults (uv 30s, pip 15s) expire
  # mid-download and fail the whole install after their retries.
  if command -v uv >/dev/null; then
    UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-900}" as_run_user uv sync --frozen
  elif [ -f requirements-pi.txt ]; then
    # Release bundles carry the exact versions from uv.lock (make_release.sh).
    # --no-deps: the list is complete, and resolving would let pip settle for
    # older system packages (python3-psutil etc.) visible through
    # --system-site-packages instead of the locked ones.
    as_run_user ./.venv/bin/pip install --timeout 120 --retries 5 --no-deps -r requirements-pi.txt
    as_run_user ./.venv/bin/pip install --timeout 120 --retries 5 --no-deps -e .
  else
    as_run_user ./.venv/bin/pip install --timeout 120 --retries 5 -e .
  fi
}

step_dirs() {
  echo "== dirs: data and log directories"
  as_run_user mkdir -p data/embeddings data/people data/stock_images models config
  $SUDO mkdir -p /var/log/wpu-client && $SUDO chown "$RUN_USER" /var/log/wpu-client
  # app.log had no cap; on an SD card an unbounded log is a slow disk-full that
  # takes the kiosk down with it. Fleet log shipping reads the journal instead
  # (scripts/install-alloy.sh) — this file is for `tail -f` on the device.
  $SUDO install -m 644 deploy/logrotate/wpu-client /etc/logrotate.d/wpu-client
}

step_models() {
  echo "== models: verify present"
  # All three are required. mobilefacenet.onnx is the production recogniser — a
  # missing one is not a degraded install, it aborts the recognition thread at
  # startup and the kiosk silently shows stock images forever.
  local missing=0
  for m in models/mobilefacenet.onnx \
           models/face_detection_yunet_2023mar.onnx \
           models/face_recognition_sface_2021dec.onnx; do
    [ -f "$m" ] || { echo "   MISSING $m"; missing=1; }
  done
  [ "$missing" -eq 0 ] || { echo "   models are tracked in the repo — the tree is incomplete"; exit 1; }
  echo "   3/3 present"
}

step_config() {
  echo "== config: seed config/config.yaml"
  # config/config.yaml is per-device and deliberately untracked/unshipped, so this
  # always seeds from the example on a fresh unit and never clobbers a tuned one.
  [ -f config/config.yaml ] || as_run_user cp config/config.yaml.example config/config.yaml
  echo "   check these before first run — endpoints must point at the master"
  echo "   server, and scale_mode must match the panel:"
  grep -E "^\s*(api_endpoint|wpu_endpoint|sau_media_endpoint|model|scale_mode):" config/config.yaml \
    | sed 's/^/        /'
}

step_display() {
  # The Zuper LED controller asserts no HDMI hot-plug and sends no usable EDID. The
  # default KMS driver (vc4-kms-v3d) then reports HDMI as disconnected and turns it
  # off once Linux boots, and Wayland (labwc) falls back to a headless output: the
  # wall goes blank after the boot splash. The fix that worked on site:
  #   - firmware KMS (vc4-fkms-v3d) with hot-plug forced and the EDID ignored,
  #     1920x1080 @ 60 Hz (hdmi_group=1, hdmi_mode=16);
  #   - the X11 desktop session instead of Wayland;
  #   - X11 environment in the slideshow units (step_units picks it from the session);
  #   - scale_mode: fill in config.yaml (the 6:7 panel shows a squeezed 1920x1080).
  # Takes effect after a reboot. Power the wall and set it to HDMI (Zuper app) before
  # the Pi boots: a wall restarted while the Pi runs is not picked up again.
  case "$DISPLAY_PROFILE" in
    "")    echo "== display: unchanged (use --display zuper|hdmi to change it)"; return 0 ;;
    zuper|hdmi) ;;
    *)     echo "unknown display profile: $DISPLAY_PROFILE (zuper or hdmi)" >&2; exit 2 ;;
  esac
  echo "== display: $DISPLAY_PROFILE"
  if [ ! -f "$BOOT_CONFIG" ]; then
    echo "   $BOOT_CONFIG not found (not a Raspberry Pi?) — skipped"
    return 0
  fi
  local bsudo="$SUDO"
  [ -w "$BOOT_CONFIG" ] && [ -w "$(dirname "$BOOT_CONFIG")" ] && bsudo=""
  [ -f "$BOOT_CONFIG.wpu-orig" ] || $bsudo cp -p "$BOOT_CONFIG" "$BOOT_CONFIG.wpu-orig"
  # Start from the file without our block, so re-runs and profile changes are clean.
  local tmp
  tmp="$(mktemp)"
  awk -v b="$ZUPER_BEGIN" -v e="$ZUPER_END" '
    $0 == b { skip = 1; next }  $0 == e { skip = 0; next }  !skip { print }
  ' "$BOOT_CONFIG" > "$tmp"
  if [ "$DISPLAY_PROFILE" = "zuper" ]; then
    # The KMS overlay is commented out, not deleted, so `--display hdmi` can restore it.
    sed -i 's/^dtoverlay=vc4-kms-v3d\(.*\)$/#wpu-zuper# dtoverlay=vc4-kms-v3d\1/' "$tmp"
    # Our block goes at the top level ([all]), before any model-specific section.
    awk -v b="$ZUPER_BEGIN" -v e="$ZUPER_END" '
      !done && /^\[/ { print b; print "dtoverlay=vc4-fkms-v3d"; print "hdmi_force_hotplug=1";
                       print "hdmi_group=1"; print "hdmi_mode=16"; print "hdmi_ignore_edid=0xa5000080";
                       print e; done = 1 }
      { print }
      END { if (!done) { print b; print "dtoverlay=vc4-fkms-v3d"; print "hdmi_force_hotplug=1";
                         print "hdmi_group=1"; print "hdmi_mode=16"; print "hdmi_ignore_edid=0xa5000080";
                         print e } }
    ' "$tmp" > "$tmp.2" && mv "$tmp.2" "$tmp"
  else
    sed -i 's/^#wpu-zuper# //' "$tmp"
  fi
  if cmp -s "$tmp" "$BOOT_CONFIG"; then
    echo "   $BOOT_CONFIG: already set"
  else
    $bsudo cp "$tmp" "$BOOT_CONFIG"
    echo "   $BOOT_CONFIG: updated (original kept as $BOOT_CONFIG.wpu-orig) — reboot to apply"
  fi
  rm -f "$tmp"

  if [ "$DISPLAY_PROFILE" = "zuper" ]; then
    if [ "$(desktop_session)" = "x11" ]; then
      echo "   desktop session: already X11"
    elif command -v raspi-config >/dev/null; then
      $SUDO raspi-config nonint do_wayland W1   # W1 = X11 (Openbox)
      echo "   desktop session: switched to X11 — reboot to apply"
    else
      echo "   desktop session: raspi-config not found — switch to X11 by hand" >&2
    fi
    if [ -f config/config.yaml ]; then
      as_run_user sed -i -E 's/^(\s*scale_mode:\s*)"?[a-z]+"?/\1"fill"/' config/config.yaml
      echo "   config.yaml: scale_mode fill"
    fi
  else
    echo "   desktop session left as it is (X11 also works on HDMI); config.yaml scale_mode: set by hand (fit for a TV)"
  fi
}

# The desktop session the kiosk user logs into: x11 or wayland. From the autologin
# session in LightDM (what the next boot will run), not this shell's environment —
# over ssh XDG_SESSION_TYPE is "tty".
desktop_session() {
  local s
  s="$(sed -n 's/^autologin-session=//p' /etc/lightdm/lightdm.conf 2>/dev/null | tail -1)"
  case "$s" in
    *-x|*-x11|*openbox*|LXDE-pi-x) echo x11 ;;
    "") [ "${XDG_SESSION_TYPE:-}" = "x11" ] && echo x11 || echo wayland ;;
    *) echo wayland ;;
  esac
}

step_units() {
  echo "== units: install systemd units for this device"
  # The units in systemd/ are templates — the app may be unpacked anywhere and run
  # as any user, so bake in what we actually detected rather than assuming
  # /home/dreamvu/wpu_client and uid 1000.
  local display_env session
  session="$(desktop_session)"
  [ "$DISPLAY_PROFILE" = "zuper" ] && session=x11   # step_display has just switched it
  if [ "$session" = "x11" ]; then
    # GDK_BACKEND pins GTK 4 to X11: without it, it may look for a Wayland socket first.
    display_env="Environment=GDK_BACKEND=x11
Environment=DISPLAY=:0
Environment=XAUTHORITY=$RUN_HOME/.Xauthority
Environment=XDG_RUNTIME_DIR=/run/user/$RUN_UID"
  else
    display_env="Environment=WAYLAND_DISPLAY=${WAYLAND_DISPLAY:-wayland-0}
Environment=XDG_RUNTIME_DIR=/run/user/$RUN_UID"
  fi
  echo "   app dir : $APP_DIR"
  echo "   user    : $RUN_USER (uid $RUN_UID)"
  echo "   session : $session"
  for unit in slideshow-server.service slideshow-diagnostic.service slideshow-only.service slideshow-demo.service wpu-monitor.service; do
    awk -v app="$APP_DIR" -v usr="$RUN_USER" -v disp="$display_env" '
      /^# TEMPLATE|^# scripts\/setup\.sh|^# values detected/ { next }
      { gsub(/@APP_DIR@/, app); gsub(/@RUN_USER@/, usr); gsub(/@DISPLAY_ENV@/, disp); print }
    ' "systemd/$unit" | $SUDO tee "/etc/systemd/system/$unit" >/dev/null
  done
  $SUDO systemctl daemon-reload
}

step_sudoers() {
  echo "== sudoers: let $RUN_USER switch modes, and nothing else, as root"
  # switch-mode.sh needs root for systemctl. Grant exactly those calls so the
  # kiosk user's blanket sudo (Pi OS gives the first user NOPASSWD: ALL) can be
  # removed without breaking mode switching. Checked with visudo before it is
  # installed: a broken file in sudoers.d breaks sudo for everyone.
  local tmp
  tmp="$(mktemp)"
  sed "s/@RUN_USER@/$RUN_USER/g" deploy/sudoers/wpu-client > "$tmp"
  if ! $SUDO visudo -cf "$tmp" >/dev/null; then
    rm -f "$tmp"
    echo "   deploy/sudoers/wpu-client does not parse — not installed" >&2
    exit 1
  fi
  $SUDO install -m 440 -o root -g root "$tmp" /etc/sudoers.d/20-wpu-client
  rm -f "$tmp"
  # Not removed here: taking a user's sudo away is a fleet decision, and doing
  # it from a script that may be running under that very sudo would lock the
  # operator out. `main.py --check` reports it while it is still there.
  if id -nG "$RUN_USER" | tr ' ' '\n' | grep -qx sudo; then
    echo "   note: $RUN_USER is still in the sudo group (full root) — see main.py --check"
  fi
}

step_enable() {
  echo "== enable: server mode on boot, the others off"
  # Server mode is what a deployed kiosk runs, so it is the one enabled at boot.
  # The others are installed and ready but disabled — they exist to be turned
  # on deliberately, one at a time.
  #
  # Enabled, NOT started. Whichever unit runs holds the camera and the display
  # exclusively, and setup has just seeded config/config.yaml from the example:
  # starting now would run a kiosk against whatever endpoint the template
  # happens to name, and take the camera away from the seeding and benchmark
  # tools you probably want next. It comes up on the next boot, or start it by
  # hand once the config is right.
  $SUDO systemctl enable slideshow-server.service
  # The hardware monitor runs beside any mode and holds neither camera nor display: on and started.
  $SUDO systemctl enable --now wpu-monitor.service
  $SUDO systemctl disable slideshow-diagnostic.service 2>/dev/null || true
  $SUDO systemctl disable slideshow-only.service 2>/dev/null || true
  $SUDO systemctl disable slideshow-demo.service 2>/dev/null || true
  for unit in slideshow-server.service slideshow-diagnostic.service slideshow-only.service slideshow-demo.service; do
    $SUDO systemctl stop "$unit" 2>/dev/null || true
  done
}

step_check() {
  echo "== check: pre-flight"
  # Non-fatal: report what is not ready rather than abort a setup that has
  # already done its work. `main.py --check` exits 1 on any failure, so a fleet
  # tool can assert on it directly instead.
  as_run_user ./.venv/bin/python main.py --check || true
}

# ── dispatch ────────────────────────────────────────────────────────────

skip_apt=0
requested=()
while [ $# -gt 0 ]; do
  case "$1" in
    --skip-apt) skip_apt=1 ;;
    --display)  DISPLAY_PROFILE="${2:-}"; shift ;;
    --display=*) DISPLAY_PROFILE="${1#--display=}" ;;
    --list)     echo "${STEPS[*]}"; exit 0 ;;
    -h|--help)  usage; exit 0 ;;
    -*)         usage >&2; exit 2 ;;
    *)
      # shellcheck disable=SC2076
      [[ " ${STEPS[*]} " =~ " $1 " ]] || { echo "unknown step: $1" >&2; usage >&2; exit 2; }
      requested+=("$1")
      ;;
  esac
  shift
done

[ ${#requested[@]} -gt 0 ] || requested=("${STEPS[@]}")

for step in "${requested[@]}"; do
  if [ "$step" = "apt" ] && [ "$skip_apt" -eq 1 ]; then
    echo "== apt: skipped (--skip-apt)"
    continue
  fi
  "step_$step"
done

# Only worth printing after a full run; a single step speaks for itself.
[ ${#requested[@]} -eq ${#STEPS[@]} ] || exit 0

cat <<'EOF'

Setup complete — nothing is running yet. Four services are installed and the
camera is free.

    slideshow-server.service      ENABLED  — starts on boot (recognition + slideshow)
    slideshow-diagnostic.service  disabled — offline, local gallery
    slideshow-only.service        disabled — display only, no camera
    slideshow-demo.service        disabled — demo: enrol on the spot (needs sketch-service)

Check config/config.yaml, then start server mode now (or just reboot):
    scripts/switch-mode.sh server

Switch modes (each stops the others):
    scripts/switch-mode.sh server | diagnostic | only | demo | stop | status

Verify a unit before or after starting it:
    .venv/bin/python main.py --check

Run in the foreground with live logs instead (needs the camera free):
    .venv/bin/python main.py --service all              # server mode
    .venv/bin/python main.py --service all --diagnostic # diagnostic mode
    .venv/bin/python main.py --service all --demo       # demo mode
EOF
