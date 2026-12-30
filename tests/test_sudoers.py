"""deploy/sudoers/wpu-client must allow exactly the root calls switch-mode.sh makes.

sudo matches arguments exactly. A mode added to switch-mode.sh but not to the
sudoers file starts asking the kiosk user for a password it does not have, and
only once the blanket sudo is gone, i.e. on production units.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SWITCH = (ROOT / "scripts" / "switch-mode.sh").read_text()
SUDOERS = (ROOT / "deploy" / "sudoers" / "wpu-client").read_text()


def _units() -> list[str]:
    match = re.search(r"^UNITS=\(([^)]*)\)", SWITCH, re.M)
    assert match, "UNITS=(...) not found in switch-mode.sh"
    return match.group(1).split()


def _allowed() -> set[str]:
    body = re.sub(r"\\\n\s*", "", SUDOERS)  # join continuation lines
    commands = set()
    for line in body.splitlines():
        m = re.match(r"Cmnd_Alias\s+\w+\s*=\s*(.+)$", line)
        if m:
            commands |= {c.strip() for c in m.group(1).split(",")}
    return commands


def test_switch_mode_uses_the_expected_sudo_calls():
    # The expected set below is built from these shapes; if switch-mode.sh
    # changes how it calls systemctl, this file has to change with it.
    assert 'sudo systemctl start "$(unit_for "$1")"' in SWITCH
    assert 'sudo systemctl stop "${UNITS[@]}"' in SWITCH
    assert 'sudo systemctl disable "$u"' in SWITCH
    assert 'sudo systemctl "$1" "$unit"' in SWITCH
    assert len(re.findall(r"\bsudo\b", SWITCH)) == 4


def test_sudoers_allows_exactly_the_switch_mode_calls():
    units = _units()
    expected = {f"/usr/bin/systemctl stop {' '.join(units)}"}
    for unit in units:
        for verb in ("start", "enable", "disable"):
            expected.add(f"/usr/bin/systemctl {verb} {unit}")
    assert _allowed() == expected


def test_sudoers_grants_only_the_aliases():
    grants = [l for l in SUDOERS.splitlines() if l.startswith("@RUN_USER@")]
    assert grants == ["@RUN_USER@ ALL=(root) NOPASSWD: WPU_START, WPU_STOP, WPU_BOOT"]
