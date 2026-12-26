"""Keep ``requirements.lock`` in step with ``requirements.txt``.

``requirements.txt`` says which packages the project needs and which versions
it works with; ``requirements.lock`` pins the exact versions the Docker image
and CI install. If someone adds or tightens a requirement and forgets to
re-lock, pip would either fail on the conflict or, for a new package, install
it unpinned. These tests catch that before it reaches a build.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

ROOT = Path(__file__).resolve().parent.parent
REQUIREMENTS = ROOT / "requirements.txt"
LOCK = ROOT / "requirements.lock"


def parse_requirements(path: Path) -> list[Requirement]:
    """Return the requirements in ``path``, skipping comments and blank lines.

    Only plain requirement lines are supported (no ``-r`` includes or URLs),
    which is all these two files contain.
    """
    requirements = []
    for line in path.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            requirements.append(Requirement(line))
    return requirements


def pins_by_name(lock: list[Requirement]) -> dict[str, list[Requirement]]:
    """Group the lock's pins by package name.

    A package can be pinned more than once with different markers, for
    example a newer numpy for Python 3.12+ than for 3.11.
    """
    pins: dict[str, list[Requirement]] = {}
    for pin in lock:
        pins.setdefault(canonicalize_name(pin.name), []).append(pin)
    return pins


def pinned_version(pin: Requirement) -> str:
    """Return the version of an ``name==version`` pin."""
    (spec,) = pin.specifier
    return spec.version


DIRECT = parse_requirements(REQUIREMENTS)
LOCKED = parse_requirements(LOCK)


@pytest.mark.parametrize("pin", LOCKED, ids=str)
def test_lock_pins_exact_versions(pin):
    specs = list(pin.specifier)
    assert len(specs) == 1 and specs[0].operator == "==", (
        f"{pin} in {LOCK.name} is not an exact pin"
    )


@pytest.mark.parametrize("requirement", DIRECT, ids=str)
def test_every_direct_requirement_is_locked(requirement):
    pins = pins_by_name(LOCKED).get(canonicalize_name(requirement.name))
    assert pins, (
        f"{requirement.name} is in {REQUIREMENTS.name} but not in {LOCK.name}: "
        "re-run the lock command in the README"
    )


@pytest.mark.parametrize("requirement", DIRECT, ids=str)
def test_locked_versions_satisfy_requirements(requirement):
    pins = pins_by_name(LOCKED).get(canonicalize_name(requirement.name), [])
    for pin in pins:
        version = pinned_version(pin)
        assert requirement.specifier.contains(version, prereleases=True), (
            f"{LOCK.name} pins {pin.name}=={version}, which {REQUIREMENTS.name} "
            f"does not allow ({requirement.specifier}): re-lock"
        )


def test_parse_requirements_skips_comments_and_keeps_markers(tmp_path):
    path = tmp_path / "reqs.txt"
    path.write_text(
        "# a comment\n"
        "\n"
        "numpy==2.4.6 ; python_full_version < '3.12'\n"
        "    # via pandas\n"
        "pandas>=2.2  # trailing comment\n"
    )
    numpy, pandas = parse_requirements(path)
    assert numpy.name == "numpy" and pinned_version(numpy) == "2.4.6"
    assert str(numpy.marker) == 'python_full_version < "3.12"'
    assert pandas.name == "pandas" and str(pandas.specifier) == ">=2.2"


def test_pins_by_name_groups_marker_variants_and_normalizes_names():
    lock = [
        Requirement("numpy==2.4.6 ; python_version < '3.12'"),
        Requirement("numpy==2.5.5 ; python_version >= '3.12'"),
        Requirement("Scikit_Learn==1.10.0"),
    ]
    pins = pins_by_name(lock)
    assert [pinned_version(p) for p in pins["numpy"]] == ["2.4.6", "2.5.5"]
    assert list(pins) == ["numpy", "scikit-learn"]
