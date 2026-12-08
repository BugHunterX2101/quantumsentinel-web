"""The repository's licence: AGPL-3.0-only, copyright Vedit Agrawal.

LICENSE must stay the verbatim GNU AGPL version 3 text, byte for byte as
gnu.org publishes it, and NOTICE must keep the copyright line and the
"version 3 only" grant. A change to either has to change this test too, and
.github/CODEOWNERS sends any such pull request to the copyright holder.
"""
import hashlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# sha256 of https://www.gnu.org/licenses/agpl-3.0.txt, whose wording matches
# the AGPL-3.0 text GitHub's licence API serves.
AGPL_3_0_SHA256 = "0d96a4ff68ad6d4b6f1f30f713b18d5184912ba8dd389f86aa7710db079abcb0"
COPYRIGHT = "Copyright (C) 2026 Vedit Agrawal"


def test_license_is_the_verbatim_gnu_agpl_3_0_text():
    data = (ROOT / "LICENSE").read_bytes()
    assert hashlib.sha256(data).hexdigest() == AGPL_3_0_SHA256
    assert data.startswith(b"                    GNU AFFERO GENERAL PUBLIC LICENSE\n"
                           b"                       Version 3, 19 November 2007\n")


def test_git_never_converts_the_licence_files():
    # A checkout that turned LF into CRLF would change LICENSE's bytes.
    attributes = (ROOT / ".gitattributes").read_text(encoding="utf-8").splitlines()
    assert "/LICENSE -text" in attributes
    assert "/NOTICE -text" in attributes


def test_notice_names_the_copyright_holder_and_version_3_only():
    notice = (ROOT / "NOTICE").read_text(encoding="utf-8")
    lines = notice.splitlines()
    assert lines[:2] == ["QuantumSentinel", COPYRIGHT]
    assert "SPDX-License-Identifier: AGPL-3.0-only" in lines
    flat = " ".join(notice.split())
    assert ("under the terms of the GNU Affero General Public License as published by "
            "the Free Software Foundation, version 3 of the License only.") in flat
    # The "or (at your option) any later version" grant would let a later
    # FSF version replace these terms: it must never appear.
    assert "any later version" not in flat
    assert "WITHOUT ANY WARRANTY" in flat


def test_notice_keeps_the_three_js_mit_licence():
    notice = " ".join((ROOT / "NOTICE").read_text(encoding="utf-8").split())
    assert "frontend/vendor/three.module.min.js is three.js 0.161.0" in notice
    mit = (ROOT / "frontend" / "vendor" / "three.LICENSE.txt").read_text(encoding="utf-8")
    assert mit.startswith("The MIT License")


def test_readme_states_agpl_3_0_only():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "https://img.shields.io/badge/License-AGPL_3.0--only-blue" in readme
    section = readme.split("\n## License", 1)[1].split("\n---", 1)[0]
    assert COPYRIGHT + "." in section
    assert "version 3 only (AGPL-3.0-only)" in section
    assert "Apache-2.0 — see" not in readme


def test_codeowners_gives_the_licence_files_to_the_copyright_holder():
    owners = {}
    for line in (ROOT / ".github" / "CODEOWNERS").read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            path, *who = line.split()
            owners[path] = who
    for path in ("/LICENSE", "/NOTICE", "/.gitattributes", "/tests/test_licence.py", "/.github/"):
        assert owners.get(path) == ["@BugHunterX2101"], path


def test_the_docker_image_carries_the_licence():
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert re.search(r"^COPY LICENSE NOTICE \./$", dockerfile, re.MULTILINE)


def test_the_native_package_declares_the_licence_and_its_author():
    # The image installs the qs-fast wheel built from cpp/: its metadata must
    # name the same licence and copyright holder as NOTICE.
    setup = (ROOT / "cpp" / "setup.py").read_text(encoding="utf-8")
    assert re.search(r'^    license="AGPL-3\.0-only",', setup, re.MULTILINE)
    assert re.search(r'^    author="Vedit Agrawal",$', setup, re.MULTILINE)
    assert "Classifier" not in setup and "classifiers" not in setup
