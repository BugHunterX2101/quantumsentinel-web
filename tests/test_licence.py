# Additional terms under AGPL-3.0 section 7: see NOTICE
"""The repository's licence: AGPL-3.0-only, copyright Vedit Agrawal.

LICENSE must stay the verbatim GNU AGPL version 3 text, byte for byte as
gnu.org publishes it, and NOTICE must keep the copyright line and the
"version 3 only" grant. A change to either has to change this test too, and
.github/CODEOWNERS sends any such pull request to the copyright holder.
"""
import hashlib
import re
import tomllib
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
    for path in ("/LICENSE", "/NOTICE", "/CONTRIBUTING.md", "/.gitattributes",
                 "/tests/test_licence.py", "/.github/"):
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


def test_the_rust_package_declares_them_too():
    package = tomllib.loads((ROOT / "rust" / "qs_core" / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    crate = tomllib.loads((ROOT / "rust" / "qs_core" / "Cargo.toml").read_text(encoding="utf-8"))["package"]
    assert package["license"] == crate["license"] == "AGPL-3.0-only"
    assert package["authors"] == [{"name": "Vedit Agrawal"}]
    assert package["version"] == crate["version"]


ATTRIBUTION = "QuantumSentinel by Vedit Agrawal"
REPO_URL = "https://github.com/BugHunterX2101/quantumsentinel-web"


def _notice_flat() -> str:
    return " ".join((ROOT / "NOTICE").read_text(encoding="utf-8").split())


def test_notice_adds_only_the_section_7_terms_it_names():
    # Each added term must be one section 7 permits (7(b), (c), (d), (e));
    # any other non-permissive term is a "further restriction" that a
    # recipient may remove (section 7, third paragraph).
    flat = _notice_flat()
    assert "Additional terms under section 7" in flat
    assert ("Author attribution (section 7(b)). Every copy and every modified version must keep, "
            'unaltered, the line "Copyright (C) 2026 Vedit Agrawal" and this NOTICE file.') in flat
    assert f'keep showing the attribution "{ATTRIBUTION}", with a link to the source code' in flat
    assert ("Origin (section 7(c)). No one may misrepresent the origin of this program, including by "
            "claiming to be its author or the holder of its copyright.") in flat
    assert "must be marked in reasonable ways as different from the original" in flat
    assert "Publicity (section 7(d))." in flat
    assert ('Names and marks (section 7(e)). This License grants no rights under trademark law to '
            'the name "QuantumSentinel"') in flat
    terms = flat.split("Additional terms under section 7", 1)[1].split("Third-party code", 1)[0]
    assert re.findall(r"\(section 7\((\w)\)\)", terms) == ["b", "c", "d", "e"]
    assert "Contributions are accepted only on the terms in CONTRIBUTING.md." in terms


def test_every_page_shows_the_attribution_notice_requires():
    html = (ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    footer = re.search(r'<footer id="legal-notice" class="legal-notice">(.*?)</footer>', html, re.DOTALL)
    assert footer, "the legal-notice footer is missing"
    text = footer.group(1)
    assert f"<span>{ATTRIBUTION}</span>" in text
    assert "Copyright (C) 2026" in text
    assert f'href="{REPO_URL}"' in text
    assert f'href="{REPO_URL}/blob/main/LICENSE"' in text
    assert f'href="{REPO_URL}/blob/main/NOTICE"' in text
    # At body level, outside the auth screen and the app, so it shows both
    # before and after sign-in.
    assert html.index('<div id="app"') < footer.start()
    assert footer.start() < html.index("</body>")
    css = (ROOT / "frontend" / "styles.css").read_text(encoding="utf-8")
    rule = re.search(r"\.legal-notice \{([^}]*)\}", css)
    assert rule and "position: fixed" in rule.group(1)
    assert "display: none" not in rule.group(1) and "visibility: hidden" not in rule.group(1)


def test_contributor_terms_keep_the_copyright_with_its_holder():
    text = " ".join((ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8").split())
    assert "You assign to the copyright holder all copyright in your contribution" in text
    assert ("and to license it on any terms, including this licence, other open-source licences "
            "and proprietary licences") in text
    assert "Signed-off-by: Your Name <your@email>" in text
    template = (ROOT / ".github" / "pull_request_template.md").read_text(encoding="utf-8")
    assert f"[CONTRIBUTING.md]({REPO_URL}/blob/main/CONTRIBUTING.md)" in template
    assert "agree to its contributor terms" in template
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "[CONTRIBUTING.md](CONTRIBUTING.md)" in readme.split("\n## Contributing", 1)[1]
    section = readme.split("\n## License", 1)[1].split("\n---", 1)[0]
    assert f'"{ATTRIBUTION}"' in section and "section 7" in section


POINTER = "Additional terms under AGPL-3.0 section 7: see NOTICE"
# The program's code and the files that build, test and deploy it. Left out:
# third-party code (frontend/vendor/three.module.min.js), data and recorded
# fixtures, docs, and requirements.txt, whose bytes go into every
# experiment's environment hash (backend/services/experiment_registry.py).
SOURCE_GLOBS = (
    "backend/**/*.py", "backend/**/*.mako", "tests/**/*.py", "cpp/*.py", "cpp/*.cpp", "cpp/pyproject.toml",
    "rust/*/src/**/*.rs", "rust/*/*.toml",
    ".github/scripts/*", ".github/workflows/*.yml", "deploy/**/*.sh", "deploy/**/*.conf", "deploy/**/*.yaml",
    "deploy/**/Dockerfile", "frontend/*.js", "frontend/*.html", "frontend/*.css",
    "frontend/vendor/three-global.js", "Dockerfile", "docker-compose*.yml",
)


def test_every_source_file_points_to_the_section_7_terms():
    # Section 7 asks for the added terms, or a notice saying where to find
    # them, in the relevant source files. The line comes first, or second
    # after a "#!" line or the HTML doctype.
    files = {path for pattern in SOURCE_GLOBS for path in ROOT.glob(pattern)
             if path.is_file() and "__pycache__" not in path.parts}
    names = {path.relative_to(ROOT).as_posix() for path in files}
    assert {"backend/main.py", "backend/migrations/script.py.mako", "frontend/index.html", "Dockerfile",
            "deploy/backup.sh", "deploy/smokescreen/Dockerfile", ".github/workflows/ci.yml",
            "rust/qs_core/src/lib.rs", "rust/qs_core/Cargo.toml", "rust/qs_core/pyproject.toml"} <= names
    missing = sorted(path.relative_to(ROOT).as_posix() for path in files
                     if POINTER not in "\n".join(path.read_text(encoding="utf-8").splitlines()[:2]))
    assert not missing, f"start these files with the line {POINTER!r}: {missing}"
