"""Check FCPXML documents in tests: well-formed always, and valid against
Apple's FCPXML 1.10 DTD when ``KITCUT_FCPXML_DTD`` names it.

The DTD is Apple's file and is not part of this repository. It fixes the root
version to 1.10, so a document that declares another version (kitcut writes
1.9) is checked as if it said 1.10: the structure is the same. Structure only:
a valid document can still be refused by Final Cut for its data.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from xml.dom.minidom import parseString

import pytest


def dtd_path() -> Path | None:
    p = os.environ.get("KITCUT_FCPXML_DTD")
    if not p or not Path(p).is_file() or shutil.which("xmllint") is None:
        return None
    return Path(p)


def dtd_errors(xml: str) -> str | None:
    """None when valid (or when no DTD is configured), else xmllint's message."""
    dtd = dtd_path()
    if dtd is None:
        return None
    patched = re.sub(r'<fcpxml version="[^"]+"', '<fcpxml version="1.10"', xml, count=1)
    with tempfile.NamedTemporaryFile("w", suffix=".fcpxml", delete=False, encoding="utf-8") as f:
        f.write(patched)
        tmp = f.name
    try:
        r = subprocess.run(["xmllint", "--noout", "--dtdvalid", str(dtd), tmp],
                           capture_output=True, text=True)
    finally:
        Path(tmp).unlink(missing_ok=True)
    return None if r.returncode == 0 else r.stderr.replace(tmp, "doc").strip()[:3000]


def check_doc(xml: str) -> str:
    """Assert ``xml`` is well-formed and (when the DTD is configured) valid."""
    parseString(xml)
    err = dtd_errors(xml)
    assert err is None, err
    return xml


def require_dtd() -> None:
    if dtd_path() is None:
        pytest.skip("set KITCUT_FCPXML_DTD to Apple's FCPXMLv1_10.dtd (and install xmllint) to validate")
