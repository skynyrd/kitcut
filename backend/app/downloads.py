"""File names for downloads that survive HTTP."""
from __future__ import annotations

import re
import unicodedata
from urllib.parse import quote

_TR_ASCII = str.maketrans("çğıöşüÇĞİÖŞÜâîûÂÎÛ", "cgiosuCGIOSUaiuAIU")


def ascii_name(name: str, fallback: str = "kitcut") -> str:
    """``name`` in plain ASCII: Turkish letters become their nearest Latin
    ones, accents are dropped, anything else unusual becomes ``_``. The
    extension is kept; a name with nothing left gets ``fallback``."""
    stem, dot, ext = name.rpartition(".")
    if not dot or not re.fullmatch(r"[A-Za-z0-9]{1,8}", ext):
        stem, ext = name, ""
    plain = unicodedata.normalize("NFKD", stem.translate(_TR_ASCII)).encode("ascii", "ignore").decode()
    plain = re.sub(r"[^A-Za-z0-9._ -]+", "_", plain).strip(" ._")
    return (plain or fallback) + (f".{ext}" if ext else "")


def attachment(filename: str, fallback: str = "kitcut") -> dict[str, str]:
    """The header that makes a response a download called ``filename``.

    Header values are Latin-1, so a name with ı, ş or ğ in it cannot go there
    as it is. It goes twice instead (RFC 6266): an ASCII form for old clients,
    and the real name, UTF-8 percent-encoded, for the rest."""
    return {"Content-Disposition": f'attachment; filename="{ascii_name(filename, fallback)}"; '
                                   f"filename*=UTF-8''{quote(filename, safe='')}"}
