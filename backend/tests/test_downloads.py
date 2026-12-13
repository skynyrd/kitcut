"""Download names (app/downloads.py): what goes into the Content-Disposition
header must survive HTTP, whose header values are Latin-1."""

from __future__ import annotations

from urllib.parse import quote

import pytest

from app import downloads


@pytest.mark.parametrize("name, plain", [
    ("Vlog 12.fcpxml", "Vlog 12.fcpxml"),
    ("Işık ve gölge.fcpxml", "Isik ve golge.fcpxml"),
    ("ÇĞİÖŞÜ çğıöşü.srt", "CGIOSU cgiosu.srt"),
    ("Kamera incelemesi: Şişli çekimi.tr.vtt", "Kamera incelemesi_ Sisli cekimi.tr.vtt"),
    ("café déjà vu.fcpxml", "cafe deja vu.fcpxml"),
    ("日本語.fcpxml", "kitcut.fcpxml"),          # nothing left of the name: the fallback, the extension stays
    ("  ..  ", "kitcut"),
    ("no extension", "no extension"),
    ('a"b\\c/d.fcpxml', "a_b_c_d.fcpxml"),       # nothing that could end the quoted name early
    ("v1.2 final.cut", "v1.2 final.cut"),
])
def test_ascii_name(name, plain):
    assert downloads.ascii_name(name) == plain
    downloads.ascii_name(name).encode("ascii")


def test_fallback_is_the_callers():
    assert downloads.ascii_name("ğ.srt", "subtitles") == "g.srt"
    assert downloads.ascii_name("日本.srt", "subtitles") == "subtitles.srt"


@pytest.mark.parametrize("name", ["Işık ve gölge.fcpxml", "日本語 🎬.fcpxml", "plain.fcpxml", 'q"uo;te.fcpxml'])
def test_attachment_header_survives_http(name):
    header = downloads.attachment(name)["Content-Disposition"]
    header.encode("latin-1")  # what the server does with every header value
    assert header.startswith('attachment; filename="')
    assert header.endswith("filename*=UTF-8''" + quote(name, safe=""))
    # the quoted fallback holds no quote, backslash or semicolon of the name
    fallback = header[len('attachment; filename="'):header.index('"; filename*=')]
    assert not set(fallback) & set('"\\;')
