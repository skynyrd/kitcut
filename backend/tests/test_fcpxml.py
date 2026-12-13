"""Reel FCPXML transitions: auto clip-junctions + manual internal cut-joins.

`build_reel_fcpxml` probes the source media, so we stub ffmpeg_utils + the SFX
lookup. All clips here are 25fps → seq frame grid is (100, 2500), so N frames
serialize as f"{N*100}/2500s" (a 6-frame transition = "600/2500s").
"""
from pathlib import Path
from xml.dom.minidom import parseString

import pytest

from app import fcpxml
from app.models import CutRegion, Project, Reel


@pytest.fixture(autouse=True)
def stub_media(monkeypatch):
    monkeypatch.setattr(fcpxml.ffmpeg_utils, "start_timecode", lambda src: None)
    monkeypatch.setattr(fcpxml.ffmpeg_utils, "video_frame_count", lambda src: 100_000)
    # pretend the swipe SFX exists so the connected sound path runs deterministically
    monkeypatch.setattr(fcpxml, "_sfx_source", lambda: Path("/fake/Air Swipe 05.wav"))
    monkeypatch.setattr(
        fcpxml.ffmpeg_utils,
        "probe",
        lambda src: {"duration": 0.5, "audio_rate": 44100},
    )


def _clip(cid: str, duration: float = 10.0, cuts=None) -> Project:
    return Project(
        id=cid,
        name=cid,
        source_filename=f"{cid}.mov",
        duration=duration,
        width=1920,
        height=1080,
        fps=25.0,
        audio_rate=48000,
        language="en",
        cuts=cuts or [],
    )


def _cut(start: float, end: float, transition: bool = False) -> CutRegion:
    return CutRegion(id=f"c{start}", start=start, end=end, transition=transition)


def _reel(clips, disabled=None) -> Reel:
    return Reel(
        id="r",
        name="reel",
        clip_ids=[c.id for c in clips],
        disabled_junctions=disabled or [],
    )


def _build(clips, disabled=None, transitions=True) -> str:
    reel = _reel(clips, disabled)
    xml = fcpxml.build_reel_fcpxml(
        reel, [(c, Path(f"/fake/{c.id}.mov")) for c in clips], transitions=transitions
    )
    parseString(xml)  # must be well-formed
    return xml


def test_internal_cut_join_transition_on():
    # one clip, one silence cut 4..5 the user opted into → kept [(0,4),(5,10)]
    clip = _clip("a", cuts=[_cut(4.0, 5.0, transition=True)])
    xml = _build([clip])
    assert xml.count("<transition ") == 1
    assert 'duration="600/2500s"' in xml  # 6-frame Slide
    assert xml.count('ref="rSfx"') == 1  # one connected swipe (lane -1)
    assert 'lane="-1"' in xml
    # both edges trimmed half (3f): 100f→97 tail, 125f→122 head (start shifted +3)
    assert 'duration="9700/2500s"' in xml
    assert 'duration="12200/2500s"' in xml
    assert 'start="12800/2500s"' in xml


def test_internal_cut_join_off_by_default():
    clip = _clip("a", cuts=[_cut(4.0, 5.0)])  # transition defaults False
    xml = _build([clip])
    assert "<transition " not in xml
    assert xml.count('name="Air Swipe 05"') == 0
    # untrimmed: 0..4 = 100f, 5..10 = 125f
    assert 'duration="10000/2500s"' in xml
    assert 'duration="12500/2500s"' in xml


def test_clip_junction_auto_on_regression():
    a, b = _clip("a"), _clip("b")
    xml = _build([a, b])
    assert xml.count("<transition ") == 1
    assert 'duration="600/2500s"' in xml
    assert 'offset="24400/2500s"' in xml  # boundary(247) - half(3)
    assert xml.count('ref="rSfx"') == 1
    # both boundary clips trimmed: 250f → 247
    assert xml.count('duration="24700/2500s"') == 2


def test_clip_junction_disabled():
    a, b = _clip("a"), _clip("b")
    xml = _build([a, b], disabled=[a.id])
    assert "<transition " not in xml
    assert xml.count('duration="25000/2500s"') == 2  # untrimmed, full 250f each


def test_master_switch_off_suppresses_internal():
    clip = _clip("a", cuts=[_cut(4.0, 5.0, transition=True)])
    xml = _build([clip], transitions=False)
    assert "<transition " not in xml


def test_trim_window_sets_in_out_points():
    # src_in=2, src_out=8 of a 10s clip, no cuts → one interval 2..8:
    # start = 2s = 50f → "5000/2500s", duration = 6s = 150f → "15000/2500s"
    clip = _clip("a")
    clip.src_in = 2.0
    clip.src_out = 8.0
    xml = _build([clip], transitions=False)
    # the single asset-clip reads 2s into the source for 6s
    assert '<asset-clip ref="a0" name="a 1" offset="0/2500s" start="5000/2500s" duration="15000/2500s"' in xml
    assert xml.count("<asset-clip ") == 1


def test_short_handles_skip_transition():
    # cut 0.1..0.2 leaves a tiny head interval (0..0.1 = ~2.5f < 12f) → no transition
    clip = _clip("a", cuts=[_cut(0.1, 5.0, transition=True)])
    xml = _build([clip])
    assert "<transition " not in xml


# ── Subtitle wrapping + contrast (reference: reference_subtitle.fcpxmld) ──
REF_LONG = (
    "Şurada bir tane Avustralya formalı bir tane "
    "Avustralya formalı bir arkadaş var ama o da Türk galiba."
)


def test_wrap_long_subtitle_balances_into_two_lines():
    wrapped, n = fcpxml._wrap_subtitle(REF_LONG)
    assert n == 2
    assert wrapped.split("\n") == [
        "Şurada bir tane Avustralya formalı bir tane",
        "Avustralya formalı bir arkadaş var ama o da Türk galiba.",
    ]


def test_wrap_short_subtitle_unchanged():
    short = "Sydney'in merkezinde Avustralyalı Türkler olarak toplandık."  # 59 chars
    wrapped, n = fcpxml._wrap_subtitle(short)
    assert n == 1 and wrapped == short


def test_title_short_keeps_baseline_position_and_has_stroke():
    piece = fcpxml._subtitle_piece(True, "en", 1, "0s", "10s", "hello there")
    assert 'value="0 -466"' in piece  # single line → baseline
    assert 'strokeWidth="-1.5"' in piece  # contrast outline on every subtitle
    assert "strokeColor=" in piece


def test_title_long_wraps_and_moves_up_one_line():
    piece = fcpxml._subtitle_piece(True, "en", 1, "0s", "10s", REF_LONG)
    assert 'value="0 -386"' in piece  # 2 lines → -466 + 80
    assert "Avustralya formalı bir arkadaş var ama o da Türk galiba.</text-style>" in piece


# ── text that needs escaping ─────────────────────────────────────────────────

ODD_TEXT = 'Sonra "evet" dedi & <güldü>'


def _odd_clip() -> Project:
    from app.models import Segment, Word

    toks = ODD_TEXT.split()
    words = [Word(text=" " + t, start=1 + k * 0.5, end=1.4 + k * 0.5) for k, t in enumerate(toks)]
    c = _clip("a")
    c.name = 'Çekim "son" & <2>\x0b'  # a control character XML does not allow
    c.segments = [Segment(id=0, start=1.0, end=3.4, text=ODD_TEXT, words=words)]
    return c


@pytest.mark.parametrize("subtitle_mode", ["title", "captions"])
def test_quotes_in_words_and_names_keep_the_document_readable(subtitle_mode):
    """A double quote in a transcript word, a clip name or the reel name used
    to end the attribute it was written into, so the file could not be read."""
    c = _odd_clip()
    reel = Reel(id="r", name='Reel "bir" & <iki>', clip_ids=["a"])
    xml = fcpxml.build_reel_fcpxml(
        reel, [(c, Path("/fake/a.mov"))], subtitle_mode=subtitle_mode, transitions=False
    )
    doc = parseString(xml)
    (sub,) = doc.getElementsByTagName("title" if subtitle_mode == "title" else "caption")
    assert sub.getAttribute("name") == ODD_TEXT
    style = sub.getElementsByTagName("text")[0].getElementsByTagName("text-style")[0]
    assert " ".join(style.firstChild.data.split()) == ODD_TEXT
    assert doc.getElementsByTagName("asset")[0].getAttribute("name") == 'Çekim "son" & <2>'
    assert doc.getElementsByTagName("project")[0].getAttribute("name") == 'Reel "bir" & <iki> (kitcut)'


def test_quotes_keep_the_single_clip_document_readable():
    c = _odd_clip()
    doc = parseString(fcpxml.build_fcpxml(c, Path("/fake/a.mov")))
    (sub,) = doc.getElementsByTagName("title")
    assert sub.getAttribute("name") == ODD_TEXT
    assert doc.getElementsByTagName("asset")[0].getAttribute("name") == 'Çekim "son" & <2>'


def test_a_clip_without_a_sound_stream_claims_no_sound():
    """In the single-clip export and in the older reel export alike; a clip
    with sound says what it said."""
    silent = _clip("screen")
    silent.audio_rate = None  # (read when the clip was added: no sound stream)
    doc = parseString(fcpxml.build_fcpxml(silent, Path("/fake/screen.mov")))
    (asset,) = doc.getElementsByTagName("asset")
    assert asset.getAttribute("hasVideo") == "1" and asset.getAttribute("hasAudio") == "0"
    assert not any(asset.hasAttribute(a) for a in ("audioSources", "audioChannels", "audioRate"))
    assert asset.getAttribute("format") == "r1"

    talk = _clip("talk")
    doc = parseString(_build([talk, silent], transitions=False))
    by_name = {a.getAttribute("name"): a for a in doc.getElementsByTagName("asset")}
    assert by_name["screen"].getAttribute("hasAudio") == "0"
    assert not any(by_name["screen"].hasAttribute(a) for a in ("audioSources", "audioChannels", "audioRate"))
    assert [by_name["talk"].getAttribute(a) for a in ("hasAudio", "audioSources", "audioChannels", "audioRate")] == [
        "1", "1", "2", "48000"]
    assert fcpxml.asset_sound(talk, "f0") == 'hasAudio="1" format="f0" audioSources="1" audioChannels="2" audioRate="48000"'


def test_escape_handles_attribute_and_text_content():
    assert fcpxml.escape('a "b" & <c>') == "a &quot;b&quot; &amp; &lt;c&gt;"
    assert fcpxml.escape("tab\tnew\nline") == "tab\tnew\nline"  # allowed, kept
    assert fcpxml.escape("x\x00\x08\x0b\x1fy￾") == "xy"
