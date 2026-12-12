"""Subtitle cues (app/subtitles.py): words on the finished timeline, cue
breaking and timing, line wrapping, SRT/VTT.

Property tests run random Turkish and English transcripts through
`build_cues` and check the hard rules on every cue; hand-written cases check
each break preference in both languages. The comparison with the Final Cut
exporter's timeline is in test_subtitles_timeline.py."""

from __future__ import annotations

import math
import random
import re
import time
from fractions import Fraction

import pytest

from app import llm
from app import subtitles as sub
from app.models import CutRegion, Project, Segment, Word
from app.subtitles import CueRules, SubWord, build_cues, to_srt, to_vtt, wrap
from tests import stub_claude


@pytest.fixture(autouse=True)
def never_real_claude(monkeypatch):
    """Nothing here may reach the real `claude` CLI."""
    stub_claude.clean_env(monkeypatch)
    monkeypatch.setenv("KITCUT_LLM", "off")
    monkeypatch.setattr(llm, "_status_cache", None)


# ---- helpers ------------------------------------------------------------------------------


def speak(text: str, *, t0: float = 0.0, lang: str = "tr", rate: float = 14.0,
          pauses: dict[int, float] | None = None, clip: str = "a", sentence_pause: float = 0.35,
          comma_pause: float = 0.12) -> list[SubWord]:
    """Words of `text` as spoken at about `rate` characters per second, with
    a short silence after sentences and commas; `pauses` adds silence after
    word k (0-based)."""
    out = []
    t = t0
    for k, tok in enumerate(text.split()):
        dur = max(0.12, len(tok) / rate)
        out.append(SubWord(text=tok, start=round(t, 4), end=round(t + dur, 4), clip_id=clip,
                           seg_id=0, word_idx=k, lang=lang, src_start=t, src_end=t + dur, piece=0))
        t += dur + 0.04
        if re.search(r"[.!?…]$", tok):
            t += sentence_pause
        elif tok.endswith(","):
            t += comma_pause
        if pauses and k in pauses:
            t += pauses[k]
    return out


def joined(cues) -> str:
    return " ".join(c.text for c in cues)


def lines_of(cues) -> list[str]:
    return [line for c in cues for line in c.lines]


def cue_of_word(cues, k: int):
    return next(c for c in cues if c.first <= k < c.last)


TR_WORDS = (
    "kamera ekran batarya lens objektif görüntü video ışık renk ses mikrofon menü tuş "
    "kayıt dosya kart kutu çanta tripod gimbal açı odak netlik pozlama beyaz denge sensör "
    "gerçekten açıkçası özellikle sadece biraz oldukça çok daha yine hâlâ şimdi bugün "
    "yarın geçen sonra önce burada şurada orada güzel iyi kötü hızlı yavaş büyük küçük "
    "hafif ağır pahalı ucuz yeni eski kolay zor net parlak karanlık "
    "çekiyorum çekebiliyorsunuz kullanıyorum bakalım görüyorsunuz anlatayım düşünüyorum "
    "beğendim istemiyorum geliyor çalışıyor oluyor yapıyor değiştirebiliyorsunuz "
    "çektiğimde baktığınızda kullanırken açınca çekerek basıp ayarladıktan "
    "bunu şunu onu bizim sizin benim kendi tamamen kesinlikle muhtemelen"
).split()
TR_GLUE = ["mi", "mı", "mu", "mü", "misiniz", "musunuz", "de", "da", "ki", "ile", "için", "gibi", "kadar"]
TR_CONJ = ["ve", "ama", "çünkü", "fakat", "ancak", "veya"]
EN_WORDS = (
    "camera screen battery lens image video light colour sound microphone menu button "
    "file card box bag tripod gimbal angle focus sharpness exposure sensor really honestly "
    "especially only quite very more still now today yesterday later before here there "
    "good bad fast slow big small light heavy expensive cheap new old easy hard bright dark "
    "shoot use look show think like want comes works gets makes change shooting using "
    "looking showing this that my your our their everything something nothing"
).split()
EN_SMALL = ["a", "an", "the", "to", "in", "on", "at", "with", "for", "of", "from", "about"]
EN_CONJ = ["and", "but", "because", "or", "so", "which"]
UNITS = ["gram", "mm", "fps", "saniye", "dakika", "GB", "mAh", "kg", "TL"]


def random_text(rng: random.Random, lang: str, n_sentences: int) -> str:
    out = []
    for _ in range(n_sentences):
        n = rng.randint(2, 18)
        ws = []
        for k in range(n):
            r = rng.random()
            if lang == "tr":
                if r < 0.08 and ws:
                    ws.append(rng.choice(TR_GLUE))
                elif r < 0.14 and ws:
                    ws.append(rng.choice(TR_CONJ))
                elif r < 0.18:
                    ws += [str(rng.choice([2, 4, 12, 60, 250, 680, 1080, 2024])), rng.choice(UNITS)]
                else:
                    ws.append(rng.choice(TR_WORDS))
            else:
                if r < 0.15:
                    ws += [rng.choice(EN_SMALL), rng.choice(EN_WORDS)]
                elif r < 0.21 and ws:
                    ws.append(rng.choice(EN_CONJ))
                elif r < 0.24:
                    ws += [str(rng.choice([2, 4, 12, 60, 250, 680, 1080, 2024])), rng.choice(UNITS)]
                else:
                    ws.append(rng.choice(EN_WORDS))
            if rng.random() < 0.07 and k < n - 1:
                ws[-1] += ","
        ws[0] = ws[0][:1].upper() + ws[0][1:]
        r = rng.random()
        if r < 0.75:
            ws[-1] += rng.choice(".....?!")
        elif r < 0.85:
            ws[-1] += "..."
        # else: no punctuation at all (speech recognition sometimes leaves it out)
        out.append(" ".join(ws))
    return " ".join(out)


def random_words(rng: random.Random, lang: str, n_sentences: int = 40, clips: int = 2) -> list[SubWord]:
    """Random speech: speaking rate varies by stretch (some faster than a
    subtitle can be read), random hesitations, long pauses, and clip joins."""
    text = random_text(rng, lang, n_sentences).split()
    words, t = [], 0.0
    rate = rng.uniform(10, 22)
    clip = 0
    for k, tok in enumerate(text):
        if rng.random() < 0.05:
            rate = rng.uniform(9, 24)
        if clips > 1 and rng.random() < 0.01:
            clip = min(clip + 1, clips - 1)
        dur = max(0.08, len(tok) / rate * rng.uniform(0.8, 1.2))
        words.append(SubWord(text=tok, start=round(t, 3), end=round(t + dur, 3), clip_id=f"c{clip}",
                             seg_id=k // 12, word_idx=k % 12, lang=lang, src_start=t, src_end=t + dur,
                             piece=k // 25))
        t += dur + rng.choice([0.0, 0.02, 0.05, 0.1])
        r = rng.random()
        if re.search(r"[.!?]$", tok):
            t += rng.uniform(0.05, 0.9)
        elif r < 0.04:
            t += rng.uniform(0.5, 2.5)
        elif r < 0.1:
            t += rng.uniform(0.15, 0.45)
    return words


def check_cues(words: list[SubWord], cues, rules: CueRules, frame_s: float | None = None,
               timeline_end: float | None = None) -> None:
    """The hard rules every result must keep."""
    eps = 1e-6
    fs = frame_s or sub.DEFAULT_FRAME_S
    gap = rules.min_gap_frames * fs
    # every word exactly once, in order, nothing else
    assert [r for c in cues for r in c.refs] == [w.ref for w in words]
    assert [(c.first, c.last) for c in cues] == list(
        zip([c.first for c in cues], [c.first for c in cues[1:]] + [len(words)])
    )
    assert cues[0].first == 0 and all(a.last == b.first for a, b in zip(cues, cues[1:]))
    for k, c in enumerate(cues):
        assert c.lines and all(c.lines), c
        assert " ".join(c.lines).split() == [w.text for w in words[c.first:c.last]] or (
            # a punctuation-only word is attached without a space
            "".join(c.lines).replace(" ", "") == "".join(w.text for w in words[c.first:c.last])
        )
        single = c.last - c.first == 1
        if not single:
            assert len(c.lines) <= rules.max_lines, c.lines
            assert all(len(x) <= rules.max_chars for x in c.lines), c.lines
            # speech inside one cue never runs longer than the maximum duration
            assert words[c.last - 1].end - words[c.first].start <= rules.max_duration + eps
        assert c.end - c.start <= rules.max_duration + fs + eps
        assert c.end > c.start
        # appears at most lead_s before its first word
        assert c.start >= words[c.first].start - rules.lead_s - eps
        if frame_s:
            for t in (c.start, c.end):
                assert abs(t / frame_s - round(t / frame_s)) < 1e-6, t
        if k + 1 < len(cues):
            nxt = cues[k + 1]
            assert nxt.start >= c.end + gap - eps, (c, nxt)
            assert c.slot_end <= nxt.start - gap + eps
            # minimum duration, unless the next cue had to start
            if c.end - c.start < rules.min_duration - eps:
                assert nxt.start - c.end <= gap + fs + eps, (c, nxt)
        elif timeline_end is not None:
            assert c.end <= timeline_end + eps
            if c.end - c.start < rules.min_duration - eps:
                assert c.end >= timeline_end - fs - eps
        else:
            assert c.end - c.start >= rules.min_duration - eps


# ---- rules -----------------------------------------------------------------------------


class TestRules:
    def test_defaults(self):
        r = CueRules()
        assert (r.max_lines, r.max_chars, r.min_duration, r.max_duration, r.max_cps, r.min_gap_frames) == (
            2, 42, 1.0, 6.0, 17.0, 2)

    def test_partial_update_and_validation(self):
        r = CueRules.from_dict({"max_chars": 37, "max_cps": 15})
        assert r.max_chars == 37 and r.max_cps == 15.0 and r.max_lines == 2
        assert isinstance(r.max_chars, int)
        r2 = CueRules.from_dict({"max_lines": 1}, r)
        assert r2.max_chars == 37 and r2.max_lines == 1
        for bad, msg in [
            ({"max_chars": 5}, "between"),
            ({"colour": 1}, "unknown"),
            ({"max_lines": 1.5}, "whole"),
            ({"max_cps": "fast"}, "number"),
            ({"max_cps": True}, "number"),
            ({"min_duration": 3.0, "max_duration": 2.5}, "shorter"),
        ]:
            with pytest.raises(ValueError, match=msg):
                CueRules.from_dict(bad)


# ---- properties over random transcripts ------------------------------------------------------


class TestProperties:
    @pytest.mark.parametrize("lang", ["tr", "en"])
    @pytest.mark.parametrize("seed", range(8))
    def test_random_transcripts_keep_every_hard_rule(self, lang, seed):
        rng = random.Random(seed * 31 + (lang == "en"))
        words = random_words(rng, lang)
        frame_s = rng.choice([None, 1 / 25, 1001 / 30000, 1 / 60])
        end = words[-1].end + rng.choice([0.0, 0.3, 5.0])
        cues = build_cues(words, CueRules(), lang, frame_s=frame_s, timeline_end=end)
        check_cues(words, cues, CueRules(), frame_s, end)

    @pytest.mark.parametrize("seed", range(6))
    def test_other_rules_are_kept_too(self, seed):
        rng = random.Random(100 + seed)
        rules = CueRules(max_lines=rng.choice([1, 2, 3]), max_chars=rng.choice([24, 32, 37, 42]),
                         min_duration=rng.choice([0.8, 1.2]), max_duration=rng.choice([4.0, 7.0]),
                         max_cps=rng.choice([12.0, 17.0, 21.0]), min_gap_frames=rng.choice([0, 2, 3]))
        lang = rng.choice(["tr", "en"])
        words = random_words(rng, lang, 30)
        cues = build_cues(words, rules, lang, frame_s=1 / 25)
        check_cues(words, cues, rules, 1 / 25)

    @pytest.mark.parametrize("lang", ["tr", "en"])
    def test_soft_preferences_hold_on_random_text(self, lang):
        """Not hard limits, but in running speech they should not lose: no
        line or cue ends on an English article or "to" or on a number before
        its unit, no line starts with a Turkish particle. Only a real pause
        (the speaker stopped there) may override them. One-word cues and
        lines stay rare even in this random text full of pauses."""
        rng = random.Random(5 if lang == "tr" else 6)
        units = {u.lower() for u in UNITS}
        particles = {"mi", "mı", "mu", "mü", "misiniz", "musunuz", "de", "da", "ki", "ile", "için", "gibi"}
        cues_total = one_word_cues = one_word_lines = 0
        bad = []
        for _ in range(6):
            words = random_words(rng, lang, 50)
            cues = build_cues(words, CueRules(), lang)
            cues_total += len(cues)
            def pause(k: int, words=words) -> float:  # silence before word k
                return 9.9 if k <= 0 or k >= len(words) else words[k].start - words[k - 1].end

            breaks = []  # word index after every line or cue break
            for c in cues:
                # a word between two real pauses is its own cue, rightly
                one_word_cues += c.last - c.first == 1 and min(pause(c.first), pause(c.last)) < 0.5
                k = c.first
                for x, y in zip(c.lines, c.lines[1:]):
                    k += len(x.split())
                    one_word_lines += (len(x.split()) == 1 or len(y.split()) == 1) and pause(k) < 0.5
                    breaks.append(k)
                breaks.append(c.last)
            for k in breaks:
                if k >= len(words) or pause(k) >= 0.5:
                    continue
                last, first = words[k - 1].text.lower(), words[k].text.lower()
                if lang == "en" and last in ("a", "an", "the", "to"):
                    bad.append((last, first))
                if lang == "tr" and first in particles and last[-1].isalpha():
                    bad.append((last, first))
                if last.isdigit() and first in units:
                    bad.append((last, first))
        assert bad == []
        assert one_word_cues <= cues_total * 0.01
        assert one_word_lines <= cues_total * 0.01

    def test_deterministic(self):
        rng = random.Random(3)
        words = random_words(rng, "tr", 30)
        a = build_cues(words, CueRules(), "tr", frame_s=1 / 25)
        b = build_cues(words, CueRules(), "tr", frame_s=1 / 25)
        assert [c.to_dict() for c in a] == [c.to_dict() for c in b]

    def test_nine_thousand_words_well_under_a_second(self):
        rng = random.Random(9)
        words: list[SubWord] = []
        while len(words) < 9000:
            more = random_words(rng, "tr", 60)
            shift = words[-1].end + 0.5 if words else 0.0
            for w in more:
                w.start += shift
                w.end += shift
            words += more
        words = words[:9000]
        build_cues(words[:500], CueRules(), "tr")  # warm up
        t = time.perf_counter()
        cues = build_cues(words, CueRules(), "tr", frame_s=1001 / 30000)
        took = time.perf_counter() - t
        assert sum(c.last - c.first for c in cues) == 9000
        assert took < 1.0, f"{took:.2f} s"

    def test_empty_and_single_word(self):
        assert build_cues([], CueRules()) == []
        (c,) = build_cues(speak("Merhaba."), CueRules())
        assert c.lines == ["Merhaba."] and c.end - c.start >= 1.0

    def test_word_longer_than_a_line_gets_its_own_cue(self):
        long = "https://www.example.com/cok/uzun/bir/adres/burada/bitmiyor"
        words = speak(f"Linki buraya bırakıyorum {long} oradan bakabilirsiniz.")
        cues = build_cues(words, CueRules())
        assert next(c for c in cues if long in c.text).lines == [long]
        assert all(len(x) <= 42 for c in cues for x in c.lines if x != long)


# ---- break preferences, Turkish and English ------------------------------------------------------


class TestBreaks:
    def test_cues_end_at_sentence_ends(self):
        text = ("Bugün size yeni kameramı tanıtacağım. Önce kutudan çıkaralım. "
                "İçinden iki batarya ve bir şarj aleti çıkıyor. Ekran tamamen dönebiliyor. "
                "Bu da vlog çekenler için büyük bir avantaj.")
        cues = build_cues(speak(text), CueRules())
        assert all(c.text.endswith(".") for c in cues), [c.text for c in cues]
        en = ("Today I want to show you my new camera. First let's unbox it. "
              "There are two batteries and a charger inside. The screen flips all the way around. "
              "That is a big plus for vloggers.")
        cues = build_cues(speak(en, lang="en"), CueRules(), "en")
        assert all(c.text.endswith(".") for c in cues), [c.text for c in cues]

    def test_two_sentences_rarely_share_a_cue(self):
        text = ("Bu kamera gerçekten çok hafif. Elinizde neredeyse hiç ağırlık hissetmiyorsunuz. "
                "Uzun çekimlerde bu çok önemli. Ben bütün gün taşıdım ve hiç yorulmadım.")
        cues = build_cues(speak(text), CueRules())
        assert len(cues) == 4

    def test_a_real_pause_ends_the_cue_even_without_punctuation(self):
        # speech recognition without punctuation; the speaker stops for 0.7 s
        text = "şimdi ekranı açalım menüye bakalım burada çok fazla ayar var aslında"
        k = text.split().index("bakalım")
        cues = build_cues(speak(text, pauses={k: 0.7}), CueRules())
        assert any(c.last == k + 1 for c in cues), [c.text for c in cues]
        en = "now let's open the screen and look at the menu there are lots of settings here"
        k = en.split().index("menu")
        cues = build_cues(speak(en, lang="en", pauses={k: 0.8}), CueRules(), "en")
        assert any(c.last == k + 1 for c in cues), [c.text for c in cues]

    def test_a_short_pause_left_by_a_cut_does_not_split_a_short_sentence(self):
        text = "Bu ayarı her zaman açık tutuyorum."
        words = speak(text, pauses={2: 0.15})
        words[3].piece = 1  # a silence was cut there, leaving 0.15 s
        cues = build_cues(words, CueRules())
        assert len(cues) == 1

    def test_long_sentence_breaks_at_the_comma(self):
        text = ("Kutunun içinde kameranın kendisi ve iki tane yedek batarya var, "
                "ayrıca kısa bir kullanım kılavuzu da koymuşlar.")
        cues = build_cues(speak(text, comma_pause=0.05), CueRules())
        ends = [line for c in cues for line in c.lines]
        assert any(x.endswith("var,") for x in ends), [c.lines for c in cues]
        en = ("Inside the box you get the camera body and two spare batteries, "
              "and they also included a short printed manual.")
        cues = build_cues(speak(en, lang="en", comma_pause=0.05), CueRules(), "en")
        assert any(x.endswith("batteries,") for c in cues for x in c.lines), [c.lines for c in cues]

    @pytest.mark.parametrize("conj", ["ve", "ama", "çünkü", "fakat", "ancak", "veya"])
    def test_turkish_conjunctions_start_the_line(self, conj):
        text = f"Akşam ışığında kamera biraz zorlanıyor {conj} odak arıyor bazen"
        lines = wrap(text, CueRules(), "tr")
        assert len(lines) == 2 and lines[1].startswith(conj + " "), lines
        cues = build_cues(speak(text + "."), CueRules())
        assert len(cues) == 1 and cues[0].lines[1].startswith(conj + " "), cues[0].lines

    @pytest.mark.parametrize("conj", ["and", "but", "because", "or"])
    def test_english_conjunctions_start_the_line(self, conj):
        text = f"The battery lasts about two full hours {conj} charges over a cable"
        lines = wrap(text, CueRules(), "en")
        assert len(lines) == 2 and lines[1].startswith(conj + " "), lines

    def test_no_one_word_cue_or_last_line(self):
        # 51 characters: a greedy break would leave "ekranı." alone
        text = "Bu kameranın en sevdiğim özelliği kesinlikle ekranı."
        (c,) = build_cues(speak(text), CueRules())
        assert len(c.lines) == 2 and all(len(x.split()) >= 2 for x in c.lines), c.lines
        en = "What I like most about this camera is the flip screen."
        (c,) = build_cues(speak(en, lang="en"), CueRules(), "en")
        assert all(len(x.split()) >= 2 for x in c.lines), c.lines
        # a short word left over after a long sentence joins its neighbours
        text = ("Bu objektif portre çekimleri için gerçekten çok iyi sonuç veriyor bence. "
                "Evet. Şimdi videoya geçelim ve biraz çekim yapalım.")
        cues = build_cues(speak(text, sentence_pause=0.1), CueRules())
        assert all(c.last - c.first > 1 for c in cues), [c.text for c in cues]

    def test_lines_are_balanced_with_the_longer_one_below(self):
        for text, lang in [
            ("Bu kameranın en sevdiğim özelliği kesinlikle ekranı.", "tr"),
            ("Bu ayarı değiştirdiğinizde görüntü biraz daha yumuşak oluyor.", "tr"),
            ("The autofocus tracks faces really well even in low light.", "en"),
        ]:
            lines = wrap(text, CueRules(), lang)
            assert len(lines) == 2
            assert abs(len(lines[0]) - len(lines[1])) <= 12, lines
        lines = wrap("Bu kameranın en sevdiğim özelliği kesinlikle ekranı.", CueRules(), "tr")
        assert len(lines[0]) <= len(lines[1]), lines

    def test_numbers_stay_with_their_units(self):
        # the balanced split would fall between "250" and "gram"
        cases = [
            ("Bu objektifin toplam ağırlığı sadece 250 gram olduğu için çok rahat", "tr", "250", "gram"),
            ("Bu karttan okuma hızı neredeyse 300 MB saniye olarak ölçülüyor", "tr", "300", "MB"),
            ("The whole kit including the lens weighs 680 grams which is light", "en", "680", "grams"),
            ("Kamera gövdesi yüzde 40 daha hafif ve çok daha küçük olmuş", "tr", "yüzde", "40"),
        ]
        for text, lang, a, b in cases:
            lines = wrap(text, CueRules(), lang)
            for x, y in zip(lines, lines[1:]):
                assert not (x.split()[-1] == a and y.split()[0] == b), lines

    @pytest.mark.parametrize("particle", ["mi", "mı", "mu", "mü", "misiniz", "mıydı", "musunuz"])
    def test_turkish_question_particles_stay_on_the_previous_line(self, particle):
        text = f"Peki sizce bu kamera gerçekten bu fiyata değer {particle} bunu birlikte görelim"
        lines = wrap(text, CueRules(), "tr")
        assert not any(x.split()[0] == particle for x in lines[1:]), lines
        words = speak(text)
        cues = build_cues(words, CueRules())
        for c in cues:
            assert c.lines[0].split()[0] != particle, [c.lines for c in cues]

    @pytest.mark.parametrize("particle", ["de", "da", "ki", "ile", "için", "gibi"])
    def test_turkish_leaning_words_stay_with_the_word_before(self, particle):
        text = f"Sonuçta bu yeni kameranın görüntüsü {particle} gerçekten beklediğimden çok daha iyi çıktı"
        lines = wrap(text, CueRules(), "tr")
        assert not any(x.split()[0] == particle for x in lines[1:]), lines
        cues = build_cues(speak(text), CueRules())
        assert all(c.lines[0].split()[0] != particle for c in cues), [c.lines for c in cues]

    @pytest.mark.parametrize("small", ["the", "a", "to", "with", "of", "for"])
    def test_english_small_words_do_not_end_a_line(self, small):
        text = f"I have been using this camera for a while now {small} test everything properly"
        lines = wrap(text, CueRules(), "en")
        assert not any(x.split()[-1] == small for x in lines[:-1]), lines

    def test_english_article_never_ends_a_cue(self):
        text = ("I took this camera on a long trip through the mountains last summer and the "
                "battery lasted the whole day without any problems at all which surprised me")
        cues = build_cues(speak(text, lang="en", rate=16), CueRules(), "en")
        assert len(cues) > 1
        for c in cues:
            for x in c.lines:
                assert x.split()[-1] not in ("a", "the", "to", "on"), [c.lines for c in cues]

    def test_clips_in_other_languages_follow_their_own_rules(self):
        tr_words = speak("Bu kameranın görüntüsü gerçekten çok güzel çıkıyor.", lang="tr")
        en_words = speak("And this is what the footage looks like at night.", lang="en",
                         t0=tr_words[-1].end + 1.0, clip="b")
        cues = build_cues(tr_words + en_words, CueRules(), "tr")
        assert [c.lang for c in cues] == ["tr", "en"]


# ---- timing --------------------------------------------------------------------------------------


class TestTiming:
    def test_lead_and_linger(self):
        words = speak("Bugün yeni kameramı tanıtacağım.", t0=2.0)
        (c,) = build_cues(words, CueRules())
        assert c.start == pytest.approx(2.0 - 0.08)
        assert c.end >= words[-1].end + 0.3 - 1e-9

    def test_linger_never_runs_into_the_next_cue(self):
        a = speak("Bugün yeni kameramı tanıtacağım.", t0=0.0)
        b = speak("Önce kutuyu açalım.", t0=a[-1].end + 0.15)
        for i, w in enumerate(b):
            w.word_idx = 10 + i
        cues = build_cues(a + b, CueRules(), frame_s=1 / 25)
        assert len(cues) == 2
        assert cues[1].start == pytest.approx(round((b[0].start - 0.08) * 25 + 0.4999) / 25, abs=0.041)
        assert cues[1].start - cues[0].end == pytest.approx(2 / 25)

    def test_small_gaps_are_closed_to_the_minimum(self):
        a = speak("Bugün yeni kameramı tanıtacağım.")
        b = speak("Önce kutuyu açalım.", t0=a[-1].end + 0.6)
        for i, w in enumerate(b):
            w.word_idx = 10 + i
        cues = build_cues(a + b, CueRules(), frame_s=1 / 25)
        gap = cues[1].start - cues[0].end
        assert gap == pytest.approx(2 / 25) or gap >= 0.25 - 1e-9

    def test_reading_speed_borrows_from_the_following_silence(self):
        # 40 characters said in about 1.3 s, then 2 s of silence
        words = speak("Bunu kesinlikle denemenizi tavsiye ederim.", rate=32)
        (c,) = build_cues(words, CueRules())
        assert len(c.text) / (c.end - c.start) <= 17.0 + 1e-6
        assert "fast" not in c.flags

    def test_too_fast_when_the_next_cue_follows_at_once(self):
        # two long sentences said quickly, back to back: they cannot share a
        # cue, and the first cannot stay long enough to be read
        a = speak("Bunu kesinlikle denemenizi tavsiye ederim çünkü gerçekten çok işe yarıyor.", rate=30)
        b = speak("Şimdi bir de gece çekimlerine bakalım ve sonuçları birlikte değerlendirelim.",
                  t0=a[-1].end + 0.05, rate=30)
        for i, w in enumerate(b):
            w.word_idx = 20 + i
        cues = build_cues(a + b, CueRules(), frame_s=1 / 25)
        assert len(cues) >= 2
        for x, y in zip(cues, cues[1:]):
            assert y.start - x.end >= 2 / 25 - 1e-9
        assert any("fast" in c.flags for c in cues)

    def test_minimum_duration(self):
        (c,) = build_cues(speak("Evet."), CueRules())
        assert c.end - c.start >= 1.0 - 1e-9

    def test_max_duration_splits_long_slow_speech(self):
        words = speak("Bu menüde gerçekten çok ayar var", rate=3)  # slow: ~11 s
        cues = build_cues(words, CueRules())
        assert len(cues) >= 2
        assert all(c.end - c.start <= 6.0 + 1e-9 for c in cues)

    def test_frame_grid(self):
        fs = 1001 / 30000
        words = speak("Bugün yeni kameramı tanıtacağım. Önce kutudan çıkaralım.", t0=1.234)
        cues = build_cues(words, CueRules(), frame_s=fs)
        for c in cues:
            for t in (c.start, c.end, c.slot_end):
                assert abs(t / fs - round(t / fs)) < 1e-6

    def test_last_cue_stays_inside_the_video(self):
        words = speak("Görüşmek üzere.", t0=5.0)
        end = words[-1].end + 0.1
        (c,) = build_cues(words, CueRules(), frame_s=1 / 25, timeline_end=end)
        assert c.end <= end + 1e-9

    def test_timing_flags(self):
        # a long sentence said very fast, with the next one right behind it
        words = speak("Bunu kesinlikle denemenizi tavsiye ederim çünkü gerçekten çok işe yarıyor.", rate=45)
        nxt = speak("Sonraki konuya geçelim ve ayarları tek tek konuşalım arkadaşlar.",
                    t0=words[-1].end + 0.02, rate=45)
        for i, w in enumerate(nxt):
            w.word_idx = 50 + i
        cues = build_cues(words + nxt, CueRules(), frame_s=1 / 25)
        assert "fast" in cues[0].flags
        # slow speech over the maximum duration in one word run
        slow = speak("Ve", rate=0.2)  # one word drawn out over 10 s
        (c,) = build_cues(slow, CueRules())
        assert "long" in c.flags and c.end - c.start <= 6.0 + 1e-9


# ---- words from projects ------------------------------------------------------------------------


def _word(text, s, e, removed=False, hidden=False):
    return Word(text=" " + text, start=s, end=e, removed=removed, hidden=hidden)


class TestOutputWords:
    def test_removed_hidden_and_cut_words_are_left_out_and_times_move(self):
        p = Project(id="a", name="a", source_filename="a.mov", duration=10.0, fps=25.0, language="tr",
                    segments=[Segment(id=0, start=0.0, end=6.0, text="", words=[
                        _word("bir", 0.0, 0.4),
                        _word("ııı", 0.5, 0.9, removed=True),
                        _word("iki", 1.0, 1.4),
                        _word("[gürültü]", 1.5, 1.9, hidden=True),
                        _word("üç", 3.0, 3.4),
                        _word("dört", 5.0, 5.4),
                    ])],
                    cuts=[CutRegion(id="x", start=2.0, end=2.9), CutRegion(id="y", start=4.0, end=4.9)])
        pieces = sub.pieces_from_cuts([(p, None)])
        words = sub.output_words([(p, None)], pieces)
        assert [w.text for w in words] == ["bir", "iki", "üç", "dört"]
        assert [w.word_idx for w in words] == [0, 2, 4, 5]
        # the removed "ııı" (0.5..0.9) is cut out of the video too, and every
        # later word moves forward by what was cut before it
        assert words[1].start == pytest.approx(1.0 - 0.4, abs=0.04)
        assert words[2].start == pytest.approx(3.0 - 0.4 - 0.9, abs=0.04)
        assert words[3].start == pytest.approx(5.0 - 0.4 - 0.9 - 0.9, abs=0.06)
        for w in words:
            pc = pieces[w.piece]
            assert w.start == pytest.approx(pc.out_start + (w.src_start - pc.src_in))
            assert pc.src_in - 1e-9 <= w.src_start <= w.src_end <= pc.src_out + 1e-9

    def test_words_outside_the_window_belong_to_the_other_half(self):
        segs = [Segment(id=0, start=0.0, end=8.0, text="", words=[
            _word("bir", 1.0, 1.4), _word("iki", 2.0, 2.4), _word("üç", 6.0, 6.4)])]
        a = Project(id="a", name="a", source_filename="s.mov", duration=8.0, fps=25.0, src_out=4.0,
                    segments=segs, language="tr")
        b = Project(id="b", name="b", source_filename="s.mov", duration=8.0, fps=25.0, src_in=4.0,
                    segments=segs, language="tr")
        clips = [(a, None), (b, None)]
        words = sub.output_words(clips, sub.pieces_from_cuts(clips))
        assert [(w.clip_id, w.text) for w in words] == [("a", "bir"), ("a", "iki"), ("b", "üç")]
        assert words[2].start == pytest.approx(4.0 + 2.0, abs=0.04)

    def test_only_pieces_decide_what_is_kept(self):
        p = Project(id="a", name="a", source_filename="a.mov", duration=10.0, fps=25.0,
                    segments=[Segment(id=0, start=0.0, end=6.0, text="", words=[
                        _word("bir", 0.0, 0.4), _word("iki", 1.0, 1.4), _word("üç", 2.0, 2.4)])])
        pieces = [sub.Piece("a", 0.0, 0.5, 0.0), sub.Piece("a", 1.9, 2.5, 0.5)]
        words = sub.output_words([p], pieces)
        assert [(w.text, round(w.start, 3)) for w in words] == [("bir", 0.0), ("üç", 0.6)]


# ---- built cues on another layout of the same edit -----------------------------------------------

FS = Fraction(1, 25)


def talk(text: str, *, cid: str = "a", pauses: dict[int, float] | None = None) -> Project:
    """A clip at 25 fps whose transcript is `text`, spoken as `speak` speaks it."""
    ws = speak(text, t0=0.6, clip=cid, pauses=pauses)
    words = [Word(text=" " + w.text, start=w.start, end=w.end) for w in ws]
    return Project(id=cid, name=cid, source_filename=f"{cid}.mov", duration=ws[-1].end + 2.0, fps=25.0,
                   language="tr", segments=[Segment(id=0, start=words[0].start, end=words[-1].end, text=text,
                                                    words=words)])


def layout(cid: str, keep: list[tuple[int, int]]) -> list[sub.Piece]:
    """Pieces keeping source frames [a, b) of clip `cid`, end to end, as an edit plan lays them out."""
    out, pos = [], 0
    for a, b in keep:
        out.append(sub.Piece(cid, float(a * FS), float(b * FS), float(pos * FS)))
        pos += b - a
    return out


def cut_pauses(p: Project) -> list[tuple[int, int]]:
    """Source frames kept by an edit that shortens every pause over 0.6 s."""
    ws = p.segments[0].words
    keep, start = [], 0
    for w, nxt in zip(ws, ws[1:]):
        if nxt.start - w.end > 0.6:
            keep.append((start, math.ceil((w.end + 0.15) / FS)))
            start = math.floor((nxt.start - 0.12) / FS)
    keep.append((start, math.ceil(p.duration / FS)))
    return keep


def elsewhere(keep: list[tuple[int, int]], rng: random.Random) -> list[tuple[int, int]]:
    """The same edit with every cut a few whole frames elsewhere (as the plan of
    the clips' own sound in Final Cut differs from the preview's)."""
    out = [list(k) for k in keep]
    for k in range(len(out) - 1):
        out[k][1] += rng.randint(-3, 3)
        out[k + 1][0] += rng.randint(-3, 3)
    return [(a, b) for a, b in out]


def built(p: Project, pieces: list[sub.Piece], rules: CueRules | None = None) -> list[dict]:
    """The cues a build stores for `p` on `pieces` (`Cue.to_dict`)."""
    words = sub.output_words([p], pieces)
    return [c.to_dict() for c in build_cues(words, rules or CueRules(), "tr", frame_s=float(FS),
                                            timeline_end=pieces[-1].out_end)]


def moved(p: Project, cues: list[dict], pieces: list[sub.Piece], rules: CueRules | None = None) -> list[sub.Cue]:
    words = sub.words_by_ref([p], pieces, [r for c in cues for r in c["refs"]])
    return sub.retime_cues(cues, words, rules or CueRules(), frame_s=float(FS), timeline_end=pieces[-1].out_end)


def random_talk(seed: int) -> Project:
    rng = random.Random(seed)
    text = random_text(rng, "tr", 30)
    n = len(text.split())
    return talk(text, pauses={k: rng.uniform(0.7, 2.5) for k in rng.sample(range(n - 1), n // 8)})


class TestAnotherLayout:
    """`words_by_ref` and `retime_cues`: cues built on one layout of the edit,
    timed on another whose cuts lie a few frames elsewhere, are the same cues
    timed as the builder times them there."""

    @pytest.mark.parametrize("seed", range(4))
    def test_on_the_layout_they_were_built_on_nothing_changes(self, seed):
        p = random_talk(seed)
        pieces = layout("a", cut_pauses(p))
        stored = built(p, pieces)
        assert len(stored) >= 15 and len(pieces) >= 4
        assert [c.to_dict() for c in moved(p, stored, pieces)] == stored

    @pytest.mark.parametrize("seed", range(6))
    def test_on_another_layout_each_cue_keeps_its_lines_and_sits_on_its_words(self, seed):
        rules = CueRules()
        p = random_talk(seed)
        keep = cut_pauses(p)
        stored = built(p, layout("a", keep), rules)
        other = layout("a", elsewhere(keep, random.Random(seed)))
        end = other[-1].out_end
        got = moved(p, stored, other, rules)
        # the same cues, lines and words, in the same order
        assert [(c.id, c.lines, c.refs) for c in got] == [(c["id"], c["lines"], c["refs"]) for c in stored]
        assert sum(abs(c.start - s["start"]) > 1e-6 for c, s in zip(got, stored)) >= len(got) // 2  # they moved
        words = {w.ref: w for w in sub.output_words([p], other)}
        gap = rules.min_gap_frames * FS
        prev_end = None
        for c in got:
            for t in (c.start, c.end):
                assert abs(Fraction(t) / FS - round(Fraction(t) / FS)) < Fraction(1, 10**6)  # on a frame
            assert c.end - c.start >= float(FS) - 1e-9 and c.end <= end + 1e-9
            # it appears with its first word as this layout places it: lead_s before, on the next frame
            lead = Fraction(words[c.refs[0]].start) - Fraction(rules.lead_s)
            nominal = max(0, math.ceil(lead / FS - Fraction(1, 10**6)))
            if prev_end is None or nominal * FS >= Fraction(prev_end) + gap - Fraction(1, 10**6):
                assert round(Fraction(c.start) / FS) == nominal
            else:  # held back by the cue before it
                assert c.start == pytest.approx(prev_end + float(gap), abs=1e-9)
            if prev_end is not None:
                assert c.start >= prev_end + float(gap) - 1e-9  # never overlapping, the order kept
            prev_end = c.end
        # where a build on this layout groups a cue and its neighbours the same, it times it the same
        fresh = built(p, other, rules)
        at = {tuple(c["refs"]): k for k, c in enumerate(fresh)}
        same = 0
        for k, c in enumerate(got):
            j = at.get(tuple(c.refs))
            if j is None or (k > 0) != (j > 0) or (k + 1 < len(got)) != (j + 1 < len(fresh)):
                continue
            if k > 0 and got[k - 1].refs != fresh[j - 1]["refs"]:
                continue
            if k + 1 < len(got) and got[k + 1].refs != fresh[j + 1]["refs"]:
                continue
            assert (round(c.start, 4), round(c.end, 4), round(c.slot_end, 4)) == (
                fresh[j]["start"], fresh[j]["end"], fresh[j]["slot_end"])
            same += 1
        assert same >= len(got) * 2 // 3

    def evet(self):
        """A short answer between two long pauses, of which the edit keeps only
        its first 2 frames; the other layout cuts 3 frames earlier and so keeps
        none of it."""
        p = talk("Bugün yeni kameramı size tanıtacağım. Evet. Şimdi kutudan çıkaralım ve bakalım.",
                 pauses={4: 2.0, 5: 2.0})
        ws = p.segments[0].words
        assert ws[5].text.strip() == "Evet."
        a = math.floor(ws[5].start / FS) + 2
        b = math.floor((ws[6].start - 1.0) / FS)
        keep = [(0, a), (b, math.ceil(p.duration / FS))]
        return p, layout("a", keep), layout("a", [(0, a - 3), keep[1]])

    def test_a_word_the_other_layout_does_not_show_is_put_at_its_cut(self):
        p, here, there = self.evet()
        refs = [f"a:0:{k}" for k in range(len(p.segments[0].words))] + ["a:0:99", "a:7:0", "zz:0:0", "nonsense"]
        shown = {w.ref: w for w in sub.output_words([p], there)}
        got = sub.words_by_ref([p], there, refs)
        assert "a:0:5" not in shown and set(got) == set(shown) | {"a:0:5"}  # no word for the bad refs
        assert all(got[r] == w for r, w in shown.items())
        evet = got["a:0:5"]
        assert evet.text == "Evet." and evet.start == evet.end == there[0].out_end and evet.piece == 0
        assert "a:0:5" in {w.ref for w in sub.output_words([p], here)}

    def test_a_cue_whose_whole_stretch_the_other_layout_leaves_out_is_kept_at_the_cut(self):
        rules = CueRules()
        p, here, there = self.evet()
        stored = built(p, here, rules)
        k = next(i for i, c in enumerate(stored) if c["lines"] == ["Evet."])
        assert 0 < k < len(stored) - 1
        got = moved(p, stored, there, rules)
        assert [c.lines for c in got] == [c["lines"] for c in stored]
        cut = Fraction(there[0].out_end)
        c, before, after = got[k], got[k - 1], got[k + 1]
        # shown from just before the cut where its word was left out, for as long as a build shows it
        assert round(Fraction(c.start) / FS) == math.ceil((cut - Fraction(rules.lead_s)) / FS - Fraction(1, 10**6))
        assert c.end - c.start >= rules.min_duration - 1e-9 or c.end == pytest.approx(c.slot_end)
        gap = rules.min_gap_frames * float(FS)
        assert before.end + gap <= c.start + 1e-9 and c.end + gap <= after.start + 1e-9

    def test_a_cue_none_of_whose_words_can_be_found_follows_the_one_before(self):
        rules = CueRules()
        p = talk("Bugün yeni kameramı tanıtacağım. Önce kutudan çıkaralım. Bakalım içinden neler çıkacak.")
        pieces = layout("a", [(0, math.ceil(p.duration / FS))])
        stored = built(p, pieces, rules)
        assert len(stored) == 3
        lost = [dict(c) for c in stored]
        lost[1]["refs"] = ["gone:0:0", "a:9:9"]  # a clip that is not in the edit, a word that is not there
        got = moved(p, lost, pieces, rules)
        assert [c.lines for c in got] == [c["lines"] for c in stored]
        assert (got[0].start, got[2].start) == (stored[0]["start"], stored[2]["start"])
        gap = rules.min_gap_frames * float(FS)
        assert got[0].end + gap == pytest.approx(got[1].start) and got[1].end - got[1].start >= float(FS) - 1e-9
        assert got[1].end + gap <= got[2].start + 1e-9 and got[0].end > got[0].start

    def test_nothing_to_time(self):
        assert sub.retime_cues([], {}) == []
        assert sub.words_by_ref([], [], ["a:0:0"]) == {}


# ---- files -------------------------------------------------------------------------------------------


class TestFiles:
    CUES = [
        {"start": 0.0, "end": 1.5, "lines": ["Merhaba arkadaşlar,", "bugün çok güzel bir şey var."]},
        {"start": 1.6, "end": 2.0, "lines": []},  # nothing to show: left out
        {"start": 3723.004, "end": 3725.9996, "lines": ["Şişli'de çektiğim  görüntüler", "İĞÜŞÖÇ ığüşöç"]},
        {"start": 3726.0, "end": 3727.0, "lines": ["a < b & c --> d"]},
    ]

    def test_srt(self):
        text = to_srt(self.CUES)
        assert text == (
            "1\n00:00:00,000 --> 00:00:01,500\nMerhaba arkadaşlar,\nbugün çok güzel bir şey var.\n"
            "\n2\n01:02:03,004 --> 01:02:06,000\nŞişli'de çektiğim görüntüler\nİĞÜŞÖÇ ığüşöç\n"
            "\n3\n01:02:06,000 --> 01:02:07,000\na < b & c -> d\n"
        )
        assert text.encode("utf-8").decode("utf-8") == text

    def test_vtt(self):
        text = to_vtt(self.CUES)
        assert text.startswith("WEBVTT\n\n00:00:00.000 --> 00:00:01.500\nMerhaba arkadaşlar,\n")
        assert "01:02:03.004 --> 01:02:06.000\nŞişli'de çektiğim görüntüler\nİĞÜŞÖÇ ığüşöç\n" in text
        assert "a &lt; b &amp; c -&gt; d" in text
        assert "-->" not in text.split("\n", 2)[2].replace(" --> ", " ")

    def test_overlaps_and_order_are_repaired(self):
        cues = [{"start": 2.0, "end": 3.0, "lines": ["b"]}, {"start": 0.0, "end": 2.5, "lines": ["a"]},
                {"start": 4.0, "end": 4.0, "lines": ["c"]}]
        text = to_srt(cues)
        assert "1\n00:00:00,000 --> 00:00:02,000\na\n" in text
        assert "3\n00:00:04,000 --> 00:00:04,001\nc\n" in text

    def test_cues_starting_in_the_same_millisecond_follow_each_other(self):
        cues = [{"start": 1.0, "end": 2.0, "lines": ["a"]}, {"start": 1.0002, "end": 3.0, "lines": ["b"]},
                {"start": 1.0, "end": 1.0, "lines": ["c"]}, {"start": 5.0, "end": 6.0, "lines": ["d"]}]
        rows = sub._file_cues(cues)
        assert [r[2] for r in rows] == [["a"], ["b"], ["c"], ["d"]]
        for (s0, e0, _), (s1, _e1, _) in zip(rows, rows[1:]):
            assert s0 < e0 <= s1  # at least 1 ms each, never overlapping
        assert rows[1][0] == rows[0][1] and rows[2][0] == rows[1][1]  # moved to where the one before ends
        assert rows[3][:2] == (5000, 6000)  # others untouched
        srt = to_srt(cues)
        assert "1\n00:00:01,000 --> 00:00:01,001\na\n" in srt
        assert "2\n00:00:01,001 --> 00:00:01,002\nb\n" in srt
        assert "3\n00:00:01,002 --> 00:00:01,003\nc\n" in srt
        assert "00:00:01.001 --> 00:00:01.002\nb\n" in to_vtt(cues)

    def test_built_cues_round_trip(self):
        words = speak("Bugün yeni kameramı tanıtacağım. Önce kutudan çıkaralım ve neler var bakalım.")
        cues = build_cues(words, CueRules(), frame_s=1 / 25)
        srt = to_srt(cues)
        blocks = srt.strip().split("\n\n")
        assert len(blocks) == len(cues)
        for n, (block, c) in enumerate(zip(blocks, cues), start=1):
            head, stamps, *lines = block.split("\n")
            assert head == str(n)
            assert re.fullmatch(r"\d\d:\d\d:\d\d,\d\d\d --> \d\d:\d\d:\d\d,\d\d\d", stamps)
            assert lines == c.lines
