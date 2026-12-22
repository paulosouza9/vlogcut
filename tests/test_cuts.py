import json
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from vlogcut import cli

ARGS = SimpleNamespace(restart_pause=0.3, min_silence=1.5)


def speak(*phrases, word=0.3, score=0.9):
    """Aligned words from (start time, text) pairs, one word every `word` seconds."""
    out = []
    for start, text in phrases:
        for k, w in enumerate(text.split()):
            out.append({"word": w, "start": round(start + k * word, 3), "end": round(start + (k + 1) * word, 3),
                        "score": score})
    return out


def loudness(ws, dur):
    """A loudness curve that is loud exactly while words are spoken, and the threshold between."""
    db = np.full(int(dur * 100), -60.0)
    for w in ws:
        db[int(w["start"] * 100):int(w["end"] * 100)] = -20.0
    return db, -40.0


def keep_ranges(ws, dur, groups=()):
    db, thr = loudness(ws, dur)
    return cli.build_keep(ws, groups, db, thr, dur, ARGS, 0.30, 0.25)


def test_three_takes_keep_the_best_one_even_if_it_is_not_the_last():
    ws = [*speak((0, "Today I want to show")), *speak((3, "Today I want to show you my desk."), score=0.95),
          *speak((7, "Today I want to show you my desk."), score=0.4), *speak((11, "First we need some coffee."))]
    (group,) = cli.find_retakes(ws, ARGS)
    assert [t["text"] for t in group["takes"]] == [
        "Today I want to show", "Today I want to show you my desk.", "Today I want to show you my desk."]
    assert group["chosen"] == 1


def test_two_takes_keep_the_last_one():
    ws = speak((0, "I tried this for a week."), (3, "I tried this for a week."), (7, "Nothing worked at all."))
    (group,) = cli.find_retakes(ws, ARGS)
    assert group["chosen"] == 1
    assert [t["start"] for t in group["takes"]] == [0, 3]


def test_different_sentences_are_not_retakes():
    ws = speak((0, "I love this camera."), (2, "It was very cheap."), (4, "You should buy one."))
    assert cli.find_retakes(ws, ARGS) == []


def test_long_silence_is_cut_and_short_pause_stays():
    ws = speak((1.0, "one two"), (2.4, "three four"), (6.0, "five six"))
    keep, extra = keep_ranges(ws, 8.0)
    assert keep == [[0.75, 3.3], [5.75, 6.9]]
    assert extra == []


def test_removed_take_is_not_in_any_kept_range():
    ws = speak((0.5, "I tried this for a week."), (3, "I tried this for a week."), (5.2, "Nothing worked at all."))
    keep, _ = keep_ranges(ws, 7.0, cli.find_retakes(ws, ARGS))
    assert keep == [[2.75, 6.7]]


def test_sound_whisper_missed_is_kept():
    ws = speak((1.0, "one two"), (8.0, "three four"))
    db, thr = loudness(ws, 10.0)
    db[400:500] = -20.0  # a laugh from 4 s to 5 s
    keep, extra = cli.build_keep(ws, (), db, thr, 10.0, ARGS, 0.30, 0.25)
    assert keep == [[0.75, 1.9], [3.75, 5.3], [7.75, 8.9]]
    assert [(e["start"], e["end"]) for e in extra] == [(4.0, 5.0)]


def test_no_speech_keeps_nothing():
    assert keep_ranges([], 5.0) == ([], [])


def test_unaligned_word_gets_the_time_between_its_neighbours():
    words = [{"word": "in", "start": 1.0, "end": 1.2, "score": 0.9}, {"word": "2026"},
             {"word": "we", "start": 1.8, "end": 2.0, "score": 0.9}]
    ws = cli.flat_words({"segments": [{"words": words}]})
    assert (ws[1]["start"], ws[1]["end"]) == (1.2, 1.8)


def test_clips_with_the_same_name_are_refused(tmp_path, capsys):
    files = []
    for folder in ("day1", "day2"):
        (tmp_path / folder).mkdir()
        f = tmp_path / folder / "clip.mov"
        f.write_bytes(b"x")
        files.append(str(f))
    with pytest.raises(SystemExit):
        cli.main([*files, "--out", str(tmp_path / "out")])
    assert "need different names" in capsys.readouterr().err


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs FFmpeg")
def test_full_run_with_a_stand_in_transcriber(tmp_path, monkeypatch):
    clip = tmp_path / "clip.mp4"
    # Tone at 0.5-2.0 s and 6.0-7.5 s, silence elsewhere, with a 30 fps picture.
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=black:s=64x64:r=30:d=9", "-f", "lavfi", "-i",
                    "aevalsrc='0.5*sin(880*t)*(between(t,0.5,2)+between(t,6,7.5))':d=9", "-shortest", str(clip)],
                   check=True)
    words = speak((0.5, "this is the first part."), (6.0, "this one comes much later."))
    calls = []

    def fake(paths, args):
        calls.append(list(paths))
        return {p: {"segments": [{"words": words}]} for p in paths}

    monkeypatch.setattr(cli, "transcribe", fake)
    out = tmp_path / "out"
    cli.main([str(clip), "--out", str(out)])
    (rec,) = json.loads((out / "cuts.json").read_text())
    assert rec["fps"] == 30.0
    assert len(rec["keep"]) == 2
    first, second = rec["keep"]
    assert first["start"] == pytest.approx(0.25, abs=0.1) and first["end"] == pytest.approx(2.3, abs=0.1)
    assert second["start"] == pytest.approx(5.75, abs=0.1) and second["end"] == pytest.approx(7.8, abs=0.1)
    assert first["end_frame"] == round(first["end"] * 30)
    assert "2 segment(s)" in (out / "report.md").read_text()

    cli.main([str(clip), "--out", str(out)])
    assert len(calls) == 1, "an unchanged clip reuses its transcript"
    with open(clip, "ab") as fh:
        fh.write(b"\0")
    cli.main([str(clip), "--out", str(out)])
    assert len(calls) == 2, "a changed clip is transcribed again"


def test_a_take_whisper_drops_twice_is_still_found():
    line = "Today I want to show you how I edit all of my videos."
    first, middle, last = (speak((t, line), word=0.2) for t in (0, 4, 8))
    db, thr = loudness([*first, *middle, *last], 12)

    def listen(a, b):
        if a < 3:  # heard with the lead-in: the repeat is dropped again and both edges echo
            return [*speak((a, "Today"), word=0.02), *[w for w in first if w["start"] >= a],
                    last[0], *speak((b - 0.05, "I"), word=0.05)]
        return [w for w in middle if a <= w["start"] and w["end"] <= b]

    ws, repaired = cli.repair_gaps([*first, *last], listen, db, thr, 12)
    assert [w["word"] for w in ws] == line.split() * 3
    assert repaired == 1


def test_a_cough_in_a_gap_adds_no_words():
    ws = speak((0, "one two"), (4, "three four"))
    db, thr = loudness([*ws, *speak((2, "cough cough"))], 6)

    def listen(a, b):
        return [w for w in ws if a <= w["start"] and w["end"] <= b]

    assert cli.repair_gaps(ws, listen, db, thr, 6) == (ws, 0)
