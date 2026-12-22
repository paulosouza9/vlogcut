"""vlogcut: WhisperX speech detection, silence cutting and retake selection for talking-head video.

For every input clip it:
  1. transcribes with WhisperX (VAD + faster-whisper) and force-aligns every word (wav2vec2),
  2. finds restarted phrases (retakes / false starts) and picks one take:
       - phrase said MORE THAN TWO times (3+ takes) -> the best-scoring take,
       - phrase said twice -> the last clean take, unless the last one is clearly worse,
  3. cuts silences >= --min-silence seconds, leaving --pad-after after the last word and --pad-before
     before the next one; an energy check keeps any sound WhisperX did not transcribe,
  4. writes <stem>.whisperx.json (aligned words), <stem>.cuts.json (decisions + keep ranges in seconds
     and frames), cuts.json (all clips) and report.md (human-readable, for review).

It never touches the media: build the timeline in your editor from cuts.json.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
import wave
from difflib import SequenceMatcher
from itertools import pairwise

import numpy as np

FILLERS = {"um", "uh", "erm", "ah", "eh", "hmm", "mm", "uhm", "umm"}
SENT_END = re.compile(r"[.?!][\"')\]]*$")
TRAIL_OFF = re.compile(r"(\.\.\.|…|-|—)[\"')\]]*$")
STD_FPS = [23.976, 24.0, 25.0, 29.97, 30.0, 50.0, 59.94, 60.0]


# ---------------------------------------------------------------- media helpers
def probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                          "format=duration:stream=codec_type,avg_frame_rate", "-of", "json", path],
                         capture_output=True, text=True, check=True).stdout
    j = json.loads(out)
    fps = None
    for s in j.get("streams", []):
        if s.get("codec_type") == "video" and s.get("avg_frame_rate", "0/0") != "0/0":
            n, d = s["avg_frame_rate"].split("/")
            if float(d):
                fps = float(n) / float(d)
            break
    if fps:
        fps = min(STD_FPS, key=lambda f: abs(f - fps))
    return float(j["format"]["duration"]), fps


def load_wav16(path, tmpdir):
    wav = os.path.join(tmpdir, "a.wav")
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", path, "-vn", "-ac", "1", "-ar", "16000", wav],
                   check=True)
    with wave.open(wav) as w:
        a = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768.0
    return a


def envelope(a, sr=16000):
    """RMS level in dB every 10 ms (50 ms window) plus a speech threshold (floor + 35% of the range)."""
    hop, win = sr // 100, sr // 20
    pw = np.convolve(a * a, np.ones(win) / win, "same")[::hop]
    db = 10 * np.log10(pw + 1e-12)
    floor, speech = np.percentile(db, 10), np.percentile(db, 90)
    return db, floor + 0.35 * (speech - floor), floor, speech


def runs_above(db, thr, t0, t1, min_len=0.25):
    """Sound runs (start, end) in seconds above thr between t0 and t1."""
    i0, i1 = max(0, int(t0 * 100)), min(len(db), int(t1 * 100))
    out, k = [], i0
    while k < i1:
        if db[k] > thr:
            j = k
            while j < i1 and db[j] > thr:
                j += 1
            if (j - k) / 100 >= min_len:
                out.append((k / 100, j / 100))
            k = j
        else:
            k += 1
    return out


# ---------------------------------------------------------------- whisperx
def transcribe(paths, args):
    import torch
    import whisperx
    torch.set_num_threads(args.threads)
    asr = {"condition_on_previous_text": False}
    if args.prompt:
        asr["initial_prompt"] = args.prompt
    try:
        model = whisperx.load_model(args.model, args.device, compute_type=args.compute, language=args.lang,
                                    asr_options=asr, threads=args.threads)
    except TypeError:
        model = whisperx.load_model(args.model, args.device, compute_type=args.compute, language=args.lang)
    align_model, meta = whisperx.load_align_model(language_code=args.lang, device=args.device)
    sr = 16000

    def run(audio, offset):
        r = model.transcribe(audio, batch_size=args.batch, language=args.lang, chunk_size=args.chunk)
        al = whisperx.align(r["segments"], align_model, meta, audio, args.device, return_char_alignments=False)
        ws = flat_words(al)
        for w in ws:
            w["start"] += offset
            w["end"] += offset
        return ws

    res = {}
    for p in paths:
        audio = whisperx.load_audio(p)
        ws = run(audio, 0.0)
        # Second pass: Whisper drops repeated phrases (retakes!) inside a chunk.
        db, thr, _, _ = envelope(audio, sr)
        dur = len(audio) / sr
        ws, repaired = repair_gaps(ws, lambda a, b, audio=audio: run(audio[int(a * sr):int(b * sr)], a), db, thr, dur)
        res[p] = {"segments": [{"words": ws}], "gap_repairs": repaired}
        print(f"  transcribed {os.path.basename(p)}: {len(ws)} words, {repaired} hidden-speech gap(s) recovered",
              flush=True)
    return res


def repair_gaps(ws, listen, db, thr, dur):
    """Fill gaps between words that contain real speech energy; returns (words, gaps filled).

    listen(a, b) transcribes a..b seconds. Each gap is heard again with ~2.5 s of lead-in, which also corrects the
    words around it. When that finds nothing new, the gap is heard on its own: with the lead-in, Whisper can drop
    the repeated phrase a second time.
    """
    repaired, i = 0, 0
    while i < len(ws) - 1 and repaired <= 40:
        g0, g1 = ws[i]["end"], ws[i + 1]["start"]
        runs = runs_above(db, thr, g0 + 0.05, g1 - 0.05, min_len=0.15) if g1 - g0 >= 0.6 else []
        if sum(e - s for s, e in runs) < 0.35:
            i += 1
            continue
        j = i
        while j > 0 and ws[i]["end"] - ws[j - 1]["start"] <= 2.5:
            j -= 1
        a = max(0.0, ws[j]["start"] - 0.15, ws[j - 1]["end"] if j > 0 else 0.0)
        b = min(dur, ws[i + 1]["end"] + 0.1, ws[i + 2]["start"] if i + 2 < len(ws) else dur)
        new = [w for w in listen(a, b) if w["start"] >= a - 0.01 and w["end"] <= b + 0.05]
        new = drop_edge_echoes(new, ws, j, i + 1)
        if len(new) > i + 2 - j:                               # words j..i+1 are the ones in the window
            ws = ws[:j] + new + ws[i + 2:]
            repaired += 1
            i = j + len(new)
            continue
        a, b = max(g0, runs[0][0] - 0.2), min(g1, runs[-1][1] + 0.2)
        new = [w for w in listen(a, b) if w["start"] >= a - 0.01 and w["end"] <= b + 0.05]
        if new:
            ws = ws[:i + 1] + new + ws[i + 1:]
            repaired += 1
        i += 1 + len(new)
    return ws, repaired


def drop_edge_echoes(new, ws, first, last):
    """A window over words first..last can catch the tail of the word before it or the start of the one after."""
    def same(x, y):
        return norm(x["word"]) == norm(y["word"])
    if new and first > 0 and same(new[0], ws[first - 1]) and not same(new[0], ws[first]):
        new = new[1:]
    if len(new) > 1 and last + 1 < len(ws) and same(new[-1], ws[last + 1]) and same(new[-2], ws[last]):
        new = new[:-1]
    return new


def flat_words(aligned):
    ws = []
    for seg in aligned.get("segments", []):
        for w in seg.get("words", []):
            ws.append({"word": w.get("word", "").strip(), "start": w.get("start"), "end": w.get("end"),
                       "score": w.get("score")})
    # words WhisperX could not align (often numbers) get times interpolated from their neighbours
    for i, w in enumerate(ws):
        if w["start"] is None or w["end"] is None:
            prev = next((ws[k]["end"] for k in range(i - 1, -1, -1) if ws[k]["end"] is not None), 0.0)
            nxt = next((ws[k]["start"] for k in range(i + 1, len(ws)) if ws[k]["start"] is not None), prev + 0.4)
            w["start"], w["end"], w["score"], w["interpolated"] = prev, max(prev, nxt), 0.0, True
    return [w for w in ws if w["word"]]


def norm(t):
    t = t.lower().replace("’", "'")
    t = re.sub(r"[^\w'%$]+", "", t)
    return t


# ---------------------------------------------------------------- retakes
def phrase_starts(ws, pause):
    s = [0]
    for i in range(1, len(ws)):
        if ws[i]["start"] - ws[i - 1]["end"] >= pause or SENT_END.search(ws[i - 1]["word"]) \
                or TRAIL_OFF.search(ws[i - 1]["word"]):
            s.append(i)
    return s


def coverage(a, b):
    if not a:
        return 0.0
    return sum(m.size for m in SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks()) / len(a)


def same_word(x, y):
    """Equal, or a near-miss transcription of the same word ("reel"/"rio", "there's"/"theres")."""
    if x == y:
        return True
    x, y = x.replace("'", ""), y.replace("'", "")
    return x == y or (min(len(x), len(y)) >= 4 and SequenceMatcher(None, x, y).ratio() >= 0.75)


def common_prefix(a, b):
    n = 0
    for x, y in zip(a, b):
        if not same_word(x, y):
            break
        n += 1
    return n


def char_ratio(ti, tj):
    """Letter-level similarity of take ti to the start of tj (same or one more word: contractions)."""
    a = " ".join(ti).replace("'", "")
    return max(SequenceMatcher(None, a, " ".join(tj[:len(ti) + k]).replace("'", ""), autojunk=False).ratio()
               for k in (0, 1, 2))


def is_retake(ws, tok, i, j):
    """Does the phrase starting at j restart the attempt that started at i (take = words i..j-1)?"""
    ti = tok[i:j]
    if not ti or ws[j - 1]["end"] - ws[i]["start"] > 25:
        return False
    tj = tok[j:j + len(ti) + 3]
    cp = common_prefix(ti, tj)
    if len(ti) < 3:      # very short false start: "one reel, one reel" / "try new ... try new ways"
        return len(ti) >= 2 and cp == len(ti)
    r = char_ratio(ti, tj) if len(ti) >= 4 else 0
    if (len(ti) >= 6 and r >= 0.88) or r >= 0.94:   # near-identical repeat of the whole take
        return True
    if cp < 3 and not (cp >= 2 and coverage(ti, tj) >= 0.9):
        return False
    # a "take" that already finished a sentence and went on (3+ words after it) is not a false start:
    # "compare what I did now. And I can see | what I did wrong" is one flowing thought
    for k in range(i, j - 1):
        if SENT_END.search(ws[k]["word"]) and not TRAIL_OFF.search(ws[k]["word"]) and j - 1 - k >= 3:
            return False
    if cp >= len(ti) - 1:                             # repeats (nearly) the whole first attempt
        return True
    if coverage(ti, tj) >= 0.9:
        return True
    last = ws[j - 1]["word"]
    abandoned = TRAIL_OFF.search(last) or not SENT_END.search(last)
    pause = ws[j]["start"] - ws[j - 1]["end"]
    # unfinished, then a real stop before restarting. Without the pause it is just speech that repeats
    # words ("what I did before and what I did now")
    return bool(abandoned) and pause >= 0.5


def take_end(ws, tok, start, ref_len):
    """End index (exclusive) of the last take: its sentence end, else about the length of the others."""
    lim = min(len(ws), start + ref_len + 4)
    for k in range(start + max(1, ref_len - 1) - 1, len(ws)):
        if k >= lim:
            break
        if SENT_END.search(ws[k]["word"]) and not TRAIL_OFF.search(ws[k]["word"]):
            return k + 1
        if k + 1 < len(ws) and ws[k + 1]["start"] - ws[k]["end"] >= 0.7 and k + 1 >= start + ref_len:
            return k + 1
    return min(len(ws), max(start + ref_len, lim))


def score_take(ws, tok, a, b, max_len, idx, n):
    t = tok[a:b]
    conf = float(np.mean([w["score"] or 0 for w in ws[a:b]])) if b > a else 0
    complete = min(1.0, len(t) / max_len) if max_len else 0
    last = ws[b - 1]["word"]
    clean_end = 1.0 if SENT_END.search(last) and not TRAIL_OFF.search(last) else 0.0
    fillers = sum(1 for x in t if x in FILLERS)
    stutter = sum(1 for k in range(len(t) - 1) if t[k] == t[k + 1]) + \
        sum(1 for k in range(len(t) - 3) if t[k:k + 2] == t[k + 2:k + 4])
    pauses = sum(1 for k in range(a + 1, b) if ws[k]["start"] - ws[k - 1]["end"] > 0.8)
    s = 0.45 * complete + 0.30 * conf + 0.15 * clean_end - 0.05 * fillers - 0.05 * stutter - 0.05 * pauses \
        + 0.02 * idx / max(1, n - 1)
    return round(s, 4), {"completeness": round(complete, 2), "confidence": round(conf, 2),
                         "clean_end": bool(clean_end), "fillers": fillers, "stutters": stutter,
                         "long_pauses": pauses}


def find_retakes(ws, args):
    tok = [norm(w["word"]) for w in ws]
    starts = phrase_starts(ws, args.restart_pause)
    groups, covered = [], 0
    for si, a in enumerate(starts):
        if a < covered:                                # inside a retake group already found: no nested groups
            continue
        chain, cur, k = [a], a, si
        while True:
            nxt = None
            for b in starts[k + 1:k + 4]:              # the restart comes within the next few phrases
                if b > cur and is_retake(ws, tok, cur, b):
                    nxt = b
                    break
            if nxt is None:
                break
            chain.append(nxt)
            cur, k = nxt, starts.index(nxt)
        if len(chain) >= 2:
            groups.append(chain)
            ref = max(chain[i + 1] - chain[i] for i in range(len(chain) - 1))
            covered = take_end(ws, tok, chain[-1], ref)
    # back-to-back stutter runs ("one rio, one rio, one reel, one reel, one reel even got"): when a group of
    # short takes is followed within 2 s by another group starting with the same word, they are one run
    merged = []
    for chain in groups:
        if merged:
            prev = merged[-1]
            short = all(prev[k + 1] - prev[k] <= 3 for k in range(len(prev) - 1))
            gap_end = prev[-1] + (prev[-1] - prev[-2])            # end of prev's last take (same length)
            if short and tok[chain[0]] == tok[prev[0]] and gap_end <= len(ws) \
                    and ws[chain[0]]["start"] - ws[min(gap_end, len(ws)) - 1]["end"] < 2.0 and chain[0] - prev[-1] <= 4:
                merged[-1] = prev + chain
                continue
        merged.append(chain)
    groups = merged
    out = []
    for chain in groups:
        bounds = [(chain[i], chain[i + 1]) for i in range(len(chain) - 1)]
        ref = max(b - a for a, b in bounds)
        bounds.append((chain[-1], take_end(ws, tok, chain[-1], ref)))
        n = len(bounds)
        max_len = max(b - a for a, b in bounds)
        takes = []
        for i, (a, b) in enumerate(bounds):
            sc, why = score_take(ws, tok, a, b, max_len, i, n)
            takes.append({"i0": a, "i1": b, "start": round(ws[a]["start"], 3), "end": round(ws[b - 1]["end"], 3),
                          "text": " ".join(w["word"] for w in ws[a:b]), "score": sc, "why": why})
        if n >= 3:
            best = max(t["score"] for t in takes)
            chosen = max(i for i in range(n) if takes[i]["score"] >= best - 0.03)   # near-tie -> later take
            rule = "said 3+ times -> best take"
        else:
            chosen = 1 if takes[1]["score"] >= takes[0]["score"] - 0.15 else 0
            rule = "said twice -> last clean take" if chosen == 1 else "said twice -> last take clearly worse, kept first"
        out.append({"takes": takes, "chosen": chosen, "rule": rule})
    return out


# ---------------------------------------------------------------- keep ranges
def build_keep(ws, groups, db, thr, dur, args, pad_after, pad_before):
    drop = set()
    for g in groups:
        for i, t in enumerate(g["takes"]):
            if i != g["chosen"]:
                drop.update(range(t["i0"], t["i1"]))
    # tokens: kept words, plus sound runs WhisperX did not transcribe (inside long kept gaps)
    kept = [dict(w, idx=i) for i, w in enumerate(ws) if i not in drop]
    # stretch word edges to the end/start of the sound they sit in (WhisperX edges can be tight)
    for w in kept:
        i0, i1 = int(w["end"] * 100), min(len(db), int((w["end"] + 0.4) * 100))
        k = i0
        while k < i1 and db[k] > thr:
            k += 1
        w["end"] = max(w["end"], k / 100)
        j0, j1 = int(w["start"] * 100), max(0, int((w["start"] - 0.3) * 100))
        k = j0
        while k > j1 and db[k - 1] > thr:
            k -= 1
        w["start"] = min(w["start"], k / 100)
    extra = []
    for p, q in pairwise(kept):
        dropped_between = any(i in drop for i in range(p["idx"] + 1, q["idx"]))
        if not dropped_between and q["start"] - p["end"] >= args.min_silence:
            for s, e in runs_above(db, thr, p["end"] + pad_after, q["start"] - pad_before):
                extra.append({"word": "[untranscribed sound]", "start": s, "end": e, "idx": p["idx"] + 0.5})
    if kept:   # sound before the first / after the last kept word that WhisperX did not transcribe
        last_dropped = max(drop) if drop else -1
        if kept[-1]["idx"] > last_dropped:
            for s, e in runs_above(db, thr, kept[-1]["end"] + 0.05, min(dur, kept[-1]["end"] + 4.0)):
                extra.append({"word": "[untranscribed sound]", "start": s, "end": e, "idx": kept[-1]["idx"] + 0.5})
        first_dropped = min(drop) if drop else len(ws)
        if kept[0]["idx"] < first_dropped:
            for s, e in runs_above(db, thr, max(0.0, kept[0]["start"] - 4.0), kept[0]["start"] - 0.05):
                extra.append({"word": "[untranscribed sound]", "start": s, "end": e, "idx": kept[0]["idx"] - 0.5})
    toks = sorted(kept + extra, key=lambda w: (w["start"], w["idx"]))
    if not toks:
        return [], []
    segs, s0 = [], max(0.0, toks[0]["start"] - pad_before)
    for p, q in pairwise(toks):
        dropped = [ws[i] for i in drop if p["idx"] < i < q["idx"]]
        gap = q["start"] - p["end"]
        if dropped or gap >= args.min_silence:
            e = p["end"] + pad_after
            ns = q["start"] - pad_before
            if dropped:                                # never let a pad reach into a removed take
                e = min(e, min(w["start"] for w in dropped) - 0.02)
                ns = max(ns, max(w["end"] for w in dropped) + 0.02)
            e = max(e, p["end"])
            ns = min(ns, q["start"])
            segs.append([s0, e])
            s0 = ns
    segs.append([s0, min(dur, toks[-1]["end"] + pad_after)])
    segs = [[round(a, 3), round(b, 3)] for a, b in segs if b - a > 0.05]
    return segs, extra


# ---------------------------------------------------------------- main
def stem(path):
    return os.path.splitext(os.path.basename(path))[0]


def duplicate_stems(files):
    """Clip names used by more than one input; outputs are named after the clip, so they would collide."""
    names = [stem(f).lower() for f in files]
    return sorted({n for n in names if names.count(n) > 1})


def source_key(path, args):
    """What a cached transcript depends on: the exact file and the transcription settings."""
    st = os.stat(path)
    return {"file": path, "size": st.st_size, "mtime_ns": st.st_mtime_ns, "model": args.model, "lang": args.lang,
            "prompt": args.prompt, "chunk": args.chunk}


def cached_transcript(cache_path, key):
    """The cached aligned words, or None when there are none for this exact source."""
    try:
        with open(cache_path) as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return None
    return data.get("aligned") if data.get("source") == key else None


def write_json(path, data, **kw):
    with open(path, "w") as fh:
        json.dump(data, fh, **kw)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--model", default="large-v3-turbo")
    ap.add_argument("--lang", default="en")
    ap.add_argument("--device", default="cpu", help="cpu or cuda")
    ap.add_argument("--compute", default="int8", help="int8 for cpu, float16 for cuda")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=8,
                    help="max seconds per transcription chunk; short chunks stop Whisper from dropping repeated phrases (retakes)")
    ap.add_argument("--threads", type=int, default=max(4, (os.cpu_count() or 8) - 2))
    ap.add_argument("--prompt", default="",
                    help="vocabulary hint for the transcription, e.g. names Whisper tends to misspell")
    ap.add_argument("--min-silence", type=float, default=1.5)
    ap.add_argument("--pad-after", type=float, default=0.30)
    ap.add_argument("--pad-before", type=float, default=0.25)
    ap.add_argument("--emotional", default="", help="comma-separated clip names that get longer pads")
    ap.add_argument("--emotional-pads", default="0.45,0.30", help="pad-after,pad-before for --emotional clips")
    ap.add_argument("--restart-pause", type=float, default=0.3,
                    help="pause (s) before a phrase that can count as a restart")
    ap.add_argument("--no-retakes", action="store_true", help="only cut silences")
    ap.add_argument("--force", action="store_true", help="re-transcribe even if a cached transcript exists")
    args = ap.parse_args(argv)

    files = [os.path.abspath(f) for f in args.files]
    missing = [f for f in files if not os.path.isfile(f)]
    if missing:
        ap.error("file not found: " + ", ".join(missing))
    dup = duplicate_stems(files)
    if dup:
        ap.error("clips need different names, because outputs are named after them: " + ", ".join(dup))
    for tool in ("ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            ap.error(f"{tool} not found; install FFmpeg first")
    os.makedirs(args.out, exist_ok=True)
    emo = {e.strip() for e in args.emotional.split(",") if e.strip()}
    epa, epb = (float(x) for x in args.emotional_pads.split(","))
    cache = {p: os.path.join(args.out, stem(p) + ".whisperx.json") for p in files}
    keys = {p: source_key(p, args) for p in files}
    todo = [p for p in files if args.force or cached_transcript(cache[p], keys[p]) is None]
    if todo:
        print(f"WhisperX ({args.model}, {args.compute}, {args.device}) on {len(todo)} clip(s)...", flush=True)
        for p, al in transcribe(todo, args).items():
            write_json(cache[p], {"source": keys[p], "aligned": al})

    allres, md = [], ["# vlogcut report", "",
                      f"Silences >= {args.min_silence}s cut (pads: {args.pad_after}s after, {args.pad_before}s before).",
                      "Retakes: 3+ takes -> best take; 2 takes -> last clean take.", ""]
    with tempfile.TemporaryDirectory() as td:
        for p in files:
            dur, fps = probe(p)
            ws = flat_words(cached_transcript(cache[p], keys[p]))
            db, thr, floor, speech = envelope(load_wav16(p, td))
            groups = [] if args.no_retakes else find_retakes(ws, args)
            pa, pb = (epa, epb) if (stem(p) in emo or os.path.basename(p) in emo) else (args.pad_after, args.pad_before)
            keep, extra = build_keep(ws, groups, db, thr, dur, args, pa, pb)
            kept_s = sum(b - a for a, b in keep)
            retake_s = sum(t["end"] - t["start"] for g in groups for i, t in enumerate(g["takes"]) if i != g["chosen"])
            f = fps or 30.0
            rec = {"file": p, "clip": os.path.basename(p), "duration": round(dur, 3), "fps": fps,
                   "pads": [pa, pb], "energy": {"floor_db": round(float(floor), 1), "speech_db": round(float(speech), 1),
                                                 "threshold_db": round(float(thr), 1)},
                   "text": " ".join(w["word"] for w in ws),
                   "retakes": [{"rule": g["rule"], "chosen": g["chosen"],
                                "takes": [{k: t[k] for k in ("start", "end", "text", "score", "why")} for t in g["takes"]]}
                               for g in groups],
                   "untranscribed_sound_kept": [[round(x["start"], 2), round(x["end"], 2)] for x in extra],
                   "keep": [{"start": a, "end": b, "start_frame": round(a * f), "end_frame": round(b * f)}
                            for a, b in keep],
                   "kept_seconds": round(kept_s, 2), "removed_seconds": round(dur - kept_s, 2),
                   "removed_retakes_seconds": round(retake_s, 2)}
            write_json(os.path.join(args.out, stem(p) + ".cuts.json"), rec, indent=1)
            allres.append(rec)
            md += [f"## {rec['clip']}  ({dur:.1f}s -> {kept_s:.1f}s, {len(keep)} segment(s))", "",
                   "> " + rec["text"], ""]
            for g in rec["retakes"]:
                md.append(f"- **Retake** ({g['rule']}):")
                for i, t in enumerate(g["takes"]):
                    mark = "KEEP" if i == g["chosen"] else "cut "
                    md.append(f"  - [{mark}] {t['start']:.2f}-{t['end']:.2f}s score {t['score']}: \"{t['text']}\"")
            if extra:
                md.append(f"- Kept untranscribed sound at {rec['untranscribed_sound_kept']} (check it)")
            md.append("- Keep: " + ", ".join(f"{k['start']:.2f}-{k['end']:.2f}" for k in rec["keep"]))
            md.append("")
    write_json(os.path.join(args.out, "cuts.json"), allres, indent=1)
    with open(os.path.join(args.out, "report.md"), "w") as fh:
        fh.write("\n".join(md))
    tot = sum(r["duration"] for r in allres); kept = sum(r["kept_seconds"] for r in allres)
    print(f"Done: {len(allres)} clip(s), {tot:.1f}s -> {kept:.1f}s. Wrote {args.out}/cuts.json and report.md")


if __name__ == "__main__":
    main()
