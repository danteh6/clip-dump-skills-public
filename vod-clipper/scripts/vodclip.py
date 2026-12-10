"""VOD clipper: find every time the streamer calls a clip out loud ("insane clip" / "good clip" /
"solid clip" by default, see --labels) in a long VOD (Whisper word timestamps) and cut the moment
before it into a folder for clip-dump.

    python vodclip.py transcribe --vod VOD.mp4 [--track 0] [--model large-v3-turbo] --out transcript.json
    python vodclip.py find       --transcript transcript.json [--labels insane,good,solid] --out calls.json
    python vodclip.py cut        --vod VOD.mp4 --calls calls.json --out-dir clips
    python vodclip.py all        --vod VOD.mp4 --out-dir clips        (all three in a row)

Clips are named "<rank>-<tier>_<hh>h<mm>m<ss>s.mp4" (1-insane, 2-good, 3-solid, 4-uncategorized
for a bare "clip" with the default labels), so clip-dump's default file order puts the best tier
first and uncategorized last.
"""
import argparse, glob, json, os, re, shutil, subprocess, sys, tempfile, time

DEFAULT_LABELS = "insane,good,solid"  # words said right before "clip", best tier first (--labels)
DEFAULT_TIER = "uncategorized"  # a bare "clip" / "clip that" with no label: still saved, ranked last
TIERS, LABELS = {}, ()


def set_labels(labels):
    """Tier ranks from the label list (best first); a bare call always ranks last."""
    global TIERS, LABELS
    LABELS = tuple(w.strip().lower() for w in labels.split(",") if w.strip())
    TIERS = {w: i + 1 for i, w in enumerate(LABELS)}
    TIERS[DEFAULT_TIER] = len(LABELS) + 1


set_labels(DEFAULT_LABELS)


def find_ffmpeg(name="ffmpeg"):
    exe = shutil.which(name)
    if exe:
        return exe
    hits = glob.glob(os.path.expandvars(r"%LOCALAPPDATA%\Microsoft\WinGet\Packages\Gyan.FFmpeg*\*\bin\%s.exe" % name))
    if hits:
        return hits[0]
    sys.exit(f"{name} not found. Install it with: winget install Gyan.FFmpeg")


FFMPEG = find_ffmpeg()


def _cuda_dlls():
    """On Windows the pip NVIDIA wheels ship cuBLAS/cuDNN DLLs; make them findable for the GPU."""
    try:
        import nvidia
    except ImportError:
        return
    for base in nvidia.__path__:
        for b in glob.glob(os.path.join(base, "*", "bin")):
            os.environ["PATH"] = b + os.pathsep + os.environ["PATH"]
            if hasattr(os, "add_dll_directory"):
                os.add_dll_directory(b)


def hms(t):
    t = int(t)
    return f"{t // 3600:02d}h{t % 3600 // 60:02d}m{t % 60:02d}s"


# ---------------------------------------------------------------- transcribe

def cmd_transcribe(a):
    tmp = tempfile.mkdtemp(prefix="vodclip_")
    wav = os.path.join(tmp, "audio.wav")
    # the mic-only track is best if the VOD has several (OBS multitrack): fewer false calls
    r = subprocess.run([FFMPEG, "-v", "error", "-y", "-i", a.vod, "-map", f"0:a:{a.track}", "-ac", "1",
                        "-ar", "16000", wav], capture_output=True, text=True)
    if r.returncode:
        sys.exit("could not extract audio track %d:\n%s" % (a.track, r.stderr[-1500:]))
    _cuda_dlls()
    from faster_whisper import WhisperModel
    try:
        model = WhisperModel(a.model, device="cuda", compute_type="float16")
        device = "GPU"
    except Exception as e:  # no usable GPU: slower but works
        print(f"GPU unavailable ({str(e)[:120]}), using CPU", flush=True)
        model = WhisperModel(a.model, device="cpu", compute_type="int8")
        device = "CPU"
    t0 = time.time()
    import soundfile as sf  # hand Whisper samples directly (its own file reader clashes with PyAV here)
    audio, _ = sf.read(wav, dtype="float32")
    # No voice-activity filter: with game audio under the voice it threw away real calls (tested:
    # VAD at any threshold missed "insane/good clip"; without it every labelled call was found).
    # No initial prompt / hotwords: speech matching a prompt got dropped, and hotwords made Whisper
    # hallucinate "clip good clip good..." loops. Plain settings tested clean.
    segments, info = model.transcribe(audio, language="en", word_timestamps=True, vad_filter=False,
                                      condition_on_previous_text=False)
    out = []
    for seg in segments:
        out.append({"start": round(seg.start, 2), "end": round(seg.end, 2), "text": seg.text.strip(),
                    "words": [[round(w.start, 2), round(w.end, 2), w.word] for w in (seg.words or [])]})
        if len(out) % 50 == 0:
            print(f"  {hms(seg.end)} of {hms(info.duration)} transcribed", flush=True)
    json.dump({"vod": os.path.abspath(a.vod), "track": a.track, "duration": info.duration,
               "segments": out}, open(a.out, "w"), indent=1)
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"wrote {a.out}: {len(out)} segments, {hms(info.duration)} of audio in "
          f"{time.time() - t0:.0f}s on {device}")


# ---------------------------------------------------------------- find calls

def _w(s):
    return re.sub(r"[^a-z]", "", s.lower())


def cmd_find(a):
    tr = json.load(open(a.transcript))
    words = [(s, e, _w(w)) for seg in tr["segments"] for s, e, w in seg["words"]]
    calls = []
    for i, (s, e, w) in enumerate(words):
        if w != "clip":  # exact word: "clipped", "clips", "clipping" don't count
            continue
        tier, label = DEFAULT_TIER, None
        if i > 0 and words[i - 1][2] in LABELS and s - words[i - 1][1] < 1.0:
            tier = label = words[i - 1][2]
        ctx = " ".join(x[2] for x in words[max(0, i - 6):i + 4])
        calls.append({"t": round(s, 2), "tier": tier, "labelled": bool(label), "said": ctx})
    # hallucination guard: Whisper sometimes loops ("clip good clip good clip..."). Nobody says
    # "clip" 3+ times in 10s, so drop calls that sit in such a burst.
    loop = {i for i, c in enumerate(calls)
            if sum(1 for d in calls if abs(d["t"] - c["t"]) <= 5.0) >= 3}
    if loop:
        print(f"ignored {len(loop)} call(s) in suspected transcription loops "
              f"(around {', '.join(sorted({hms(calls[i]['t']) for i in loop}))}) - spot-check those")
    calls = [c for i, c in enumerate(calls) if i not in loop]
    # one clip per moment: calls within 10s ("insane clip, insane clip") are one clip, best tier wins
    clips = []
    for c in calls:
        if clips and c["t"] - clips[-1]["calls"][-1] <= 10.0:
            m = clips[-1]
            m["calls"].append(c["t"])
            if TIERS[c["tier"]] < TIERS[m["tier"]]:
                m["tier"] = c["tier"]
            m["said"] += " | " + c["said"]
        else:
            clips.append({"tier": c["tier"], "calls": [c["t"]], "said": c["said"]})
    for i, m in enumerate(clips):
        start = m["calls"][0] - a.before
        if i:  # never overlap the previous clip, or one kill could end up in the dump twice
            start = max(start, clips[i - 1]["end"])
        m["start"] = round(max(0.0, start), 2)
        m["end"] = round(m["calls"][-1] + a.after, 2)
    json.dump({"vod": tr["vod"], "before": a.before, "after": a.after, "labels": ",".join(LABELS), "clips": clips},
              open(a.out, "w"), indent=2)
    unl = sum(1 for c in calls if not c["labelled"])
    print(f"{len(calls)} calls -> {len(clips)} clips "
          f"({', '.join(f'{sum(1 for m in clips if m['tier'] == t)} {t}' for t in TIERS)})"
          + (f"; {unl} call(s) had no label -> '{DEFAULT_TIER}'" if unl else ""))
    for m in clips:
        print(f"  {hms(m['calls'][0])}  {m['tier']:6s}  \"{m['said']}\"")
    print(f"wrote {a.out}")


# ---------------------------------------------------------------- cut

def _kill_detector():
    """clip-dump's elim-badge detector (skull icon on the kill badge; utility kills ignored)."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "clip-dump", "scripts"))
    import clipdump
    def kills_in(path):
        dur, w, h = clipdump.probe(path)
        res = clipdump.detect_kills(path, clipdump.center_crop_box(w, h))
        return res[0] if res else []
    return kills_in


def elim_before_call(kills, call_offset):
    """A call only counts when an elim badge pops up before it: "clip" also gets said in normal
    conversation, and those calls shouldn't become clips. Window: from just after the
    clip starts (a badge already on screen at 0s is an older kill) to 1s after the call (the badge
    can land a beat after the words)."""
    return [k for k in kills if 0.3 < k <= call_offset + 1.0]


def cmd_cut(a):
    cl = json.load(open(a.calls))
    if cl.get("labels"):  # rank tiers the way `find` did, even when `cut` runs on its own
        set_labels(cl["labels"])
    os.makedirs(a.out_dir, exist_ok=True)
    kills_in = None if a.no_elim_check else _kill_detector()
    rej_dir = os.path.join(a.out_dir, "no_elim")
    manifest, rejected = [], []
    for m in sorted(cl["clips"], key=lambda m: (TIERS[m["tier"]], m["start"])):
        name = f"{TIERS[m['tier']]}-{m['tier']}_{hms(m['calls'][0])}.mp4"
        out = os.path.join(a.out_dir, name)
        # re-encode (not stream copy) so the clip starts exactly where asked, not on a keyframe.
        # CRF 10 / slow = visually lossless copy of the VOD; CRF 18 / veryfast added visible loss on
        # top of the already-compressed stream VOD.
        r = subprocess.run([FFMPEG, "-v", "error", "-y", "-ss", str(m["start"]), "-to", str(m["end"]),
                            "-i", cl["vod"], "-c:v", "libx264", "-preset", "slow", "-crf", "10",
                            "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", out],
                           capture_output=True, text=True)
        if r.returncode:
            print(f"  FAILED {name}: {r.stderr[-300:]}")
            continue
        if kills_in:
            call_offset = m["calls"][0] - m["start"]
            elims = elim_before_call(kills_in(out), call_offset)
            if not elims:
                # no elim before the call: probably "clip" said in passing. Kept aside, not deleted.
                os.makedirs(rej_dir, exist_ok=True)
                shutil.move(out, os.path.join(rej_dir, name))
                rejected.append({"file": os.path.join("no_elim", name), **m})
                print(f"  {name}  -> no_elim\\ (no elim in the {call_offset:.0f}s before the call: \"{m['said']}\")")
                continue
            m = {**m, "elims": [round(m["start"] + k, 2) for k in elims]}
        manifest.append({"file": name, **m})
        print(f"  {name}  ({m['end'] - m['start']:.0f}s)" + (f"  {len(m['elims'])} elim(s)" if "elims" in m else ""))
    json.dump({"vod": cl["vod"], "clips": manifest, "no_elim": rejected},
              open(os.path.join(a.out_dir, "clips.json"), "w"), indent=2)
    print(f"cut {len(manifest)} clips into {a.out_dir}"
          + (f"; {len(rejected)} call(s) had no elim before them -> {rej_dir} (check them)" if rejected else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("transcribe")
    t.add_argument("--vod", required=True)
    t.add_argument("--track", type=int, default=0, help="audio track index (mic-only track if there is one)")
    t.add_argument("--model", default="large-v3-turbo")
    t.add_argument("--out", default="transcript.json")
    f = sub.add_parser("find")
    f.add_argument("--transcript", default="transcript.json")
    f.add_argument("--before", type=float, default=30.0, help="seconds kept before the call")
    f.add_argument("--after", type=float, default=3.0, help="seconds kept after the call")
    f.add_argument("--labels", default=DEFAULT_LABELS,
                   help="comma-separated words said before 'clip', best tier first (default: %(default)s)")
    f.add_argument("--out", default="calls.json")
    c = sub.add_parser("cut")
    c.add_argument("--vod", help="(unused; the VOD path comes from calls.json)")
    c.add_argument("--calls", default="calls.json")
    c.add_argument("--out-dir", required=True)
    c.add_argument("--no-elim-check", action="store_true", help="keep every call, even with no elim before it")
    al = sub.add_parser("all")
    al.add_argument("--vod", required=True)
    al.add_argument("--out-dir", required=True)
    al.add_argument("--track", type=int, default=0)
    al.add_argument("--model", default="large-v3-turbo")
    al.add_argument("--before", type=float, default=30.0)
    al.add_argument("--after", type=float, default=3.0)
    al.add_argument("--labels", default=DEFAULT_LABELS)
    al.add_argument("--no-elim-check", action="store_true")
    a = ap.parse_args()
    set_labels(getattr(a, "labels", None) or DEFAULT_LABELS)
    if a.cmd == "all":
        os.makedirs(a.out_dir, exist_ok=True)
        a.out = os.path.join(a.out_dir, "transcript.json")
        cmd_transcribe(a)
        a.transcript, a.out = a.out, os.path.join(a.out_dir, "calls.json")
        cmd_find(a)
        a.calls = a.out
        cmd_cut(a)
    else:
        {"transcribe": cmd_transcribe, "find": cmd_find, "cut": cmd_cut}[a.cmd](a)


if __name__ == "__main__":
    main()
