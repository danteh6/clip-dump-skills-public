"""Clip dump builder: scan gameplay clips for kills, plan beat-synced cuts, render a 9:16 reel.

    python clipdump.py scan   --clips DIR [--out scan.json]
    python clipdump.py plan   --scan scan.json --song SONG [--style ultrafast|normal|slow|pace] [--out plan.json] [...]
    python clipdump.py render --plan plan.json --out dump.mp4

scan.json and plan.json are plain JSON so kills / cuts can be corrected by hand between steps.
"""
import argparse, difflib, glob, json, os, re, shutil, subprocess, sys, tempfile

import cv2
import librosa
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SFX = os.path.join(HERE, "..", "assets", "blizzard-elimination.mp3")
EXAMPLE_CTA = os.path.join(HERE, "..", "assets", "cta-example.png")  # sample end screen; use your own
VIDEO_EXT = (".mp4", ".mov", ".mkv", ".webm", ".avi")
OUT_W, OUT_H, OUT_FPS = 1080, 1920, 30
# Quality: pieces are lossless temp files (x264 qp 0), so the video goes through exactly one lossy
# encode: the final one, at CRF 10 / veryslow (highest practical x264 quality).
# Upscaling uses Lanczos (sharper than the default bicubic on the 1.78x crop upscale).
PIECE_CODEC = ["-c:v", "libx264", "-preset", "ultrafast", "-qp", "0", "-pix_fmt", "yuv420p"]
FINAL_CODEC = ["-c:v", "libx264", "-preset", "veryslow", "-crf", "10", "-profile:v", "high",
               "-pix_fmt", "yuv420p"]
HARD_MAX = 59.0  # TikTok flags videos over this; plan and render both refuse to exceed it
STREAK_LEAD = 1.5  # a streak's first kill counts as part of it only this close to the 2nd
STREAK_GAP = 4.0  # kills this close in a row form a multi-kill streak (flagged kills inside one stay)
ULT_WINDOW = 8.0  # an ult this close before a moment's first kill pulls the moment's start back to it
# Ult bridge: entering an ult at the end of one clip and landing it at the start of the next reads
# as one continuous ult and looks great, so the planner sets it up on purpose. A moment whose clip activates the ult within BRIDGE_MAX s after
# its last kill (ult ready at the cut) is followed by a moment that opens on an ult: A runs on to just
# past its ult press, B starts just past its own press, so the cut reads as one ult, entered then landed.
BRIDGE_MAX = 3.0
BRIDGE_A_PAST = 0.2   # A ends this long after its ult press (the press is seen, not its result)
BRIDGE_B_PAST = 0.3   # B starts this long after its ult press (already mid-ult)

STYLES = {
    # All three presets: every cut on a hit in the song, an elim SFX on every kill landing on a
    # beat, kills from one clip that are close together kept as one shot, lead-ins never trimmed.
    #
    # ULTRAFAST: ~1s setup. Footage between kills in one clip is ramped as a whole
    # (approach=0), 0.8x-1.8x, so each kill lands on a beat. Short and punchy (~40s for 8 clips).
    "ultrafast": dict(lead=1.0, tail=0.5, min_len=0.8, merge_gap=4.5, piece_max=2.0, speed_hi=1.8,
                      approach=0.0, approach_hi=1.8, slow_lo=0.8, onset_pct=80, sfx=True),
    # NORMAL (default): ~1.8s setup. Dead time between kills fast-forwards up to 1.8x
    # but stops `approach` s before the next kill; that run-up plays at normal speed, or slow-mo
    # (down to slow_lo) when that puts the kill on a beat. (~60s for 8 clips)
    "normal": dict(lead=1.8, tail=0.7, min_len=1.0, merge_gap=4.5, piece_max=2.0, speed_hi=1.8,
                   approach=1.2, approach_hi=1.1, slow_lo=0.7, onset_pct=80, sfx=True),
    # SLOW: NORMAL with ~3.3s setup for clips that need more context. Long
    # (~78s for 8 clips) — only on request, when clips feel cut off.
    "slow": dict(lead=3.3, tail=0.7, min_len=1.0, merge_gap=5.0, piece_max=2.0, speed_hi=1.8,
                 approach=1.2, approach_hi=1.1, slow_lo=0.7, onset_pct=80, sfx=True),
    # General sample: fast pace, cuts still land on beats but clips breathe a bit more, no ramps.
    "pace": dict(lead=2.5, tail=0.8, min_len=1.5, merge_gap=4.0, piece_max=99.0, speed_hi=1.0,
                 approach=0.0, approach_hi=1.0, slow_lo=1.0, onset_pct=60, sfx=False),
}


def find_ffmpeg(name="ffmpeg"):
    exe = shutil.which(name)
    if exe:
        return exe
    pat = os.path.expandvars(r"%LOCALAPPDATA%\Microsoft\WinGet\Packages\Gyan.FFmpeg*\*\bin\%s.exe" % name)
    hits = glob.glob(pat)
    if hits:
        return hits[0]
    sys.exit(f"{name} not found. Install it with: winget install Gyan.FFmpeg")


FFMPEG, FFPROBE = find_ffmpeg("ffmpeg"), find_ffmpeg("ffprobe")


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit("ffmpeg failed:\n" + " ".join(cmd) + "\n" + r.stderr[-2000:])
    return r


def probe(path):
    r = run([FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_entries",
             "stream=width,height:format=duration", "-of", "json", path])
    d = json.loads(r.stdout)
    s = d["streams"][0]
    return float(d["format"]["duration"]), int(s["width"]), int(s["height"])


def center_crop_box(w, h):
    """9:16 crop centred on the crosshair; full frame if the source is already vertical."""
    if w / h <= OUT_W / OUT_H + 1e-3:
        return 0, 0, w, h
    cw = int(round(h * OUT_W / OUT_H)) // 2 * 2
    return (w - cw) // 2, 0, cw, h


# ---------------------------------------------------------------- kill detection

SKULL = cv2.imread(os.path.join(HERE, "..", "assets", "ow-elim-skull.png"), cv2.IMREAD_GRAYSCALE)
SKULL_REL_H = SKULL.shape[0] / 1080  # icon height relative to frame height in a full-gameplay clip
CAL_SCALES = np.arange(0.55, 1.36, 0.05)  # facecam layouts shrink the gameplay, so search smaller too
MATCH_MIN = 0.8  # real skulls score 0.85-0.99 at the right size; HUD noise tops out ~0.8


def _roi(frame):
    h, w = frame.shape[:2]
    roi = frame[int(h * .55):int(h * .93), int(w * .12):int(w * .88)]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    return roi, gray, cv2.GaussianBlur((gray > 190).astype(np.float32), (3, 3), 0)


def _skull(h, sc):
    ih = max(8, int(round(SKULL_REL_H * h * sc)))
    tpl = cv2.resize(SKULL, (int(round(SKULL.shape[1] * ih / SKULL.shape[0])), ih), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur((tpl > 127).astype(np.float32), (3, 3), 0)


def calibrate_scale(cap, h):
    """Pick the skull size this clip uses: the scale whose best match across the clip is highest."""
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    best = np.zeros(len(CAL_SCALES))
    for f in np.linspace(0, max(0, n - 1), min(n, 120)).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
        ok, fr = cap.read()
        if not ok:
            continue
        _, _, white = _roi(fr)
        for k, sc in enumerate(CAL_SCALES):
            best[k] = max(best[k], cv2.matchTemplate(white, _skull(h, sc), cv2.TM_CCOEFF_NORMED).max())
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    k = int(np.argmax(best))
    return (float(CAL_SCALES[k]), float(best[k])) if best[k] >= 0.85 else (None, float(best[k]))


def elim_icons(frame, tpl):
    """Overwatch elim badges, found by their skull-and-crossbones icon (assist badges use a
    different icon, so they're ignored). Returns a binarized thumb of the victim's name for each
    badge, which identifies it across frames so one kill counts once however long it stays up."""
    roi, gray, white = _roi(frame)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    badge_bg = (cv2.inRange(hsv, (0, 100, 110), (10, 255, 255)) | cv2.inRange(hsv, (140, 90, 110), (180, 255, 255))) > 0
    ih, iw = tpl.shape
    res = cv2.matchTemplate(white, tpl, cv2.TM_CCOEFF_NORMED)
    found = []
    for _ in range(6):
        _, score, _, (px, py) = cv2.minMaxLoc(res)
        if score < MATCH_MIN:
            break
        res[max(0, py - ih):py + ih, max(0, px - ih):px + ih] = -1
        pad = max(2, ih // 4)
        if badge_bg[max(0, py - pad):py + ih + pad, max(0, px - pad):px + iw + pad].mean() < 0.3:
            continue  # skull must sit on a red/pink badge
        nx0 = px + iw + ih // 4
        name = gray[max(0, py - 3):py + ih + 3, max(0, nx0 - 3):nx0 + ih * 5 + 3]
        if name.shape != (ih + 6, ih * 5 + 6):
            continue
        # keep only the badge itself: stop at the first gap in the red/pink background, so short
        # names don't pick up whatever is behind the badge (which changes as badges shift slots)
        on_badge = badge_bg[max(0, py - 3):py + ih + 3, max(0, nx0 - 3):nx0 + ih * 5 + 3].mean(axis=0) > .25
        gap = np.convolve(~on_badge, np.ones(max(2, ih // 2)), "valid") >= max(2, ih // 2)
        end = int(np.argmax(gap)) if gap.any() else name.shape[1]
        thumb = (name > 180).astype(np.float32)
        thumb[:, end:] = 0
        # the whole badge strip, read later to tell kills from utility ("ELIMINATED X'S TURRET")
        strip = roi[max(0, py - pad):py + ih + pad, max(0, px - pad):px + ih * 32]
        found.append((thumb, strip))
    return found


def _same_badge(stored, new):
    inner = new[3:-3, 3:-3]
    if inner.std() < 1e-3 or stored.std() < 1e-3:
        return False
    return cv2.matchTemplate(stored, inner, cv2.TM_CCOEFF_NORMED).max() > 0.55


def detect_kills(path, crop, with_damage=False):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    x, y, cw, ch = crop
    sc, _ = calibrate_scale(cap, ch)
    if sc is None:
        cap.release()
        return []
    tpl = _skull(ch, sc)
    step = max(1, int(round(fps / 30)))  # 30 checks per second is plenty
    tracks, history, i = [], [], 0  # history: (t, badges on screen)
    while cap.grab():
        if i % step == 0:
            _, fr = cap.retrieve()
            t = i / fps
            thumbs = elim_icons(fr[y:y + ch, x:x + cw], tpl)
            before = min((n for ht, n in history if t - ht <= 0.5), default=0)
            history.append((t, len(thumbs)))
            for thumb, strip in thumbs:
                tr = next((tr for tr in tracks if t - tr["last"] < 3.5 and _same_badge(tr["thumb"], thumb)), None)
                if tr:
                    tr["last"], tr["hits"] = t, tr["hits"] + 1
                    if tr["hits"] <= 9 and tr["hits"] % 2:  # OCR misses some frames: keep a few
                        tr["strips"].append(strip)
                else:
                    # a badge that just slid to another slot looks new; a real kill adds a badge
                    tracks.append({"first": t, "last": t, "hits": 1, "thumb": thumb, "strips": [strip],
                                   "adds": len(thumbs) > before})
        i += 1
    cap.release()
    # a real badge stays on screen ~3s; a few-frame match is an effect or noise
    kills, utility, damage = [], [], []
    for tr in sorted((tr for tr in tracks if tr["hits"] >= 6 and tr["adds"]), key=lambda tr: tr["first"]):
        t = round(tr["first"], 2)
        if any(is_utility(s) for s in tr["strips"]):
            utility.append(t)
        elif not kills or t - kills[-1] > 0.2:
            kills.append(t)
            if with_damage:
                damage.append(badge_damage(tr["strips"]))
    return (kills, utility, damage) if with_damage else (kills, utility)


def badge_damage(strips):
    """The damage number on a newer kill badge ('NAME  100'), read by OCR from a few frames of the
    badge; the most common reading wins. Only a separate all-digit token counts (names can end in
    digits, e.g. NISH11). None = no number found (older badges, or OCR failed)."""
    reads = []
    for s in strips:
        try:
            res, _ = _ocr()(cv2.resize(s, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC))
        except ImportError:
            return None
        boxes = sorted(res or [], key=lambda r: min(p[0] for p in r[0]))
        toks = " ".join(txt for _, txt, _ in boxes).split()
        if len(toks) >= 2 and toks[-1].isdigit() and 1 <= int(toks[-1]) <= 100:
            reads.append(int(toks[-1]))
    return max(set(reads), key=reads.count) if reads else None


def is_utility(strip):
    """Destroyed deployables (turrets, Pig Pen, ...) get the same skull badge as a kill but read
    'ELIMINATED <NAME>'S <THING>'; a real kill badge is just the victim's name. These are not
    kills and must never get a moment or an elim sound (they wreck the pacing)."""
    try:
        res, _ = _ocr()(cv2.resize(strip, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC))
    except ImportError:
        return False  # no OCR installed: keep it, spot-check the sheet by eye
    text = _norm(" ".join(txt for _, txt, _ in res or []))
    return any(w in text for w in ("eliminated", "turret", "pigpen"))


def detect_ults(path):
    """When the player used their ultimate: the ult meter (bottom centre of a 16:9 frame) goes
    from charged (a number >= 50, or the ready icon with its blue ring) to 0. Read ~5x a second
    by OCR; a 0 needs a second low reading within 2s to count. Returns the activation times (the
    last charged moment before the 0), or [] without OCR / for non-16:9 clips."""
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    if not h or w / h < 1.5:
        cap.release()
        return []
    try:
        ocr = _ocr()
    except ImportError:
        cap.release()
        return []
    cx, cy, r = int(w * .5), int(h * .857), h * .042
    box = (int(cy - r * 1.4), int(cy + r * 1.4), int(cx - r * 1.4), int(cx + r * 1.4))
    ys, xs = np.mgrid[0:box[1] - box[0], 0:box[3] - box[2]]
    d = np.hypot(ys - (box[1] - box[0]) / 2, xs - (box[3] - box[2]) / 2)
    ring = (d > r * .75) & (d < r * 1.25)
    step = max(1, int(round(fps / 5)))
    samples, i = [], 0  # (t, meter number or None, blue ring fraction)
    while cap.grab():
        if i % step == 0:
            _, fr = cap.retrieve()
            m = fr[box[0]:box[1], box[2]:box[3]]
            blue = (cv2.inRange(cv2.cvtColor(m, cv2.COLOR_BGR2HSV), (95, 140, 190), (130, 255, 255)) > 0)
            res, _ = ocr(cv2.resize(m, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC))
            # the meter's italic 0 OCRs as "D" (or "O")
            txt = "".join(t for _, t, _ in res or []).translate(str.maketrans("DOo", "000"))
            digits = "".join(ch for ch in txt if ch.isdigit())[:3]
            samples.append((i / fps, int(digits) if digits else None, (blue & ring).sum() / ring.sum()))
        i += 1
    cap.release()
    ults, charged_at = [], None
    for j, (t, v, b) in enumerate(samples):
        # charged = the ready icon's blue ring (an ult can only be used at 100%; a number like 81
        # under a hack symbol can OCR as 0, so numbers never count as charged)
        if v is None and b >= 0.3:
            charged_at = t
        elif v is not None and v <= 2 and charged_at is not None:
            # a second low reading confirms it; an ult can't recharge within 20s (misreads near
            # the end of a clip / killcam otherwise look like repeat ults)
            if any(v2 is not None and v2 <= 3 for t2, v2, _ in samples[j + 1:] if t2 - t <= 2.0) \
                    and not (ults and t - ults[-1] < 20):
                ults.append(round(min(charged_at + 0.2, t), 2))
                charged_at = None
        elif v is not None and v < 50:
            # low-quality clips: the blurry 0 doesn't OCR, the first readable number is a few %.
            # Ready -> ring gone >=1s -> <=15% within 5s can only be an ult.
            if charged_at is not None and v <= 15 and 1.0 <= t - charged_at <= 5.0 \
                    and all(b2 < 0.3 for t2, _, b2 in samples if charged_at < t2 < t) \
                    and not (ults and t - ults[-1] < 20):
                ults.append(round(charged_at + 0.2, 2))
            charged_at = None
    return ults


def loudest_moment(path):
    """Fallback climax for clips with no detected kill: peak of game audio."""
    tmp = os.path.join(tempfile.mkdtemp(), "a.wav")
    r = subprocess.run([FFMPEG, "-v", "error", "-y", "-i", path, "-vn", "-ac", "1", "-ar", "11025", tmp],
                       capture_output=True)
    if r.returncode != 0 or not os.path.exists(tmp):
        return None
    y, sr = librosa.load(tmp, sr=11025)
    if len(y) < sr:
        return None
    rms = librosa.feature.rms(y=y, hop_length=512)[0]
    return round(float(np.argmax(rms) * 512 / sr), 2)


_OCR = None


def _ocr():
    global _OCR
    if _OCR is None:
        from rapidocr_onnxruntime import RapidOCR
        _OCR = RapidOCR()
    return _OCR


def _norm(s):
    return "".join(ch for ch in s.lower() if ch.isalnum())


def feed_rows(frame):
    """Overwatch kill feed, top-right of a 16:9 frame: one entry per row, 'KILLER [icons] VICTIM'.
    Returns [(killer, victim)] per row (normalized text; victim '' if only one name was read)."""
    h, w = frame.shape[:2]
    roi = frame[int(h * .02):int(h * .32), int(w * .62):w]
    res, _ = _ocr()(cv2.resize(roi, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC))
    rows = []
    for box, txt, _ in sorted(res or [], key=lambda r: sum(p[1] for p in r[0]) / 4):
        ys = [p[1] for p in box]
        yc, bh, x0 = sum(ys) / 4, max(ys) - min(ys), min(p[0] for p in box)
        if rows and abs(yc - rows[-1][0]) < max(bh, 8) * 0.6:
            rows[-1][1].append((x0, txt))
        else:
            rows.append([yc, [(x0, txt)]])
    out = []
    for _, items in rows:
        toks = [_norm(t) for _, t in sorted(items) if _norm(t)]
        if toks:
            out.append((toks[0], toks[-1] if len(toks) > 1 else ""))
    return out


def final_blows(path, kills, player):
    """Per kill (found by the centre badge): was it the player's FINAL BLOW? In 1920x1080 clips the
    kill feed (top right) shows 'KILLER -> VICTIM'; the player's name on the LEFT of the entry that
    appears with the kill = final blow. Returns True / False (an assist, or someone else's final
    blow) / None (no kill feed, e.g. a 9:16 export, or unreadable) per kill."""
    cap = cv2.VideoCapture(path)
    w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    if not h or w / h < 1.5:
        cap.release()
        return [None] * len(kills)
    me = _norm(player)

    def is_me(tok):
        return me in tok or difflib.SequenceMatcher(None, tok, me).ratio() >= 0.75

    def rows_at(t):
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t) * 1000)
        ok, fr = cap.read()
        return feed_rows(fr) if ok else None

    out = []
    for k in kills:
        before = rows_at(k - 0.6)
        after = [r for r in (rows_at(k + d) for d in (0.25, 0.6)) if r]
        new = [r for rows in after for r in rows if before is not None and r not in before]
        out.append(None if before is None or not new else any(is_me(killer) for killer, _ in new))
    cap.release()
    return out


def cmd_scan(a):
    files = sorted(f for f in glob.glob(os.path.join(a.clips, "*")) if f.lower().endswith(VIDEO_EXT))
    if not files:
        sys.exit(f"no video files in {a.clips}")
    clips = []
    for f in files:
        dur, w, h = probe(f)
        crop = center_crop_box(w, h)
        kills, utility, damage = detect_kills(f, crop, with_damage=True)
        clip = {"file": os.path.abspath(f), "duration": round(dur, 2), "size": [w, h],
                "crop": list(crop), "kills": kills}
        if any(d is not None for d in damage):
            clip["damage"] = damage  # badge damage number per kill (None = unread)
        if utility:
            clip["utility_ignored"] = utility
        ults = detect_ults(f)
        if ults:
            clip["ults"] = ults
        if not kills:
            clip["climax"] = loudest_moment(f)
        fb = ""
        if kills and w / h >= 1.5 and a.player:  # 1920x1080: the kill feed says whose final blow it was
            clip["final_blow"] = final_blows(f, kills, a.player)
            mark = {True: "FB", False: "no", None: "?"}
            fb = "  final blow: " + " ".join(f"{k}={mark[v]}" for k, v in zip(kills, clip["final_blow"]))
        if clip.get("damage"):
            fb += "  damage: " + " ".join(f"{k}={'?' if d is None else d}" for k, d in zip(kills, damage))
        clips.append(clip)
        print(f"{os.path.basename(f):40s} {dur:6.1f}s  kills: {kills or '-'}"
              + ("" if kills else f"  (no kills, loudest at {clip['climax']}s)") + fb
              + (f"  utility ignored (not kills): {utility}" if utility else "")
              + (f"  ult used: {ults}" if ults else ""))
    json.dump({"clips": clips}, open(a.out, "w"), indent=2)
    print(f"\nwrote {a.out}  ({sum(len(c['kills']) for c in clips)} kills in {len(clips)} clips)")


def cmd_lyrics(a):
    """Where the singing is: Whisper (faster-whisper, word timestamps) over the song, printing each
    sung line with its start time. Use it to pick --song-start on a lyric (dumps that open on
    words do better) instead of guessing from loudness, which can't tell a vocal from a band hit."""
    from faster_whisper import WhisperModel
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Japanese etc. on a Windows console
    # decode with ffmpeg ourselves: faster-whisper's own decoder breaks on some PyAV versions
    raw = subprocess.run([FFMPEG, "-v", "error", "-i", a.song, "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    audio = np.frombuffer(raw, np.float32)
    try:
        model = WhisperModel(a.model, device="cuda", compute_type="float16")
        segs, _ = model.transcribe(audio, word_timestamps=True, vad_filter=False, beam_size=5)
        segs = list(segs)
    except Exception:  # no GPU / CUDA libs: CPU is slower but fine for one song
        model = WhisperModel(a.model, device="cpu", compute_type="int8")
        segs, _ = model.transcribe(audio, word_timestamps=True, vad_filter=False, beam_size=5)
        segs = list(segs)
    lines = []
    for s in segs:
        words = [w for w in (s.words or []) if w.word.strip()]
        if not words:
            continue
        start = words[0].start
        lines.append({"start": round(start, 2), "end": round(words[-1].end, 2), "text": s.text.strip()})
        print(f"{start:7.2f}  {s.text.strip()}")
    if a.out:
        json.dump(lines, open(a.out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
        print(f"\nwrote {a.out}")


# ---------------------------------------------------------------- planning

def song_hits(song, start, pct):
    """Returns (hits, song_length). hits = beats + strong onsets: where cuts and kills land."""
    y, sr = librosa.load(song, sr=22050, offset=start)
    env = librosa.onset.onset_strength(y=y, sr=sr)
    on = librosa.onset.onset_detect(onset_envelope=env, sr=sr, units="frames", backtrack=True)
    _, beats = librosa.beat.beat_track(onset_envelope=env, sr=sr, units="time")
    if len(on) == 0:
        return beats, len(y) / sr
    strength = env[on]
    strong = librosa.frames_to_time(on[strength >= np.percentile(strength, pct)], sr=sr)
    # union of strong onsets and beats, deduped
    hits = np.unique(np.round(np.concatenate([strong, beats]), 2))
    return hits, len(y) / sr


# Song mood decides the elim sound: hype songs (rock, punk, metal, rap, anime openings, EDM) get
# one on every kill; chill songs (bedroom pop, indie, acoustic, R&B, piano) get none: an elim sound
# fits over a rock chorus but feels wrong over a soft song.
#
# Tempo and loudness can't tell them apart (a fast indie song can be as loud as pop-punk). What
# does: distortion and brightness, i.e. spectral flatness (noisy guitars, cymbals) plus the share
# of energy above 2.5 kHz. Measured over the dump section of a 34-song test library: rock / punk /
# anime openings scored >= 5.9, chill songs <= 5.5. Rap does NOT separate from chill R&B this way
# (rap tracks scored 1.3-4.5), so `--mood auto` is only a fallback: the skill picks --mood from
# the song's genre.
ENERGY_HYPE = 5.7


def song_energy(song, start, dur=50.0):
    """Distortion/brightness score of the part of the song the dump uses (see ENERGY_HYPE)."""
    y, sr = librosa.load(song, sr=22050, offset=start, duration=dur)
    flat = float(np.mean(librosa.feature.spectral_flatness(y=y))) * 100
    S = np.abs(librosa.stft(y)) ** 2
    f = librosa.fft_frequencies(sr=sr)
    hi = float(S[f > 2500].sum() / max(S.sum(), 1e-12)) * 100
    return round(flat + 0.5 * hi, 2)


def tier_rank(c):
    """vod-clipper's label from the filename: 1 = insane, 2 = good, 3 = solid, 4 = uncategorized
    (a bare "clip" call); 0 = not from vod-clipper."""
    m = re.match(r"([1234])-(insane|good|solid|uncategorized)_", os.path.basename(c["file"]).lower())
    return int(m.group(1)) if m else 0


def nearest_hit(hits, target, lo, hi):
    cand = hits[(hits >= lo - 1e-6) & (hits <= hi + 1e-6)]
    if len(cand) == 0:
        return None
    return float(cand[np.argmin(np.abs(cand - target))])


def frame(x):
    return round(x * OUT_FPS) / OUT_FPS  # whole frames, so concat doesn't drift off the beat


def plan_moment(c, ks, t, hits, st, hold=None, pre=None, last=None, end_at=None):
    """Lay one moment (kills ks from clip c) onto the reel starting at reel time t, which sits on
    a hit. Returns (pieces, kill reel times, end time). A piece is [src_in, src_out, speed].
    hold: for the reel's last moment, keep at least this long after the final kill (the CTA plays
    over the end, and must not cover the kill), still ending on a hit.
    pre: source time of an ult activation before the first kill. The moment then starts there and
    fast-forwards (1.2x-speed_hi) up to the normal lead-in, so the ult is shown, not cut.
    last: source time of the final badge when the moment's last kill is a group of simultaneous
    kills (ks holds only each group's first kill); the shot plays on to it before the tail, so
    no badge of the group gets cut off.
    end_at: ult bridge: the tail runs on to this source time (just past the ult press) instead of
    the normal tail, ending on a hit (0.8x-1.8x to reach it)."""
    lead = st["lead"]
    span = ks[0] - min(lead, ks[0]) - pre if pre is not None and not st.get("lead_exact") else 0
    if span > 0.4:
        lead = frame(min(lead, ks[0]))
        top = max(st["speed_hi"], 1.2)
        want = t + span / ((1.2 + top) / 2) + lead
        h = nearest_hit(hits, want, t + span / top + lead, t + span / 1.2 + lead)
        kill = frame(h if h is not None else want)
        pieces = [[pre, ks[0] - lead, span / (kill - lead - t)], [ks[0] - lead, ks[0], 1.0]]
        kill_at = [kill]
        s, o = ks[0], kill
    else:
        # lead-in at normal speed (time to set the play up), nudged so the first kill lands on a hit
        if st.get("lead_exact"):  # one-off per-moment override: exactly this much setup, no snapping
            lead = frame(min(lead, ks[0]))
        else:
            h = nearest_hit(hits, t + lead, t + lead - 0.5, t + min(lead + 0.5, ks[0]))
            lead = frame(min((h - t) if h is not None else lead, ks[0]))
        pieces, kill_at = [[ks[0] - lead, ks[0], 1.0]], [t + lead]
        s, o = ks[0], t + lead
    ap = st["approach"]
    for k in ks[1:]:
        span = k - s
        if ap > 0 and span > ap + 0.6:
            # dead time before the run-up: normal speed, or fast-forward if speed_hi allows it
            fast = span - ap
            sp = min(st["speed_hi"], max(1.0, fast / st["piece_max"]))
            o_f = max(frame(o + fast / sp), o + 1 / OUT_FPS)
            pieces.append([s, k - ap, fast / (o_f - o)])
            s, o, span = k - ap, o_f, ap
        if ap > 0:
            # run-up into the kill: normal speed, or slow-mo if that lands the kill on a beat
            want = span
            h = nearest_hit(hits, o + span, o + span / st["approach_hi"], o + span / st["slow_lo"])
        else:
            # no separate run-up (ULTRAFAST): ramp the whole gap, sped up if it's long
            sp = min(st["speed_hi"], max(1.0, span / st["piece_max"]))
            want = span / sp
            h = nearest_hit(hits, o + want, o + span / st["speed_hi"], o + span / st["slow_lo"])
        o2 = max(frame(h if h is not None else o + want), o + 1 / OUT_FPS)
        pieces.append([s, k, span / (o2 - o)])
        s, o = k, o2
        kill_at.append(o)
    if last is not None and last > s:  # rest of a simultaneous group: real time, no extra sound
        o2 = max(frame(o + last - s), o + 1 / OUT_FPS)
        pieces.append([s, last, (last - s) / (o2 - o)])
        s, o = last, o2
    # tail at normal speed, ending on a hit (this is the cut into the next clip)
    avail = c["duration"] - s
    if hold:
        h = nearest_hit(hits, o + hold, o + hold, o + hold + 0.6)
        end = frame(h if h is not None else o + hold)
        # clip runs out before the hold ends: slow the tail down (not below 0.5x) to fill it
        speed = max(0.5, min(1.0, avail / (end - o))) if avail > 0 else 1.0
        end = min(end, frame(o + avail / speed)) if avail > 0 else end
        if end > o:
            pieces.append([s, s + (end - o) * speed, speed])
        return [[round(a, 3), round(b, 3), round(sp, 4)] for a, b, sp in pieces], kill_at, end
    if end_at is not None and s < end_at <= c["duration"]:
        span = end_at - s
        h = nearest_hit(hits, o + span, o + span / st["speed_hi"], o + span / 0.8)
        end = frame(h if h is not None else o + span)
        if end > o:
            pieces.append([s, end_at, span / (end - o)])
            return [[round(a, 3), round(b, 3), round(sp, 4)] for a, b, sp in pieces], kill_at, end
    h = nearest_hit(hits, o + st["tail"], o + min(st["tail"] * 0.7, avail), o + min(st["tail"] * 2.2, avail))
    end = frame(h if h is not None else o + min(st["tail"], avail))
    if end - t < st["min_len"]:
        end = frame(min(t + st["min_len"], o + avail))
    if end > o:
        pieces.append([s, s + (end - o), 1.0])
    return [[round(a, 3), round(b, 3), round(sp, 4)] for a, b, sp in pieces], kill_at, end


def cmd_plan(a):
    scan = json.load(open(a.scan))
    st = dict(STYLES[a.style])
    for k in ("lead", "tail", "min_len", "merge_gap"):
        if getattr(a, k) is not None:
            st[k] = getattr(a, k)
    if a.speed_max is not None:
        st["speed_hi"] = a.speed_max
    sfx_on = st["sfx"] if a.sfx is None else a.sfx == "on"
    # chill songs get no elim sounds (an explicit --sfx on|off still wins)
    energy = song_energy(a.song, a.song_start)
    mood = a.mood if a.mood != "auto" else ("hype" if energy >= ENERGY_HYPE else "chill")
    if a.sfx is None and mood == "chill":
        sfx_on = False
    hits, song_len = song_hits(a.song, a.song_start, st["onset_pct"])
    limit = min(a.max_length, song_len)

    # one segment per "moment": kills from one clip within merge_gap of each other stay one shot.
    # A cut inside one clip must also skip at least 2s of footage (after the previous kill's tail
    # and before the next kill's lead-in), or it's a pointless jump cut, so play it straight.
    gap = max(st["merge_gap"], st["lead"] + st["tail"] + 2.0)
    # --join "ClipNamePart@Kill": play straight (fast-forwarded) into this kill from the one
    # before it instead of cutting (one-off)
    joins = []
    for o in a.join or []:
        name, kill = o.split("@", 1)
        joins.append((name.lower(), float(kill)))
    skips = []
    for o in a.skip_kill or []:
        name, kill = o.split("@", 1)
        skips.append((name.lower(), float(kill)))
    # default: a kill the kill feed flags as maybe not your final blow is left
    # out unless its badge reads 100 damage. Unread damage = keep it, but it's still listed as a hint.
    # Exception: a flagged kill INSIDE a multi-kill streak (3+ kills, each within
    # STREAK_GAP of the next) stays, or the streak loses its quad/quint. The streak's first kill only
    # counts as inside when the next comes within STREAK_LEAD (same fight); a weak kill that opens a
    # streak seconds early (2.5s+) just drags the lead-in.
    auto_skipped = []
    if not a.keep_flagged:
        for c in scan["clips"]:
            base = os.path.basename(c["file"]).lower()
            ks = c["kills"]
            streaks, cur = [], []
            for k in ks:
                if cur and k - cur[-1] > STREAK_GAP:
                    streaks.append(cur)
                    cur = []
                cur.append(k)
            if cur:
                streaks.append(cur)
            inside = set()
            for s in streaks:
                if len(s) >= 3:
                    inside |= set(s[1:])
                    if s[1] - s[0] <= STREAK_LEAD:
                        inside.add(s[0])
            for k, fbv, d in zip(ks, c.get("final_blow") or [], c.get("damage") or []):
                if fbv is False and d is not None and d < 100 and k not in inside:
                    skips.append((base, k))
                    auto_skipped.append(f"{os.path.basename(c['file'])}@{k} ({d})")
    moments, pre_roll = [], {}  # (clip, kill times); (clip id, first kill) -> ult start
    stack_end = {}  # (clip id, group's first kill) -> its last badge, for simultaneous kills
    for c in scan["clips"]:
        base = os.path.basename(c["file"]).lower()
        ults = c.get("ults") or []
        marks = c["kills"] or ([c["climax"]] if c.get("climax") is not None else [])
        # --skip-kill "ClipNamePart@Kill": leave one kill out; its moment ends before it (one-off)
        marks = [k for k in marks if not any(n in base and abs(k - sk) < 0.05 for n, sk in skips)]
        # badges for kills at (nearly) the same moment come in staggered ~0.5s apart: that's one
        # hit, so one elim sound and one beat (the first badge)
        stacked = []
        for k in marks:
            if stacked and k - prev <= a.stack_gap:
                prev = k
                stack_end[(id(c), stacked[-1])] = k
                continue
            stacked.append(k)
            prev = k
        group = []
        for k in stacked:
            # an ult between two kills is never cut: the gap plays (fast-forwarded) instead
            keep = any(group[-1] < u < k and k - u <= ULT_WINDOW for u in ults) if group else False
            keep = keep or any(n in base and abs(k - jk) < 0.05 for n, jk in joins)
            if group and k - group[-1] > gap and not keep:
                moments.append((c, group))
                group = []
            group.append(k)
        if group:
            moments.append((c, group))
        # an ult shortly before a moment: start the moment at the ult (fast-forwarded to the kill)
        for mc, ks in moments:
            if mc is not c:
                continue
            prev_k = max((k for k in stacked if k < ks[0]), default=-1)
            u = [u for u in ults if prev_k < u < ks[0] - st["lead"] and ks[0] - u <= ULT_WINDOW]
            if u:
                pre_roll[(id(c), ks[0])] = round(max(0.0, u[-1] - 0.3), 3)
    # --skip-moment "ClipNamePart@FirstKill": leave one moment out of this dump (one-off)
    for o in a.skip_moment or []:
        name, kill = o.split("@", 1)
        name, kill = name.lower(), float(kill)
        moments = [m for m in moments
                   if not (name in os.path.basename(m[0]["file"]).lower() and abs(m[1][0] - kill) < 0.05)]
    # --clip-order "A,B,C": one-off running order of source clips (name parts); a clip's moments
    # stay together in their own order, clips not listed keep their place after the listed ones
    if a.clip_order:
        names = [n.strip().lower() for n in a.clip_order.split(",")]
        def rank(m):
            base = os.path.basename(m[0]["file"]).lower()
            return next((i for i, n in enumerate(names) if n in base), len(names))
        moments = sorted(moments, key=rank)  # stable: keeps moment order within a clip
    if a.order == "kills":  # best moment last
        moments.sort(key=lambda m: len(m[1]) if m[0]["kills"] else 0)

    # never open on a kill the kill feed flags as maybe not your final blow (a weak tag is a bad hook):
    # move the first clip that opens on an unflagged kill (all its moments) to the front.
    # With a user --clip-order, only warn.
    def opens_flagged(m):
        return dict(zip(m[0]["kills"], m[0].get("final_blow") or [])).get(m[1][0]) is False
    opener_note = None
    if moments and opens_flagged(moments[0]):
        if a.clip_order:
            opener_note = os.path.basename(moments[0][0]["file"])
        else:
            first_ok = next((m for m in moments if m[0]["kills"] and not opens_flagged(m)), None)
            if first_ok:
                cb = first_ok[0]
                moments = [m for m in moments if m[0] is cb] + [m for m in moments if m[0] is not cb]

    # ult bridge: A = a clip's last moment with an ult press within BRIDGE_MAX s after its last badge
    # (and before any other kill in the clip, so the extended tail shows no kill that was left out);
    # B = a clip's first moment that opens on an ult (pre_roll).
    bridge_a, bridge_b = {}, {}   # (id(c), first kill) -> source time A ends / B starts
    if a.ult_bridge:
        for c in scan["clips"]:
            mine = [m for m in moments if m[0] is c]
            if not mine:
                continue
            ks = mine[-1][1]
            endk = stack_end.get((id(c), ks[-1]), ks[-1])
            nxt = min((k for k in c["kills"] if k > endk + 0.05), default=1e9)
            u = [u for u in c.get("ults") or [] if endk < u <= endk + BRIDGE_MAX and u + BRIDGE_A_PAST < nxt - 0.1]
            if u:
                bridge_a[(id(c), ks[0])] = round(u[0] + BRIDGE_A_PAST, 3)
            fk = mine[0][1][0]
            if (id(c), fk) in pre_roll:
                bridge_b[(id(c), fk)] = round(pre_roll[(id(c), fk)] + 0.3 + BRIDGE_B_PAST, 3)

        def key(m):
            return (id(m[0]), m[1][0])
        # without a user --clip-order, move an ult-opening clip (all its moments) right after an
        # ult-ready clip of the same tier; with one, only pairs that are already adjacent bridge
        if not a.clip_order:
            used = set()
            for ma in list(moments):
                if key(ma) not in bridge_a or id(ma[0]) in used:
                    continue
                cand = [mb for mb in moments if key(mb) in bridge_b and mb[0] is not ma[0]
                        and id(mb[0]) not in used and tier_rank(mb[0]) == tier_rank(ma[0])]
                if not cand:
                    continue
                cb = cand[0][0]
                block = [m for m in moments if m[0] is cb]
                rest = [m for m in moments if m[0] is not cb]
                i = rest.index(ma) + 1
                moments = rest[:i] + block + rest[i:]
                used |= {id(ma[0]), id(cb)}

    hold = (a.cta_seconds + 0.3) if a.cta != "none" else None

    # one-off exceptions for a single dump (the general rules stay as they are):
    # --lead-override "ClipNamePart@FirstKill=Seconds" gives that one moment exactly that much setup
    overrides = []
    for o in a.lead_override or []:
        name, rest = o.split("@", 1)
        kill, lead = rest.split("=", 1)
        overrides.append((name.lower(), float(kill), float(lead)))

    # --crop-override "ClipNamePart=x,y,w,h": a different source crop for one clip, e.g. to cut a
    # facecam out (crop to the gameplay area only). Must be 9:16-ish; it's scaled to 1080x1920.
    crops = []
    for o in a.crop_override or []:
        name, box = o.split("=", 1)
        crops.append((name.lower(), [int(v) for v in box.split(",")]))
    for c in scan["clips"]:
        for name, box in crops:
            if name in os.path.basename(c["file"]).lower():
                c["crop"] = box

    # --mute-kill "ClipNamePart@KillTime": no elim sound on that one kill (one-off)
    muted = []
    for o in a.mute_kill or []:
        name, kill = o.split("@", 1)
        muted.append((name.lower(), float(kill)))

    def sfx_for(c, ks, kill_at):
        base = os.path.basename(c["file"]).lower()
        # 1920x1080 clips: the kill feed hints whether a kill was the player's final blow. That's a
        # suggestion only (reported below); it mutes kills just with --final-blows-only.
        fb = dict(zip(c["kills"], c.get("final_blow") or []))
        return [round(x, 3) for x, k in zip(kill_at, ks)
                if not (a.final_blows_only and fb.get(k) is False)
                and not any(n in base and abs(k - mk) < 0.05 for n, mk in muted)]

    def moment_style(c, ks):
        for name, kill, lead in overrides:
            if name in os.path.basename(c["file"]).lower() and abs(ks[0] - kill) < 0.05:
                return dict(st, lead=lead, lead_exact=True)
        return st

    bridged = []

    def layout(moments):
        t, segs, starts = 0.0, [], []
        bridged.clear()
        for i, (c, ks) in enumerate(moments):
            pre, end_at = pre_roll.get((id(c), ks[0])), None
            nb = moments[i + 1] if i + 1 < len(moments) else None
            if nb is not None and (id(c), ks[0]) in bridge_a and (id(nb[0]), nb[1][0]) in bridge_b:
                end_at = bridge_a[(id(c), ks[0])]
            pv = moments[i - 1] if i > 0 else None
            if pv is not None and (id(c), ks[0]) in bridge_b and (id(pv[0]), pv[1][0]) in bridge_a:
                pre = bridge_b[(id(c), ks[0])]
                pair = (pv[0], c)
            else:
                pair = None
            pieces, kill_at, end = plan_moment(c, ks, t, hits, moment_style(c, ks), pre=pre,
                                               last=stack_end.get((id(c), ks[-1])), end_at=end_at)
            if end > limit:
                break
            last_pre = pre
            if pair:
                bridged.append(pair)
            seg = {"file": c["file"], "crop": c["crop"], "at": round(t, 3), "pieces": pieces, "sfx": []}
            if sfx_on and c["kills"]:
                seg["sfx"] = sfx_for(c, ks, kill_at)
            segs.append(seg)
            starts.append((c, ks, t))
            t = end
        if segs and hold:
            # last clip runs on after its final kill so the end-screen CTA never covers the kill
            c, ks, t0 = starts[-1]
            pieces, kill_at, t = plan_moment(c, ks, t0, hits, moment_style(c, ks), hold=hold,
                                             pre=last_pre,
                                             last=stack_end.get((id(c), ks[-1])))
            segs[-1]["pieces"] = pieces
            if sfx_on and c["kills"]:
                segs[-1]["sfx"] = sfx_for(c, ks, kill_at)
        return segs, t

    segs, t = layout(moments)

    # HARD CAP: a video over 59s gets flagged on TikTok, so never plan one. Too long -> drop the
    # weakest moments and re-plan (cuts stay on beats): uncategorized clips first, then solid, then
    # good (vod-clipper names them 1-insane_ / 2-good_ / 3-solid_ / 4-uncategorized_; insane is
    # protected), then fewest
    # kills, preferring clips that keep another moment in the dump, later moments first on ties.
    def weak_key(i):
        c, ks = moments[i]
        others = sum(1 for m in moments if m[0] is c) > 1
        return (-tier_rank(c), len(ks) if c["kills"] else 0, not others, -i)

    forced = []
    while t > HARD_MAX and len(moments) > 1:
        i = min(range(len(moments)), key=weak_key)
        forced.append(moments.pop(i))
        segs, t = layout(moments)

    plan = {"song": os.path.abspath(a.song), "song_start": a.song_start, "length": round(t, 3),
            "style": a.style, "mood": mood, "energy": energy, "sfx_file": os.path.abspath(a.sfx_file), "sfx_volume": a.sfx_volume,
            "sfx_stretch": a.sfx_stretch, "fade_in": a.fade_in, "fade_out": a.fade_out,
            "cta": None if a.cta == "none" else os.path.abspath(a.cta), "cta_seconds": a.cta_seconds,
            "music_volume": a.music_volume, "game_volume": a.game_volume, "segments": segs}
    json.dump(plan, open(a.out, "w"), indent=2)
    print(f"{'at':>6} {'len':>5}  clip  (in-out)  speeds  sfx")
    for i, s in enumerate(segs):
        nxt = segs[i + 1]["at"] if i + 1 < len(segs) else t
        ps = s["pieces"]
        speeds = "/".join(f"{p[2]:.2f}" for p in ps)
        print(f"{s['at']:6.2f} {nxt - s['at']:5.2f}  {os.path.basename(s['file'])[:40]} "
              f"({ps[0][0]:.2f}-{ps[-1][1]:.2f})  {speeds}  {s['sfx'] or ''}")
    for c, ks in forced:
        print(f"dropped (59s cap, weakest): {os.path.basename(c['file'])[:40]} kills {ks}")
    if auto_skipped:
        print("auto-skipped (kill feed: maybe not your final blow, under 100 damage; --keep-flagged "
              "to keep): " + ", ".join(auto_skipped))
    if opener_note:
        print(f"NOTE: your --clip-order opens on a kill flagged as maybe not your final blow ({opener_note})")
    for ca, cb in bridged:
        print(f"ult bridge: {os.path.basename(ca['file'])[:40]} (ult ready at the cut) -> "
              f"{os.path.basename(cb['file'])[:40]} (opens mid-ult)")
    print(f"\nwrote {a.out}: {len(segs)} cuts, {t:.1f}s, style={a.style}, sfx={'on' if sfx_on else 'off'}")
    guess = "hype" if energy >= ENERGY_HYPE else "chill"
    src = "audio" if a.mood == "auto" else "--mood"
    print(f"mood: {mood} ({src}; audio energy {energy:.1f}, reads {guess}, hype >= {ENERGY_HYPE})"
          + (" -> no elim sounds" if mood == "chill" and not sfx_on else ""))
    if a.mood == "auto":
        print("NOTE: mood came from the audio alone, which reads rap as chill. Pass --mood hype|chill "
              "from the song's genre.")
    elif a.mood != guess:
        print(f"NOTE: --mood {a.mood} disagrees with the audio ({guess}); fine for rap, otherwise double-check.")
    if forced:
        print("NOTE: moments were cut to stay under 59s - tell the user which, so they can swap one back.")
    used = {s["file"] for s in segs}
    hints = [f"{os.path.basename(c['file'])}@{k}" for c, ks in moments if c["file"] in used
             for k, v in zip(c["kills"], c.get("final_blow") or []) if v is False and k in ks]
    if hints:
        print(("muted (--final-blows-only): " if a.final_blows_only else
               "SUGGEST (kill feed, just a hint): these kills may not be your final blows - ask the "
               "user whether to mute any (--mute-kill CLIP@KILL): ") + ", ".join(hints))


# ---------------------------------------------------------------- render

def make_elim_hit(sfx, tmp, stretch=1.0):
    """Prep the elim sound: cut the silence before its attack (otherwise it lands late), stretch
    it longer (pitch unchanged) and normalize it to -1 dB peak."""
    trimmed = os.path.join(tmp, "elim_trim.wav")
    tempo = f",atempo={1 / stretch:.4f}" if stretch != 1.0 else ""
    run([FFMPEG, "-v", "error", "-y", "-i", sfx, "-af",
         f"silenceremove=start_periods=1:start_threshold=-45dB,aresample=44100{tempo}", "-ac", "2", trimmed])
    r = subprocess.run([FFMPEG, "-hide_banner", "-i", trimmed, "-af", "volumedetect", "-f", "null", "-"],
                       capture_output=True, text=True)
    peak = float(next((l.split("max_volume:")[1].split("dB")[0] for l in r.stderr.splitlines()
                       if "max_volume:" in l), "0"))
    out = os.path.join(tmp, "elim_hit.wav")
    run([FFMPEG, "-v", "error", "-y", "-i", trimmed, "-af", f"volume={-1.0 - peak}dB", out])
    return out


def cmd_render(a):
    p = json.load(open(a.plan))
    real = sum(sum((b - i) / sp for i, b, sp in s["pieces"]) for s in p["segments"])
    if max(p["length"], real) > HARD_MAX + 0.01:
        sys.exit(f"refusing to render: {max(p['length'], real):.2f}s is over the {HARD_MAX:.0f}s cap "
                 "(TikTok flags longer videos). Re-plan, or drop a segment from the plan.")
    tmp = tempfile.mkdtemp(prefix="clipdump_")
    parts = []
    cam = [int(v) for v in a.facecam.split(",")] if a.facecam else None
    for i, s in enumerate(p["segments"]):
        x, y, cw, ch = s["crop"]
        if cam:
            # --facecam X,Y,W,H: the streamer-cam box fills the top --cam-height px of the frame; below it a
            # wider gameplay crop, same source height and crosshair centre as the normal 9:16 crop.
            cx, cy, cwid, chgt = cam
            H, gh = a.cam_height, OUT_H - a.cam_height
            if cwid / chgt > OUT_W / H:   # cam box wider than its slot: trim the sides
                w2 = int(chgt * OUT_W / H) // 2 * 2
                camc = f"crop={w2}:{chgt}:{cx + (cwid - w2) // 2}:{cy}"
            else:                         # taller than its slot: trim top and bottom
                h2 = int(cwid * H / OUT_W) // 2 * 2
                camc = f"crop={cwid}:{h2}:{cx}:{cy + (chgt - h2) // 2}"
            src_w = probe(s["file"])[1]
            gw = min(int(ch * OUT_W / gh) // 2 * 2, src_w)
            gx = min(max(0, x + cw // 2 - gw // 2), src_w - gw)
            layout = (f"split[c0][g0];[c0]{camc},scale={OUT_W}:{H}:flags=lanczos,setsar=1[c1];"
                      f"[g0]crop={gw}:{ch}:{gx}:{y},scale={OUT_W}:{gh}:flags=lanczos,setsar=1[g1];[c1][g1]vstack")
        for j, (src_in, src_out, speed) in enumerate(s["pieces"]):
            part = os.path.join(tmp, f"{i:03d}_{j:02d}.mp4")
            out_len = (src_out - src_in) / speed
            if cam:
                vf = f"{layout},setpts=(PTS-STARTPTS)/{speed},fps={OUT_FPS},setsar=1"
            else:
                vf = f"crop={cw}:{ch}:{x}:{y},scale={OUT_W}:{OUT_H}:force_original_aspect_ratio=increase:flags=lanczos," \
                     f"crop={OUT_W}:{OUT_H},setpts=(PTS-STARTPTS)/{speed},fps={OUT_FPS},setsar=1"
            cmd = [FFMPEG, "-v", "error", "-y", "-ss", str(src_in), "-t", str(src_out - src_in + 0.1),
                   "-i", s["file"], "-vf", vf, "-t", f"{out_len:.4f}",
                   *PIECE_CODEC]
            if p["game_volume"] > 0:
                cmd += ["-af", f"aresample=48000,atempo={speed},volume={p['game_volume']}",
                        "-ac", "2", "-c:a", "aac"]
            else:
                cmd += ["-an"]
            run(cmd + [part])
            parts.append(part)
        print(f"  cut {i + 1}/{len(p['segments'])}")

    lst = os.path.join(tmp, "list.txt")
    with open(lst, "w") as f:
        f.writelines(f"file '{q.replace(os.sep, '/')}'\n" for q in parts)
    video = os.path.join(tmp, "video.mp4")
    run([FFMPEG, "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", video])

    L = p["length"]
    sfx_times = [t for s in p["segments"] for t in s["sfx"]]
    sfx_file = make_elim_hit(p["sfx_file"], tmp, p.get("sfx_stretch", 1.0)) if sfx_times else None
    inputs = ["-i", video, "-ss", str(p["song_start"]), "-i", p["song"]]
    # music swells in at the start and out at the end so it never blasts in. Quadratic curve: a
    # steady, progressive rise (exp stays near-silent for ~1s then jumps, linear jumps up too fast)
    fi, fo = min(p.get("fade_in", 1.5), L / 3), min(p.get("fade_out", 1.5), L / 3)
    fc = [f"[1:a]atrim=0:{L},afade=t=in:st=0:d={fi}:curve=qua,"
          f"afade=t=out:st={max(0, L - fo)}:d={fo}:curve=qua,volume={p['music_volume']}[m]"]
    mix = []
    for j, t in enumerate(sfx_times):
        inputs += ["-i", sfx_file]
        ms = int(t * 1000)
        fc.append(f"[{j + 2}:a]aresample=44100,aformat=channel_layouts=stereo,"
                  f"volume={p['sfx_volume']},adelay={ms}|{ms},apad[s{j}]")
    if sfx_times:
        # all elim hits on one bus
        n = len(sfx_times)
        fc.append("".join(f"[s{j}]" for j in range(n)) + f"amix=inputs={n}:normalize=0:duration=longest,"
                  f"atrim=0:{L}[sx]")
        fc.append("[m]aresample=44100,aformat=channel_layouts=stereo[m2]")
        mix = ["[m2]", "[sx]"]
    else:
        mix = ["[m]"]
    if p["game_volume"] > 0:
        mix.append("[0:a]")
    if len(mix) == 1:
        fc.append(f"{mix[0]}anull[a]")
    else:  # limiter: the elim hits are meant to punch like a drum, not clip
        fc.append("".join(mix) + f"amix=inputs={len(mix)}:normalize=0:duration=first,"
                  "alimiter=limit=0.85:attack=2:release=60:level=0[a]")  # ~1.4 dB headroom for AAC overshoot
    # pieces are lossless, so the video is always encoded exactly once, here
    vmap, vcodec = ["-map", "0:v"], FINAL_CODEC
    cta = p.get("cta")
    if cta and os.path.exists(cta):
        # end screen: over the last cta_seconds the frame dims a little and the CTA fades in while
        # sliding up into place (0.3s), then holds to the end. The planner already keeps the last
        # clip running long enough that this starts after the final kill.
        cs = min(p.get("cta_seconds", 1.0), L)
        st = max(0.0, L - cs)
        ci = inputs.count("-i")  # index of the CTA input
        inputs += ["-loop", "1", "-framerate", str(OUT_FPS), "-t", f"{L:.3f}", "-i", cta]
        fc.append(f"color=c=black:s={OUT_W}x{OUT_H}:r={OUT_FPS}:d={L:.3f},format=rgba,"
                  f"colorchannelmixer=aa=0.35,fade=t=in:st={st:.3f}:d=0.3:alpha=1[dim]")
        fc.append(f"[{ci}:v]format=rgba,scale={int(OUT_W * 0.72)}:-1,"
                  f"fade=t=in:st={st:.3f}:d=0.3:alpha=1[cta]")
        fc.append("[0:v][dim]overlay=0:0[v1]")
        fc.append(f"[v1][cta]overlay=x=(W-w)/2:y='(H-h)/2+90*max(0,1-(t-{st:.3f})/0.3)',"
                  "format=yuv420p[v]")
        vmap = ["-map", "[v]"]
    run([FFMPEG, "-v", "error", "-y", *inputs, "-filter_complex", ";".join(fc), *vmap, "-map", "[a]",
         *vcodec, "-c:a", "aac", "-b:a", "192k", "-t", str(L), "-movflags", "+faststart", a.out])
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"rendered {a.out}  ({L:.1f}s, {len(p['segments'])} cuts, {len(sfx_times)} elim sfx)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("scan")
    s.add_argument("--clips", required=True)
    s.add_argument("--out", default="scan.json")
    s.add_argument("--player",
                   help="your in-game name; enables the kill-feed check (your name on the left of a "
                        "kill feed entry = your final blow). Without it, no kill is flagged.")

    p = sub.add_parser("plan")
    p.add_argument("--scan", default="scan.json")
    p.add_argument("--song", required=True)
    p.add_argument("--song-start", type=float, default=0.0, help="seconds into the song to begin (e.g. the drop)")
    p.add_argument("--style", choices=STYLES, default="normal")
    p.add_argument("--order", choices=["name", "kills"], default="name")
    p.add_argument("--max-length", type=float, default=90.0,
                   help="stop adding clips past this (or the song's end); the 59s cap still applies")
    p.add_argument("--final-blows-only", action="store_true",
                   help="mute kills the kill feed says weren't your final blow (off: it's only a hint)")
    p.add_argument("--keep-flagged", action="store_true",
                   help="keep kills the kill feed flags as maybe not your final blow even under 100 "
                        "damage (default: they're left out)")
    p.add_argument("--mute-kill", action="append", metavar="CLIP@KILL",
                   help="one-off: no elim sound on one kill, e.g. insane_01h41m22s@27.93")
    p.add_argument("--clip-order", metavar="CLIP,CLIP,...",
                   help="one-off: running order of the source clips, by name part")
    p.add_argument("--skip-moment", action="append", metavar="CLIP@KILL",
                   help="one-off: leave one moment out, e.g. solid_00h19m29s@15.53")
    p.add_argument("--skip-kill", action="append", metavar="CLIP@KILL",
                   help="one-off: leave one kill out (its moment ends before it), e.g. insane_4@11.6")
    p.add_argument("--join", action="append", metavar="CLIP@KILL",
                   help="one-off: play straight (fast-forwarded) into this kill from the previous "
                        "kill in the clip instead of cutting, e.g. insane_2@17.07")
    p.add_argument("--no-ult-bridge", dest="ult_bridge", action="store_false",
                   help="don't pair a clip that ends with the ult ready with one that opens mid-ult")
    p.add_argument("--stack-gap", type=float, default=0.65,
                   help="kills closer than this (badges staggered in) get one elim sound")
    p.add_argument("--crop-override", action="append", metavar="CLIP=X,Y,W,H",
                   help="one-off: crop one clip differently, e.g. good_02=153,545,612,1086")
    p.add_argument("--lead-override", action="append", metavar="CLIP@KILL=SECONDS",
                   help="one-off: give one moment exactly this much setup, e.g. insane_01h41m22s@27.93=2.5")
    p.add_argument("--merge-gap", type=float,
                   help="kills from one clip closer than this stay one continuous shot")
    p.add_argument("--speed-max", type=float, help="fastest speed-up allowed between kills")
    p.add_argument("--lead", type=float, help="seconds shown before the first kill")
    p.add_argument("--tail", type=float, help="seconds kept after the last kill")
    p.add_argument("--min-len", type=float)
    p.add_argument("--mood", choices=["auto", "hype", "chill"], default="auto",
                   help="song mood: chill = no elim sounds. auto guesses from the audio (reads rap as chill)")
    p.add_argument("--sfx", choices=["on", "off"], help="force elim sounds on/off (overrides --mood)")
    p.add_argument("--sfx-file", default=DEFAULT_SFX)
    # 0.7: at 1.0 the elim sat too loud over the music and its peaks hit the limiter
    p.add_argument("--sfx-volume", type=float, default=0.7, help="elim level (sound is pre-normalized)")
    p.add_argument("--sfx-stretch", type=float, default=1.4,
                   help="make the elim sound this many times longer, pitch unchanged")
    p.add_argument("--music-volume", type=float, default=0.6)
    p.add_argument("--cta", default="none",
                   help="end-screen image (transparent PNG) shown over the last second, or 'none' "
                        "(default). A sample layout is in assets/cta-example.png.")
    p.add_argument("--cta-seconds", type=float, default=1.0, help="how long the CTA is on screen")
    p.add_argument("--fade-in", type=float, default=1.5, help="music fade-in at the start (s)")
    p.add_argument("--fade-out", type=float, default=1.5, help="music fade-out at the end (s)")
    p.add_argument("--game-volume", type=float, default=0.0)
    p.add_argument("--out", default="plan.json")

    r = sub.add_parser("render")
    r.add_argument("--plan", default="plan.json")
    r.add_argument("--out", default="clipdump.mp4")
    r.add_argument("--facecam", metavar="X,Y,W,H",
                   help="facecam layout: this source box (the streamer cam) goes across the top, wider "
                        "gameplay below, e.g. 2,281,462,344 for a 464x348 cam at the top-left of a 1080p stream")
    r.add_argument("--cam-height", type=int, default=640, help="height of the cam strip (px of 1920)")

    ly = sub.add_parser("lyrics")
    ly.add_argument("--song", required=True)
    ly.add_argument("--model", default="large-v3-turbo")
    ly.add_argument("--out", help="also save the lines as JSON")

    a = ap.parse_args()
    {"scan": cmd_scan, "plan": cmd_plan, "render": cmd_render, "lyrics": cmd_lyrics}[a.cmd](a)


if __name__ == "__main__":
    main()
