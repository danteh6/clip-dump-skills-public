---
name: vod-clipper
description: Clip a long stream VOD by finding every time the streamer calls a clip out loud ("insane clip", "good clip", "solid clip" by default) with Whisper transcription, and cutting the 30s before each call into a labelled folder, then hand off to clip-dump to make a TikTok/Reels clip dump. Use whenever the user wants to clip a VOD or stream recording, find their clip calls, pull highlights out of a long recording, or "clip my stream", even if they don't mention Whisper.
---

# VOD clipper

Built for **Overwatch 2** streams. While streaming, the streamer calls clips out loud with a label
in front of the word "clip": by default **"insane clip"**, **"good clip"**, **"solid clip"**. This
skill finds those calls in a VOD and cuts each moment into its own clip, labelled by tier. The clips
then go to the **clip-dump** skill.

**First time with a new user, ask:**
- Which words they say before "clip", best tier first (`--labels`, default `insane,good,solid`).
- Their in-game name, for clip-dump's kill-feed check (`clipdump.py scan --player NAME`).

## Tiers = running order

Short-form feeds reward keeping viewers from the first second, so the **best tier goes first**,
then the next, and **uncategorized** (a bare "clip" with no label) goes last. With the default
labels, clips are named `1-insane_01h23m45s.mp4`, `2-good_…`, `3-solid_…`,
`4-uncategorized_…`, so clip-dump's normal file order already plays them in that order
(chronological within a tier). When a dump has to be trimmed to stay under 59s, clip-dump drops
the lowest tier first; the top tier is protected.

## Workflow

Script: `scripts/vodclip.py` (Python 3.10+, same setup as clip-dump, plus `pip install
faster-whisper` and, for an NVIDIA GPU on Windows, `nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*"`).
The first run downloads the `large-v3-turbo` Whisper model (~1.6 GB).

1. **Get the VOD.** A local file path from the user (an OBS recording, or a VOD they downloaded
   themselves). Don't download it yourself. If the recording has **separate audio tracks** (OBS
   multitrack), ask which one is the mic and pass `--track N`: mic-only audio means fewer missed
   calls and no false calls from teammates or videos. Default is track 0 (the mix).
2. **Clip it** (transcribe → find calls → cut), into a folder next to the VOD:
   `python vodclip.py all --vod "<vod>" --out-dir "<vod folder>/clips_<vod name>" [--labels insane,good,solid]`
   - Transcription on a recent NVIDIA GPU runs at roughly 1–2 minutes per hour of audio
     (a 4–5h VOD took 4–6 min on an RTX 5070). Run it in the background and tell the user.
     It falls back to CPU if the GPU fails, which is much slower.
   - Each clip = **30s before the call + 3s after** (`--before`, `--after`). Calls within 10s
     ("insane clip, insane clip") merge into one clip, and the best tier wins. Clips never overlap
     (a later clip starts where the previous one ended), so one kill can't end up in a dump twice.
   - **Elim check (every call, labelled or not):** "clip" also comes up in normal conversation, so
     a call only becomes a clip when an **elim badge appears before it**. After cutting, each clip
     is scanned with clip-dump's kill detector (skull-icon badges, destroyed utility like turrets
     ignored). It's kept only if a new badge pops up between 0.3s into the clip and 1s after the
     call. Otherwise it goes to `<out-dir>/no_elim/` (moved, not deleted) and is listed under
     `no_elim` in `clips.json`. `--no-elim-check` turns this off.
   - Output: the clips, `transcript.json`, `calls.json`, and `clips.json` (each clip's tier, call
     time, what was said around it, and its elim times in VOD time).
3. **Report** the list (time, tier, the words around the call) and anything flagged:
   - **A bare "clip" / "clip that"** (no label) is still saved, as **`<n>-uncategorized_…`**. It goes
     last in the dump and is the first thing cut when a dump runs over 59s. A labelled call within
     10s of it wins ("insane clip … clip it" = one insane clip). On real VODs, **most bare calls were
     conversation** ("it's gonna clip all that", "you gotta find a clip of it") that still passed the
     elim check because a kill happened somewhere in the 30s before. Read the words around each one
     and recommend leaving out the ones that are clearly talk. Whisper also catches bare calls less
     reliably than labelled ones, so mention that the labels are the dependable way to clip something.
   - **"<word> clip on <hero>"** ("I'll clip on the Tracer") is usually a labelled call Whisper misheard
     (e.g. "solid clip on the Tracer"). Suggest the likely tier.
   - **Calls with no elim before them** (in `no_elim/`): list each with the words around it. Most are
     "clip" said in passing. Some could be real highlights with no kill (a big save, an ult that blocked
     a team wipe), so ask whether any should go back in. To keep one, move it from `no_elim/` into the
     clips folder.
   - `ignored N call(s) in suspected transcription loops`: Whisper sometimes loops on a phrase. Calls
     in a burst of 3+ within ~10s are dropped. Spot-check those times in the transcript.
   - **Plays the streamer didn't call are invisible to this skill.** If they remember a play by its VOD
     time, cut it by hand at the same shape (30s before, 3s after, CRF 10) and name it with the tier they
     want, e.g. `1-insane_03h08m20s.mp4`. Check the transcript around that time first: there may be a
     call Whisper missed.
4. **Ask the user which song to use**, and where it should start if they have a preference.
5. **Make the dump with clip-dump** on the clips folder (its full workflow: scan → plan → render).
   Clips are cut from the VOD at CRF 10 / `slow` (visually lossless). VOD clips are usually 1920x1080,
   so clip-dump also reads the **kill feed** for final-blow hints (needs `--player`).

## Things learned while building it (don't undo)

- **No voice-activity filter (VAD)**: with game audio under the voice it threw away real calls at
  every threshold tried. Without it, every labelled call was found.
- **No initial prompt and no hotwords**: a prompt containing the call phrases made Whisper drop
  speech that matched it, and hotwords made it hallucinate "clip good clip good…" loops.
- Only the exact word "clip" counts. "clipped", "clips", "clipping" don't ("I clipped the wall"
  was correctly ignored in testing).
- Tested on a synthetic 1080p VOD (TTS calls over gameplay) and on three real 4–5h stream VODs.
  Labelled calls were found reliably; bare calls were mostly false; and one big uncalled play
  (a quintuple kill) was only found because the streamer remembered it.
