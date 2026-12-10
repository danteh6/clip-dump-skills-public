# Clip dump skills

Two [Claude Code](https://claude.com/claude-code) skills that turn **Overwatch 2** stream footage into
vertical (9:16) TikTok / Instagram Reels **clip dumps**: short highlight montages cut to music, with
cuts and kills on the beat, an elimination sound on every kill, and an optional end screen.

| Skill | What it does |
|---|---|
| [`vod-clipper`](vod-clipper/SKILL.md) | Finds every clip you call out loud in a long VOD ("insane clip" / "good clip" / "solid clip" by default) with Whisper speech-to-text, and cuts the 30s before each call into a labelled folder. Calls with no kill before them are set aside. |
| [`clip-dump`](clip-dump/SKILL.md) | Turns a folder of clips + a song into a finished 1080x1920 clip dump: kills found automatically, cuts and kills on the beat, elim sounds, music fades, optional facecam layout and end screen, never over 59s. |

## How it works end to end

1. **Clip the VOD** (`vod-clipper`): Whisper transcribes the stream on the GPU (a 4–5h VOD took 4–6
   minutes on an RTX 5070). Every call becomes a clip named by tier, `1-insane_…`, `2-good_…`,
   `3-solid_…`; a bare "clip" is saved as `4-uncategorized_…`. Your words are configurable
   (`--labels`). A call only becomes a clip if a kill badge shows up before it.
2. **Pick a song.** Claude asks which song to use, or finds the start itself from the **lyrics**
   (`clipdump.py lyrics`), so the dump opens on words, not an instrumental intro. Rap songs get half
   hook, half verse.
3. **Make the dump** (`clip-dump`):
   - **Scan**: finds kills by the skull-and-crossbones elim badge (assist badges and destroyed
     turrets / Pig Pens ignored), reads each badge's damage number, the **kill feed** (was it your
     final blow?) and the **ult meter** (ult usage is kept, fast-forwarded instead of cut).
     Simultaneous kills get one elim sound.
   - **Plan**: best tier first. Each clip starts a little before its kill; cuts and kills land on the
     song's beats; dead time fast-forwards up to 1.8x. Kills that weren't your final blow and did under
     100 damage are left out, unless they're part of a multi-kill streak. Over 59s, the lowest tier is
     dropped first.
   - **Render**: 1080x1920 30fps H.264/AAC at CRF 10 / veryslow (one lossy encode). Music fades in and
     out; hype songs get an elim sound per kill, chill songs none. Optional facecam strip across the
     top and an end screen over the last second.

## Setup

```bash
# ffmpeg + Python 3.10+ (Windows example)
winget install Gyan.FFmpeg
winget install Python.Python.3.12

python -m pip install librosa opencv-python numpy soundfile rapidocr-onnxruntime faster-whisper
# NVIDIA GPU on Windows (for fast transcription):
python -m pip install nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*"
```

Copy the `clip-dump/` and `vod-clipper/` folders into `~/.claude/skills/`. Claude Code picks the skills
up automatically: ask it to "clip my VOD" or "make a clip dump from these clips". On first use it asks
for your in-game name, where your clips and songs live, and whether you want an end screen or facecam.

## Running the scripts by hand

```bash
# 1. clip a VOD (writes the clips + transcript.json, calls.json, clips.json)
python vod-clipper/scripts/vodclip.py all --vod "stream.mp4" --out-dir "clips_stream" --labels insane,good,solid

# 2. scan the clips for kills (--player = your in-game name, for the kill-feed check)
python clip-dump/scripts/clipdump.py scan --clips "clips_stream" --player YourName --out scan.json

# 3. find where the singing starts
python clip-dump/scripts/clipdump.py lyrics --song "song.mp3" --out lyrics.json

# 4. plan + render
python clip-dump/scripts/clipdump.py plan --scan scan.json --song "song.mp3" --song-start 23.4 --mood hype --style normal --out plan_normal.json
python clip-dump/scripts/clipdump.py render --plan plan_normal.json --out clipdump_NORMAL.mp4
```

One-off edits for a single dump: `--skip-kill`, `--skip-moment`, `--clip-order`, `--lead-override`,
`--join`, `--mute-kill`, `--crop-override`. See [`clip-dump/SKILL.md`](clip-dump/SKILL.md).

## Worked example: Danteh's setup

These skills were built for [Danteh](https://twitch.tv/danteh)'s Overwatch 2 streams. His settings, as an
example of what to swap for your own:

| Setting | His value |
|---|---|
| In-game name (`scan --player`) | `Danteh` |
| Clip calls (`--labels`) | `insane,good,solid` (the default) |
| End screen (`plan --cta`) | `clip-dump/assets/cta-example.png`: Twitch **danteh**, Instagram **dankteh** |
| Facecam (`render --facecam`) | `2,281,462,344`: a 464x348 cam at the top-left of a 1080p stream, 2px border |
| Preset | NORMAL, with the facecam version as the one he posts |

A full run from his VOD, filled to 58s with 9 clips from two VODs:

```bash
python clipdump.py plan --scan scan.json --song "Thnks fr th Mmrs.mp3" --song-start 23.39 --mood hype --sfx off \
  --clip-order "03h08m20s,01h41m22s,00h26m13s,03h11m46s,00h36m01s" --skip-kill "03h08m20s@29.87" \
  --cta ../assets/cta-example.png --out plan_normal.json
python clipdump.py render --plan plan_normal.json --facecam 2,281,462,344 --out clipdump_FACECAM.mp4
```

## Layout

```
clip-dump/
  SKILL.md                          rules + workflow Claude follows
  scripts/clipdump.py               scan / lyrics / plan / render
  assets/blizzard-elimination.mp3   elim sound (from Overwatch 2, see below)
  assets/ow-elim-skull.png          elim-badge skull template the detector matches (from Overwatch 2)
  assets/cta-example.png            sample end screen; make your own
vod-clipper/
  SKILL.md
  scripts/vodclip.py                transcribe / find / cut
```

## Limits

- Kill detection, the kill feed and the ult meter are Overwatch 2 specific. Other games need kill
  timestamps from you.
- vod-clipper only finds plays you **call out loud**. A play you didn't call has to be cut by hand.
- Bare "clip" calls are often conversation; Claude reads the words around each one and flags them.
- The damage OCR occasionally drops a trailing zero ("80" read as 8); flagged kills it skips are listed
  so you can check them.

## Credits

Overwatch 2, its elimination sound and its elimination-badge icon are © Blizzard Entertainment. The
sound and the small icon crop in `clip-dump/assets/` are included for detection and editing
convenience; this project isn't affiliated with or endorsed by Blizzard. If you'd rather not use them,
point `plan --sfx-file` at your own sound.
