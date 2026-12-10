---
name: clip-dump
description: Build a "clip dump" — a fast vertical (9:16) IG Reels / TikTok montage of Overwatch 2 gameplay clips cut to music, with cuts landing on the song's hits and an elimination sound on every kill (hype songs only; chill songs get none). Use whenever the user wants a clip dump, montage, edit, highlight reel or reel from a folder of gameplay clips plus a song, even if they just say "make a dump from these clips" or "edit these to this song".
---

# Clip dump

A clip dump is a vertical reel of short gameplay clips with music over the whole thing. Each clip
starts a little before its climax (the kill) and cuts out right after it, so the reel never drags.
The kill detection is built for **Overwatch 2** (its elim badge, kill feed and ult meter); other
games need kill timestamps from the user.

## First run with a new user

Ask once, then remember the answers for later dumps:
1. **Where their materials live**: the clips folder, and a song library folder if they keep one.
2. **Their in-game name** (`scan --player NAME`), for the kill-feed final-blow check. Without it,
   no kill is flagged.
3. **An end screen** (optional): a transparent 1080x1920 PNG with their handles (`plan --cta FILE`).
   `assets/cta-example.png` shows the layout. Default is no end screen.
4. **Facecam** (optional): whether their stream clips have a cam overlay they want shown across
   the top (`render --facecam X,Y,W,H`, see below).

**Song library.** If the user keeps one, match a song they name loosely ("power", "high hopes") and
confirm when more than one file fits. Once a dump is handed over, move its song into a `Used/`
subfolder and repoint the plan JSONs at the new path, so the same song isn't suggested twice. When
suggesting songs, pick from the library, not `Used/`; if they name a used one, use it and say so.

## Deliverable: one NORMAL render

Render the **NORMAL** preset by default. Render ULTRAFAST or SLOW only on request, and FACECAM when
the user's clips have a cam they want shown (some users want only the FACECAM version).

| Preset | `--style` | Feel | Typical length (8 clips) |
|---|---|---|---|
| **NORMAL** (default) | `normal` | ~1.8s setup; dead time fast-forwards up to 1.8x but stops ~1.2s before the next kill, run-up at normal speed or slight slow-mo to hit the beat. | ~57s |
| ULTRAFAST | `ultrafast` | ~1s setup before each kill, ramps 0.8x–1.8x between kills so every kill hits a beat. | ~40s |
| SLOW | `slow` | NORMAL with ~3.3s setup, for clips that need more context. Fits fewer moments under 59s. | ≤59s |

Output name: `clipdump_<song>_NORMAL.mp4` (plan saved as `plan_normal.json`).

**Quality.** The render encodes the video exactly once: every piece is a lossless temp file (x264
`-qp 0`), and the final pass is x264 **CRF 10 / `veryslow`** / High profile, upscaled with Lanczos
(`PIECE_CODEC` / `FINAL_CODEC` in `clipdump.py`). Don't lower these to save time. A 57s dump is
~150–250 MB. vod-clipper cuts its clips at CRF 10 / `slow`, so the real quality limit is the
source: stream VODs are ~6 Mbps, and the 9:16 crop is upscaled 1.78x. For sharper dumps, record
locally at a high bitrate.

## Rules (learned from feedback on real dumps; they apply to every preset)

- **Kill-feed final blows (1920x1080 clips).** In a 16:9 clip the **kill feed is top right**: each
  entry reads `KILLER [icons] VICTIM`, and the player's name (`scan --player`) on the **left** of
  the entry that appears with a kill means it was their final blow. The scan checks this at every
  kill and stores `final_blow` (true / false / null) in `scan.json`. It also OCRs each kill badge's
  **damage number** into `damage` (null = unread).
  **Default: a flagged kill (`final_blow` false) is left out unless its badge reads 100 damage**,
  and **a dump never opens on a flagged kill**. A low-damage tag that a teammate finished reads as
  filler, and an elim sound on it "claims" a kill that isn't really the player's.
  **Exception: flagged kills inside a multi-kill streak stay**: 3+ kills, each within 4s of the next
  (`STREAK_GAP`), or a quad/quint gets cut down to a triple. The streak's first kill counts as inside
  only if the 2nd comes within 1.5s (`STREAK_LEAD`); a weak kill that opens a streak seconds early
  only drags the lead-in, so it still goes.
  The plan prints skipped kills as `auto-skipped (…)`: tell the user which. `--keep-flagged` keeps
  them all. Flagged 100-damage kills stay and print as `SUGGEST (kill feed, just a hint): …`; ask
  whether to mute any (`--mute-kill CLIP@KILL`). `--final-blows-only` mutes every flagged kill
  instead, only if asked. Without `--clip-order` the planner moves the first clip that opens on an
  unflagged kill to the front; with one, it prints a NOTE. Damage OCR can drop a trailing 0
  ("80" read as 8): spot-check any flagged kill it skips. Needs `pip install rapidocr-onnxruntime`.
- **Destroyed utility is NOT a kill.** Badges like "ELIMINATED XXXX'S TURRET", "… PIG PEN" or
  "… SENTRY TURRET" are deployables being destroyed, not players. They never get a moment or an elim
  sound, and never extend a clip: they ruin the pacing. The scan OCRs every skull badge and drops any
  that read "eliminated" / "turret" / "pig pen" (kept in `scan.json` as `utility_ignored`). Real kill
  badges show only the victim's name. When spot-checking the kill sheet, remove any long
  "ELIMINATED …" badge that slipped through from `kills` (and its `final_blow` / `damage` entries).
  Also drop the player's **own name on the kill cam** (their death) and kills at 0.0s (badges already
  on screen when the clip starts).
- **Ult usage gets shown, fast-forwarded, never cut.** When the ult meter (the circle with a number
  at the bottom centre) drops to 0, the player just used their ultimate, and that looks good in a
  dump when fast-forwarded. The scan reads the meter (OCR ~5x/s, 1920x1080 clips) and stores
  activation times as `ults`. An ult = the ready icon's blue ring, then a 0 confirmed by a second low
  reading; or, on blurry clips, ring gone ≥1s then ≤15% within 5s; ≥20s apart. Numbers never count
  as "charged" (a hack symbol over "81" once OCR'd as 0). The planner (1) never cuts between two kills
  when an ult falls between them (≤8s before the next kill, `ULT_WINDOW`), so the gap plays
  fast-forwarded, and (2) when an ult comes ≤8s before a moment's first kill, starts the moment 0.3s
  before the ult and fast-forwards (1.2x–1.8x) to the normal lead-in, kill still on a beat.
  Spot-check by tiling the meter crop (x 50%, y ~86%) around each `ults` time. The italic 0 OCRs as "D".
- **Ult bridge: enter the ult in one clip, land it in the next.** On by default (`--no-ult-bridge`
  turns it off). The planner pairs **A** = a clip whose last moment is followed by an ult press within
  3s (`BRIDGE_MAX`) of its last badge, with no other kill in between, and **B** = a clip whose first
  moment opens on an ult. A's tail runs on to 0.2s past its press (the jump / activation is seen),
  then the cut goes to B starting 0.3s past *its* press, so the viewer sees one ult: entered, then
  landed. Without `--clip-order`, B's clip moves right after A's (same tier only); with one, only
  adjacent pairs bridge. The plan prints `ult bridge: A -> B`. Spot-check the jump at the end of A
  and the landing at the start of B.
- **Simultaneous kills = one elim sound.** Kills at the same moment still show their badges one after
  another, ~0.5s apart. Two elim sounds half a second apart sound wrong, so kills within `--stack-gap`
  (0.65s; 0.6 split a triple whose third badge came 0.63s later) count as one hit, with one sound
  and one beat on the first badge. The shot still plays on to the group's last badge.
- **Never trim a lead-in** to shorten a clip; the presets set how much setup each kill gets.
- **Fast-forward is fine up to 1.8x.** 3x is too much. Never drop fast-forward entirely.
- **Kills in the same clip** stay one continuous shot when they're close (≤4.5s, 5s for SLOW) or when
  a cut would skip less than 2s of footage; a tiny skip inside one clip looks like an unnecessary
  transition. Otherwise cut. When the user asks to "fast-forward instead of cutting" a gap, use `--join`.
- **Chill songs get no elim sounds; hype songs get one on every kill.** An elim sound fits over a rock
  chorus but feels wrong over a soft song. Decide the mood **from the song's genre** and always pass
  it: `--mood hype` for rock / punk / pop-punk / metal / rap / hip-hop / trap / anime openings / EDM;
  `--mood chill` for bedroom pop / indie / acoustic / soft R&B / lo-fi / piano / ballads. Judge the part
  of the song the dump uses: a ballad that explodes into a loud chorus is hype there. Unknown song →
  `--mood auto` scores distortion + brightness (≥5.7 = hype); it **reads rap as chill**, so never trust
  it on rap. The plan prints a NOTE when `--mood` disagrees with the score. Tell the user which mood you
  picked. Some hype songs with dense production (horns, strings, a loud vocal on every beat) can sound
  better with no elim sounds: `--sfx off` overrides the mood for one dump.
- **Elim audio: keep it simple.** Settled mix: **song at 0.6** (`--music-volume`), **elim stretched
  1.4x** with pitch unchanged (`--sfx-stretch`), elim normalized then at `--sfx-volume 0.7` (at 1.0 it
  sat too loud and its peaks hit the limiter). Layered kicks and music ducking were tried and made it
  worse. To check an elim-volume change, render with the music muted; inside the full mix the song
  hides a few dB of change. The renderer trims the ~80ms of silence at the start of the elim sound so
  it lands on the beat. If the elim should be louder or quieter, change the two volumes; no effects.
- **End screen (optional, `--cta FILE`).** On screen for the **final 1 second**: the frame dims slightly
  and the image fades in while sliding up (0.3s), then holds. **It must never cover the final kill**:
  the planner holds the last clip ≥1.3s after its final kill (ending on a beat; slowed down to fill if
  the clip runs out), so the kill plays out before the end screen arrives. This time counts toward the
  59s cap.
- **Music fades in over the first 1.5s and out over the last 1.5s** (`--fade-in` / `--fade-out`) on a
  quadratic curve, so it builds up instead of blasting in (an exponential curve sat near-silent for ~1s
  then jumped). Elim sounds aren't faded.
- **No black screens or fades between clips.** Every cut is a straight cut on a beat.
- **Tried and removed (don't rebuild unless asked):** fade/cut-to-black drop transitions, cutting only on
  the song's standout hits, the drop/slam detectors behind them, rapid "swap bursts" of other clips on
  drum runs, damage-% priority on its own, kick layer + ducking under elims, random fades to black.
- **HARD LIMIT: a dump is never longer than 59 seconds**; longer videos get flagged on TikTok. For a
  single dump from a small set of clips, 30–45s is fine; **when there are more clips than one dump can
  hold, fill every dump to ~55–59s instead** (see "Big batches"). The planner enforces the cap: over 59s
  it drops the weakest moments (lowest tier first, fewest kills, from clips that still have another
  moment in the dump) and prints every drop. The renderer refuses any plan over 59s, hand-edited ones
  included. Never work around this. **Always tell the user what was dropped** so they can swap one back.
- **Running order.** Keep tiers in order (best first). Within that, what worked: open on a **fast, clear,
  explosive moment** (a kill within ~1.5s, ideally leading straight into more kills), not a slow
  walk-up or a dark corridor. On **hype** songs, front-load the big runs (1st–3rd) and space long runs
  (8s+) apart with short moments between them. On **chill** songs, building up to the biggest run as a
  finale worked well.
- **What tends to get cut** when the user reviews a dump: lone single kills sitting in front of a big run,
  low-damage follow-up kills that stretch a moment (e.g. an 8-damage tag 3.6s after the rest of the
  streak), and long walk-ups. Short, clean 100-damage singles (~2.3s each) are good fillers. If the user
  asks for more setup before a single kill, give the first kill of a moment +0.5–2s with
  `--lead-override`: the viewer should see who the target is before they die.

## Clips from vod-clipper (tiers)

Clips cut by the **vod-clipper** skill are named `<rank>-<tier>_<time>.mp4` (by default `1-insane_…`,
`2-good_…`, `3-solid_…`, and `4-uncategorized_…` for a bare "clip" call). Keep the default file order
(don't use `--order kills`): the best tier plays first, because the first seconds decide whether people
keep watching. The 59s cap drops the lowest tier first; the top tier is protected. They're usually
1920x1080, so the kill-feed rules apply.

Users can also hand-name clips. A useful convention: `insane (n)` / `good (n)` = those tiers, any other
name = the lowest labelled tier. A clip they mark as their best (e.g. "INSANE (BEST ONE)") opens a dump:
name it `1-insane_BEST` in the working copy (uppercase sorts before the other insane clips). A clip
marked "needs fast forward" wants its dead time fast-forwarded: `--join` the gap instead of cutting, and
for a lone kill after a long walk-up add a fake `ults` time in the scan so the planner ramps into it.

**Big batches (more clips than one dump holds) → fewer, fuller dumps.** Pack each dump to ~55–59s and
make as few dumps as the clips need, instead of spreading the clips thin over more songs:
1. Scan everything once. Then **fill one dump at a time**: give it its share of each tier (snake-drafted,
   so later dumps aren't all leftovers), plan it, and keep adding clips until the next one would push it
   past 59s. Size the clip set by the NORMAL plan.
2. Take the songs in the user's order, one per dump, only as many as needed. A song has to be long
   enough from its start point to cover ~59s.
3. If the last dump would come out short (under ~40s), spread its clips into the others, or ask whether
   to keep a short one. When later edits leave a dump short and new footage is coming, keep it as
   **incomplete** (separate folder, not mixed with finished dumps) and fill it when the clips arrive.
4. Don't let the 59s cap do the trimming: add one clip at a time and keep it only if the planner prints
   no "dropped" line.

## What you need from the user

1. A folder of gameplay clips (Medal / ShadowPlay / Twitch saves or vod-clipper output, any aspect
   ratio; 16:9 gets a centre 9:16 crop around the crosshair).
2. A song file. If they don't say where it should start, pick it yourself (see Scan below).

## Workflow

The script is at `scripts/clipdump.py` next to this file. Run it with Python 3.10+. It needs ffmpeg plus
`pip install librosa opencv-python numpy soundfile rapidocr-onnxruntime` (and `faster-whisper` for the
`lyrics` command). On Windows, if `python` opens the Microsoft Store stub, call the installed
`python.exe` by its full path.

**Folder layout.** Work next to the clips, never inside the clips folder or the skill folder. A layout
that works well (all under one materials folder the user picks):
- `Clips/`: source clips only. Never write into it.
- `Music/` (+ `Music/Used/`): the song library.
- `Finished dumps/`: only the current videos to post, plus `UPDATES.md`, a running log of what changed
  and every assumption made.
- `Old versions/<label>/`: superseded renders. Move them here, never delete.
- `Working files/`: tier-renamed clip copies (`tiered/`), scan / plan / lyrics JSON, and a run script
  per dump that re-plans and renders it, so any change is one command.
Plans store absolute paths, so after moving anything, rewrite the paths in the JSON and check that every
`song` and segment `file` exists.

1. **Scan** for kills (once per clip set):
   `python clipdump.py scan --clips "<clips folder>" --player <in-game name> --out scan.json`
   Detection finds the **skull-and-crossbones icon** on Overwatch 2's elim badge
   (`assets/ow-elim-skull.png`): "ASSIST" badges use a different icon and are ignored, and each badge is
   tracked by its name text so one kill counts once as badges stack and shift. The icon size is
   calibrated per clip, so facecam layouts work too. Clips with no kill fall back to their loudest moment.
   **Spot-check**: tile cropped frames at the kill times (crop ~y 30–85% of a 16:9 frame) and look at the
   badges and damage numbers; fix `scan.json` by hand if needed. For other games, ask for kill
   timestamps, or match the game's own elim sound in the clip audio as a fallback.
   **Pick `--song-start` from the lyrics, not loudness** (dumps that open on words do better, and
   loudness can't tell a vocal from a band hit). Run `python clipdump.py lyrics --song "<song>" --out
   lyrics.json` (faster-whisper, word timestamps): it prints every sung line with its start time. Pick the
   section (a chorus, or a pre-chorus that leads into it, or whatever the user asked for) and start on the
   strongest onset **1–2s before its first sung line**, so the 1.5s fade-in is done when the words start.
   If the user says when the lyrics start, use that. **Instrumental tracks** make Whisper hallucinate
   filler (repeated credit lines, "Thanks for watching"): treat those as no lyrics and fall back to
   energy: RMS in 5s windows, the strongest onset where it jumps into the loud part, and say it's
   energy-based.
   **Rap songs: half chorus, then half rap.** The hook *plus* the verse after it works better than a
   chorus alone. Pick `--song-start` so the dump opens on the hook and the switch into the verse lands
   around the **middle** of the dump (~28s into a ~57s NORMAL). If the hook is longer than half the dump,
   start partway into it on a strong hit. In the `lyrics` output the hook is the lines that repeat and the
   verse is the new lines after it. If you can't place the boundaries confidently, say which start you
   picked and why, and ask.
2. **Plan**:
   `python clipdump.py plan --scan scan.json --song "<song>" --song-start <s> --mood hype|chill --style normal [--cta end.png] --out plan_normal.json`
   Useful flags: `--order kills`, `--max-length`, `--lead/--tail/--min-len/--merge-gap/--speed-max` to
   override a preset, `--sfx on|off`, `--game-volume 0.25` (default 0: music only), `--keep-flagged`.
   The printed table shows each cut's speeds (e.g. `1.00/1.58/0.92/1.00` = lead-in, fast-forward, slow-mo
   run-up, tail). Show it briefly, with the `auto-skipped`, `dropped` and `SUGGEST` lines.
3. **Render**:
   `python clipdump.py render --plan plan_normal.json --out clipdump_<song>_NORMAL.mp4 [--facecam X,Y,W,H]`
   Output is 1080x1920, 30fps, H.264/AAC, ready to post. Rendering is slow (lossless pieces + veryslow
   final pass): run it in the background. **Never run two renders to the same output file at once**, and
   when you stop a render, make sure its script and its ffmpeg are both gone before starting another: an
   orphaned render writing the same file corrupts it. After rendering, decode the file once
   (`ffmpeg -v error -i out.mp4 -f null -`) and confirm there are no errors.
4. **Check before handing over**: tile frames at every `sfx` time (or each cut's end if sounds are off)
   and confirm the new badge is on screen when the sound hits. Also grab frames at the final kill, during
   the end-screen transition and at the last frame: the final kill must be visible with nothing over it.
   You can't hear the result; say so.
5. **Hand over the render(s)**, with what was dropped or auto-skipped.
6. **Move the song to `Music/Used/`** and repoint the plan JSONs (see Song library).

## One-off exceptions

When the user wants a change for one clip in one dump ("trim the first 2s of the clip at 16s"), **don't
change the general rules**; use a one-off flag. Clips are identified by any unique part of the file name;
kills by their time in `scan.json`. When the user says "the third clip" they mean source clips in running
order, often identified by a kill in it ("the one that ends with the X kill").

- `--lead-override "ClipNamePart@FirstKill=Seconds"`: that one moment gets exactly that much setup;
  everything after it is re-planned so cuts stay on beats. If the trim would cut off a kill, ask first.
- `--skip-kill "ClipNamePart@Kill"`: leave one kill out (the moment ends before it, or starts at the next kill).
- `--skip-moment "ClipNamePart@FirstKill"`: leave a whole moment out of this dump.
- `--clip-order "A,B,C,..."`: running order of the source clips; each clip's moments stay together.
- `--join "ClipNamePart@Kill"`: play straight from the previous kill in that clip into this one,
  fast-forwarding the gap, instead of cutting.
- `--mute-kill "ClipNamePart@KillTime"`: no elim sound for one kill (the footage stays).
- `--crop-override "ClipNamePart=x,y,w,h"`: crop one clip differently, e.g. to cut a facecam out of a
  portrait Twitch clip (find the border: the strongest steady horizontal edge between ~20–50% of the
  height; the crop is upscaled, so slightly softer).

## Facecam layout (render option)

`render --facecam X,Y,W,H [--cam-height 640]` puts the streamer cam across the top of the video and a
wider gameplay crop underneath (same source height, centred on the same crosshair as the 9:16 crop).
Plans stay the same; only the framing changes. Name the file `clipdump_<song>_<PRESET>_FACECAM.mp4`.
- Find the cam box once per stream layout: average the per-pixel std over ~25 frames. The cam's room
  background is still while the gameplay moves, so threshold low std near the cam's corner and take the
  biggest rectangle; inset a couple of pixels to skip any border. Draw the box on a frame and check it.
  Example: a 464x348 cam at the top-left of a 1080p stream with a 2px border is `2,281,462,344`.
- The cam is upscaled ~2.3x, so it's slightly soft. Clips without a cam need the normal render.
- When frame-checking, kill badges sit lower in this layout (~62–87% of the frame height).

## Iterating on feedback

**Keep a corrections log** next to the user's materials (e.g. `Correction notes/corrections.md`): what
they asked, what you changed, *why you think* they wanted it (look at the frames, badge damage numbers,
kill-feed hints, gap lengths), and a candidate rule with a confidence level. Check earlier entries for
the same pattern and say when one repeats. A candidate rule moves into this file only once the user
confirms it.

Translate feedback into flags or plan edits instead of re-explaining:
- "clips feel cut off / need more context" → SLOW preset, or `--lead` / `--lead-override`
- "rushed" / "starts right on the kill" → NORMAL instead of ULTRAFAST, or raise `--lead`
- "too slow / clips drag" → ULTRAFAST, or drop weak moments (fast-forward caps at 1.8x)
- "unnecessary transition" between two bits of one clip → `--join`, or raise `--merge-gap`
- "cut before the kill" / "missed the kill" → raise `--tail`, or fix the kill time in `scan.json`
- "doesn't feel on beat" → try `--song-start` on a downbeat
- "elim too quiet" → lower `--music-volume` a little; "elim too short" → raise `--sfx-stretch`
- "sound is late/early" → correct that kill's time in `scan.json` and re-plan
- "this clip should go first/last" → `--clip-order`

A plan can be hand-edited: each segment has `file`, `at` (reel start), `pieces` (`[src_in, src_out,
speed]` played back to back) and `sfx` (reel times for the elim sound). A piece lasts
`(src_out - src_in) / speed` in the reel, and each segment's `at` must equal the previous segment's `at`
plus its total piece duration. Re-planning is usually easier than hand-editing.

When the user teaches a new rule ("always end on the clip with the most kills"), add it to this file so
it sticks.
