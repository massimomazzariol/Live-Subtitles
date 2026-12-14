# AMD movie acceptance · 14 December 2026

Launch **`.\run_amd.ps1`** from the project directory. Close any previous tray instance first.
The recommendation applies to this checkout and RX 6900 XT. Film acceptance is still open.
Local [HTML](benchmark-results/acceptance/report.html) and [JSON](benchmark-results/acceptance/report.json)
include the ranked runs, checks, per-case errors, CPU and GPU samples or summaries. Generated evidence
stays outside Git. Existing integration and checkpoint refs remain available.

## What was measured

The stable path is WASAPI → SOXR → LiveRecognizer → levelled Nemotron Vulkan audio.
Sortformer runs on the same timeline in a separate process. Timed words feed SpeakerCaptionBuilder
and the existing Qt renderer. Auto language, pending words, mode 3, no denoiser, no voice memory
and no separator produced the lower visible P95 of the two desktop finalists.
The launcher preserves the user's existing stable appearance settings.

| Playback, same 53 s playlist | WER | cpWER | DER | Process P95 | Visible P95 | Peak queued packets |
|---|---:|---:|---:|---:|---:|---:|
| Stable | 20.20% | 22.22% | 15.08% | 28.70 ms | 359.27 ms | 2 |
| DPDFNet2 | 19.19% | 21.21% | 15.12% | 36.15 ms | 430.32 ms | 4 |

The audio-on rerun used the corrected probe at 20% system volume on the same fixtures.
Both runs reached 0.981 correlation, 1,125 callbacks, zero dropped blocks and exit 0.
One aligned run per condition leaves a WER difference of one edit in 99 reference tokens.
DPDFNet2 ranks first by playback WER. Stable remains the movie candidate given the 71 ms
visible P95 advantage, smaller queue and mixed enhancement results across scenarios.
Reproduce the pair with `python -m bench.campaign audio-on` and the same command with
`--key auto-3-wet-slot`. The report selects the pair together only after alignment checks.
Enhancement improved speaker-aware error in this pair. It also helped the combined difficult
synthetic group (47.75 → 34.23% WER across overlap, noise and echo), but hurt interview tuning
(11.36 → 13.64%) and rapid turns (12.12 → 15.15%). Keep it optional.
Auto beat forced German 22.64 vs 32.08% WER on edited human German–English–German speech.
The German-only interview did not establish a forced-language advantage.
CAM++ left 92.55% of words unassigned on the short auto/3/raw screening sample.
No automatic naming or persistent identity claim follows from slot colors.

### Regression checks

The same 50 ms paced replay used archived application code via git archive, temporary PYTHONPATH
and the current measurement driver. Timings vary with GPU scheduling.

| Code | WER | cpWER | Visible P95 | Assignment P95 |
|---|---:|---:|---:|---:|
| 4e881aa | 22.22% | 25.25% | 359.93 ms | 725.09 ms |
| f01f3cf | 19.19% | 28.28% | 373.46 ms | 698.47 ms |
| Acceptance | 19.19% | 23.23% | 351.13 ms | 380.35 ms |

A silence drain that only confirmed punctuation renewed the caption lifetime, leaving the previous
sentence visible when the next speaker started. Keep the pending word's activity time when the
same timed word is confirmed. The raw playback probe reproduced the stale transition before the
fix. The corrected trace clears before the next utterance.

Comparing native word spans with Sortformer showed a consistent late offset. A sweep on tuning
traces selected three 80 ms frames for speaker lookup only. The original timestamps, committed
text and playback speed are unchanged. Replaying all seven verification groups confirmed no
aggregate WER or cpWER regression for stable. For the German interview cpWER went from 25.61%
to 21.95%, for paired voices 27.03% to 7.21%, for rapid turns 39.39% to 25%.
Some scene errors persist. The extreme exchange substituted a final inflection, whispering
substituted a name and a quiet voice with echo lost its last turn. The 450 ms overlap alone
scored 51.35% cpWER. The short-screen separator gate requires 1.5 s of overlapping evidence.

### Sustained overlap

The paced duet test alternates clean speech and equal-level double talk from the existing
overlap corpus (1.81 s male, 1.83 s female), with a single-voice control. Raw, CAM++ and
selective MossFormer2 each gave 33.88% overall WER. CAM++ left 80.21% of words unknown.
The selective log shows two verified tracks in one window but zero additional accepted words.
The primary transcript was too unreliable to provide safe matching context. The single-voice
control got no extra words or speakers. The German female pair produced a Hungarian phrase
in all three auto runs. The report counts this specific regression alongside the script proxy.
Neither is a general language classifier. Forced German stopped that specific intrusion but
still misrecognized the line and lost its final token. Preserve the verification gates
and keep both features off.

## Stability result

The 3-minute run completed before the 60-minute run. In the hour, 72,000 stereo callback packets
produced 3,599.964 s after resampling (36 ms residual at shutdown), 8,225 commits and no dropped
blocks, false idle polls or detected stale reappearances. Peak ASR and diarizer queues were 5 and
15 packets respectively, both empty at exit. Engine process P95 was 29.93 ms. Visible P95 was
340.82 ms in the first five minutes and 308.36 ms in the last five. Across 61 samples, dedicated
GPU memory peaked at 1,692.4 MiB with zero median growth. Working set peaked at 376 MiB and
grew by 12.6 MiB including the retained trace. Average CPU usage was 0.169 core across the two
processes. Startup took 1.27 s and worker shutdown 0.098 s. Exit 0, no nanobind/SOXR warning
in these runs. This does not establish that the intermittent warning is fixed.

The long run started at bbaedd4. Its original status file recorded HEAD on exit (e034918),
after changes to the benchmark and report only. Later runs record HEAD at launch.

## Methods and limits

1. **Screen.** 48 combinations of auto/de-DE × modes 3/2/1/0 × raw/DPDFNet2 × slots/CAM++/CAM++ with
   selective separation. No independent preferred-language decoder was available. Mode 0 has very
   long context, modes 1/2/3 progressively shorter. Accelerated replay uses 50 ms packets with bounded
   waiting for the worker. Use that stage for recognition, never for end-to-end delay. Eight configurations
   continued to the tuning interview, four to holdout groups, two to real playback. Ranking prioritizes
   the furthest evidence stage then WER, DER, cpWER. Screening-only entries use strict speaker error first.
   This ranks available evidence, without extrapolating unseen movie performance.
2. **Splits.** The original 16 paired scenes were absent from both local application data roots and the
   three checkouts. Before supplementation, inventory included 314 main WAVs, 100 native-lab WAVs and
   none in the Sherpa checkout. The upstream benchmark targets different engines. Reuse existing
   lab manifests, hash-check audio, keep tune and holdout phrases separate. Synthetic scenes include
   comparable male/female pairs, four voices, short turns, 15 s return, artificial music, noise,
   silence, attenuation and German/French switching. The two interview excerpts share a host.
   Repeated holdout measurements after a fix are regression checks, not an independent new test set.
3. **Playback.** PyAudioWPatch writes to LG HDR 4K (AMD) while the real loopback receives stereo
   at 48 kHz. Capture stores no raw device recording. The driver records changed frames after Qt paint
   and grabs only the overlay widget. The separate tray test uses App.run with temporary roaming settings.
   First visible text came 999.6 ms after the first playback write. Visible, pending, confirmed and
   attributed latencies measure the first matching painted token after alignment to its ASR end time,
   with 94/67/94/93 observations. Repeated text and native word timing can bias estimates.
   Correlation on the first seven seconds was weak (~0.12 raw). The original probe indexed input
   using the leveler's output frame counter. The corrected probe concatenates contiguous packets.
   Both earlier muted repeats reached 0.981 correlation but returned zero words. The short diagnostic measured
   −119 dBFS RMS. Windows subsequently reported mute and volume 0% (−96 dB). No volume change
   was made by the runner. These failures remain in the history. The audio-on pair supersedes them.
   The runner now checks for mute before playback and rejects a speech run with zero commits.
   Publisher phrase endpoints are independent but coarse and may include silence. No scanout,
   acoustic microphone, spontaneous code switching or real movie measurement is claimed.
4. **Scoring.** Unicode word edit distance, minimum speaker permutation per case for cpWER
   (unknown as a stream), plus a strict diagnostic that excludes unknowns and charges insertions.
   DER uses Sortformer segments, 10 ms frames and a 150 ms collar. Several reference intervals
   include silence or approximate boundaries. Excess IDs and changes of dominant ID for repeated
   reference turns are proxies. Duplicates require equal text and start. Last-token deletions
   require an unambiguous edit path. Unexpected Cyrillic, Arabic or CJK spans flag only a subset
   of wrong-language output. No text is filtered. Stale detection looks for a timed word returning
   after a gap with an intervening paint.
5. **Stability.** Paced stereo packets drive the production callback, SOXR, recognizer, diarizer and
   offscreen Qt on a loop. The short desktop tests cover the device. Memory sums sampled Windows
   process counters for ASR and diarizer, including trace retention. Delta compares five samples
   after startup to the last five. CPU is process CPU seconds per wall second. First/last visibility
   windows use up to five minutes. Engine processing includes polling and filtering, while native
   feed timing is separate in the logs.

## Sources and reproducibility

[Forschergeist FG100](https://forschergeist.de/podcast/fg100-stellarator/) (Tim Pritlove and Thomas Klingner,
97.216–134.656 s, tuning) and [FG099](https://forschergeist.de/podcast/fg099-biodiversitaet-von-mikroorganismen/)
(Tim Pritlove and Jörg Overmann, 66.801–104.900 s, verification), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
Podlove transcript and speaker labels are approximate. [Expresso](https://huggingface.co/datasets/shangeth/expresso)
by Nguyen et al., ex01 whispered clips 359–361, [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)
for personal evaluation. Audio was excerpted, converted to mono 16 kHz, timestamps rebased and
whispers joined with pauses. The language fixture inserts these clips into FG099 in memory.
No audio or transcript distribution in Git.

The local datasets and environments are already present. Only if the licensed human clips are
missing, `python -m bench.human_de --whisper` uses the network and installed ffmpeg.
The remaining stages are local. Developer reproduction in PowerShell, including two short
audible stages at the end, takes over an hour. Use a fresh run name to preserve prior results.
The original screen/interviews/holdout predate the speaker correction, new-* reran stable
afterward. A fresh run uses the current code throughout. Use the archived baseline stage for comparisons.

```powershell
$python = ".\.venv\Scripts\python.exe"
$env:AMD_ACCEPTANCE_RUN = Get-Date -Format "yyyyMMdd-HHmmss"
foreach ($stage in "screen","interviews","holdout","whisper","languages","recheck","baseline","duet") {
    & $python -X utf8 -m bench.campaign $stage
    if ($LASTEXITCODE) { throw $stage }
}
foreach ($seconds in 180,3600) {
    & $python -X utf8 -m bench.campaign soak --seconds $seconds
    if ($LASTEXITCODE) { throw "soak" }
}
foreach ($stage in "paced","desktop") {
    foreach ($key in "auto-3-raw-slot","auto-3-wet-slot") {
        & $python -X utf8 -m bench.campaign $stage --key $key
        if ($LASTEXITCODE) { throw $stage }
    }
}
& $python -X utf8 -m bench.campaign tray
if ($LASTEXITCODE) { throw "tray" }
& $python -X utf8 -m bench.acceptance_report
Remove-Item Env:\AMD_ACCEPTANCE_RUN
```

All event traces, screenshots, logs and reports are private local files in
`benchmark-results/acceptance/<run name>`. With no run name the report reads the original campaign.
