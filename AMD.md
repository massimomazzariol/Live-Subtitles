# Live Subtitles on AMD

Use the first command for the final movie check. The remaining switches are optional experiments.
[Acceptance evidence](ACCEPTANCE.md) covers the playback comparison and speaker timing change.

Run from the existing Windows checkout. Exit the tray app before each launch.
A second invocation opens the settings of the running instance.

```powershell
.\run_amd.ps1
.\run_amd.ps1 -Enhance
.\run_amd.ps1 -Experimental
.\run_amd.ps1 -Experimental -Overlap
.\run_amd.ps1 -Language de-DE
```

Choose one command. The first uses Vulkan, automatic language, pending words,
Sortformer mode 3 and the existing display. The switches are independent except
that overlap implies the experimental profile. Enhancement alone uses the stable
profile settings. All optional inference is off by default.

The launcher seeds stable.json and experimental.json from the original settings
on first use in %APPDATA%\Live-Subtitles-AMD. It starts with online media lookup
off. Explicitly enabling Movies & TV can access online services. The original
run_vulkan.ps1 and settings.json remain available. No camera, microphone, recording
or upload is needed for replay.

In Settings → Captions choose independent rows, labels and comma-separated names
in speaker-number order. Leave an entry empty for the default number. One line
per active voice is retained up to the configured line count. Shorten long names
if the label disappears to fit a word. Unknown words have the normal text colour.
Names are saved by ordinal, while voice profiles live only until the recognizer
restarts. Check name order after a restart or a different movie. No names are
inferred from dialogue. A future suggestion feature should require repeated,
independent evidence tied to verified turns and user confirmation. A mention
alone cannot identify the speaker.

## Local prerequisites and audit

| Checkout | Starting state |
|---|---|
| Live-Subtitles-AMD | feature/diarization-live at signed 4e881aa. Local checkpoint/amd-4e881aa covers tracked source. The existing untracked lab, conversion, benchmark, test and config files remain in place. |
| parakeet-vulkan-lab/source | feature/diarization-timestamps at signed 05fe6a5, following signed 48758bd. Existing ggml submodule edits left intact. ABI 11 DLL under build-vulkan/RelWithDebInfo. |
| sherpa-onnx-AMD | feature/directml-optimized at signed f4fcb6b, following signed a11f265. Two local NuGet packages left untracked. |
| diaris-reference | main at unsigned dcd3e1e. Studied tracking, posterior, refinement, extraction, word attribution, transcript and scoring concepts. No Diaris source or PyTorch dependency included. |

The launcher expects C:\temp\parakeet-vulkan-lab\models with the existing
Nemotron 3.5 streaming and diarization F16 GGUF files. Optional models are
dpdfnet2.onnx and mossformer2_ss_16k.onnx there, plus campplus.onnx under
%LOCALAPPDATA%\Live-Subtitles-AMD\models\speaker. CAM++ uses .native-amd
in the Sortformer process. DirectML uses .venv-directml in a separate process.
The main interpreter stays in .venv. No changes to .venv-tts or native builds.

The existing benchmark-results folders include corpus, advanced, extreme,
speaker-memory, overlap and enhancement. The earlier DirectML penalty matrix,
isolated separation cpWER, rolling windows and offline enhancement scores measure
different paths. Do not treat them as live application results.

## Runtime and limits

1. WASAPI → SOXR mono 16 kHz → recognizer thread → one primary Vulkan stream.
   Sample offsets include idle padding and survive explicit stream resets.
   Native EOU events can release a timed pending word. A later matching drain
   is suppressed by start and text. Digital silence with an open word flushes
   after 1.6 s. The provisional word displays immediately. A continuous soundtrack
   without EOU or digital silence can still delay commitment. Punctuation comes
   from the model and the final period can vary with packet size.
2. Sortformer runs behind a bounded queue. Uncertain boundaries remain neutral.
   Timed words recheck speaker decisions when the timeline changes. The optional
   row view derives per-speaker buffers from timed words and retires expired
   content. Qt events from stopped sessions are ignored. Independent rows can
   regroup on new evidence. Classic settings remain selectable.
3. Experimental voice memory uses 12 s of audio and 1.5 s windows away from
   detected overlap. Two compatible observations are required for enrollment.
   Centroid similarity 0.325 and margin 0.025 are experimental. Updates require
   0.50 and 0.10. Short turns may remain unknown. Synthetic simulated unknowns
   cannot establish a real-world false acceptance rate. Missed overlap can still
   contaminate profiles. If CAM++ fails, ordinary slot attribution can resume.
4. After two profiles exist, a separate process can load DirectML and a single
   auxiliary Vulkan context. Only sustained two-way overlap of at least 1.5 s
   triggers a four-second separation window. One request may run at a time.
   The two outputs are decoded sequentially with fresh streams. Acceptance
   requires different verified voices, phrase confidence, timestamp agreement
   with primary words and no detected duplication. Results older than four
   seconds are rejected. The primary stream never waits for the separator.
   A late result may be discarded, and the extra GPU context can increase load.
5. Optional online DPDFNet2 keeps state across packets and compensates four
   160-sample frames plus filter buffering. The online API lacks the offline
   attenuation option, so a time-aligned dry mix retains about 25% of the input.
   The diarizer gets the dry path. Filter errors drain buffered original samples.
   Delay and attenuation remain possible. Avoid combining experimental switches
   until each has been checked on the target movie.

The native streaming decoder uses greedy RNN-T and a fixed language prompt per
stream. Word confidence is available. The inspected streaming ABI offers no
beam, blank penalty, n-best, contextual bias or selective rescoring control.
The separate English CNN-BiLSTM punctuation model is CPU-only in the app.
No new multilingual punctuation weights were downloaded. German prompting can
drop speech. Start with auto and compare the same clip before choosing de-DE.

## Reproduce

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
.\.venv\Scripts\python.exe -X utf8 -m tests.test_overlap
.\run_amd.ps1 -Replay .\benchmark-results\corpus\de_male_normal.wav
.\run_amd.ps1 -Replay .\benchmark-results\extreme\audio\holdout_mm_noise5.wav
.\run_amd.ps1 -Enhance -Replay .\benchmark-results\extreme\audio\holdout_mm_noise5.wav
.\run_amd.ps1 -Overlap -Replay .\benchmark-results\extreme\audio\holdout_mm_noise5.wav
```

For a private local PCM16 WAV use the following command. The limit is 60 seconds,
the default is 30. The transcript is printed to the console. No output file is
created by replay. Keep the console private.

```powershell
.\.venv\Scripts\python.exe -X utf8 -m bench.replay_amd "D:\clips\movie.wav" --seconds 20 --packet-ms 50 --memory --rows
```

The runner uses 80 ms packets by default. The launcher selects 50 ms. It reports
process wall time, missed packet deadlines and sampled diarizer queue depth.
CPU is the ASR and diarizer process time divided by elapsed time, excluding
any DirectML subprocess. WER uses the local Unicode word aligner on complete
extreme fixtures, in manifest order. This sequential metric is unsuitable for
scoring separated tracks.

## Evidence and outstanding work

- **Verified locally.** Baseline discovery passed 87 tests. Final discovery ran
  110 with 109 passing and one opt-in GPU test skipped. Running the overlap
  module separately passed all five tests including that GPU test. Offscreen
  Qt tests exercise the controls and painter. Existing SQLite ResourceWarnings
  still appear in the media tests.
- **Reproduced and corrected.** At 80 ms the original German normal clip retained
  “müssen” as pending after two seconds of zeros. The corrected replay committed
  “müssen.” once. Single-run P95 changed from 35.42 to 40.64 ms. At 50 ms the
  corrected launcher measured 28.45 ms, with the final word and no period.
- **Measured, experimental.** See the README table. Raw and enhanced 50 ms runs
  averaged 0.18 and 0.25 CPU cores. One enhanced-run Windows GPU memory snapshot
  showed about 1.44 GiB for ASR and 211 MiB for Sortformer. Peak VRAM is unknown.
  On the noisy clip at 80 ms, forcing de-DE on raw audio gave 83.78% WER against
  75.68% auto. Enhancement yielded 48.65% auto. A real streaming filter test
  checks exact dry sample identity and zero cross-correlation lag.
- **Insufficient evidence.** With profiles built from separate tune clips, the
  two male and two female holdout voices matched correctly. Warm separation
  plus decoding took 1.24 and 1.17 s. Cold per-request startup took over 5.5 s
  and missed the deadline. The continuous holdout_mm_overlap replay emitted no
  extra words. Recovery in an actual film and improvement over raw ASR remain
  unproven. The upstream 16-scene suite is absent from the local AMD data
  directory and bench.run has no Vulkan engine entry.
- **Manual acceptance pending.** Play the same movie passage in the stable
  and experimental profiles. Check a pause, a rapid exchange, genuine overlap
  and a return after silence. Inspect %LOCALAPPDATA%\Live-Subtitles-AMD\logs
  for VULKAN_STATS, VULKAN_QUEUE, DIAR_QUEUE and OVERLAP. Quit from the tray
  and check exit code and SOXR warnings. Device changes still require stop/start.
  Live WASAPI, desktop overlay behaviour, the nanobind warning and long-session
  stability have not been verified on a movie.
