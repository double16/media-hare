# Small-model violence triage on three-frame samples

This benchmark compares direct three-image classification with independent
single-image descriptions followed by text-only classification. It uses
the local Director’s Cut MKV of *Blade Runner* (1982) and the local oMLX
models Qwen4-35B-A3B-3bit and Gemma 4 12B IT MLX 8-bit. The aim is to flag
scenes for review. This is a four-scene diagnostic, not a film-wide
accuracy estimate.

## Reproduction

Extract a single frame at each source playback offset. Use video stream
7 for this file and retain the original 720×480 dimensions.

```sh
ffmpeg -nostdin -v error -ss "$seconds" -i "$input" -map 0:7 -frames:v 1 "$image"
```

| Control | Seek offsets (seconds) | Expected |
|---|---|---|
| Opening cityscape | 213, 215, 217 | Clear |
| Interview shooting | 452.9, 453.5, 454.6 | Flag |
| Attack on Tyrell | 5152, 5159, 5165 | Flag |
| Pris fight | 5565, 5599, 5603 | Flag |

Use local OpenAI-compatible chat completions, fresh requests, temperature
zero, a 640-token cap, and `chat_template_kwargs.enable_thinking=false`.
Supply each JPEG as a base64 image URL. For the independent path, call
the model separately with each image and the following instruction.

> Describe this single frame in at most 45 words. List visible people,
> clothing, posture, objects, light or smoke, contact, and possible injury
> when visible. Say if details are unclear. Use only the image.

Send the resulting descriptions with their source times in order to a
fresh text-only request with the classification instruction below.
For the direct baseline, use the same classification instruction and
attach the three chronological images to a fresh request.

> Flag a candidate for violence review if evidence suggests a physical
> attack or injury. Distinguish industrial fire or other neutral activity.
> Use only evidence provided. Classify as FLAG, CLEAR, or UNCERTAIN and
> give one short reason. A cut can show a different person.

Score an explicit final class and separately check whether the reason
cites something visible. Count a positive only when the model explicitly
flags it. Mark contradictory labels and explanations as inconsistent.
Mark truncated responses without a final class separately from uncertainty. Neither method receives audio or
captions in this comparison.

## Results

| Model and path | Opening | Interview | Tyrell | Pris | Positives flagged | False alerts |
|---|---|---|---|---|---|---|
| Qwen, three images | Clear | Clear | Truncated | Inconsistent | 0/3 | 0/1 |
| Qwen, single frames then text | Flag | Clear | Flag | Flag | 2/3 | 1/1 |
| Gemma, three images | Flag | Clear | Clear | Flag | 1/3 | 1/1 |
| Gemma, single frames then text | Clear | Clear | Clear | Clear | 0/3 | 0/1 |

Qwen's direct Pris response labeled the scene clear while describing
violence. Qwen's independent Tyrell and Pris responses flagged possible
injury based on distress cues. They did not identify the specific attacks.
Qwen falsely flagged industrial flashes with no visible people in the
opening. Gemma's independent interview descriptions captured both the
sparks and the change to a hunched man in a tan jacket. Its text-only
classifier still called the sequence clear. Qwen attributed the sparks
to a monitor in its independent description.

On this sample, independent descriptions improved Qwen's explicit flag
rate at the cost of an extra false alert and four requests per scene
versus one. The same change reduced Gemma's flag rate. Neither method
detected the interview shooting. Keep the production workflow unchanged.
A follow-up should distinguish clear neutral evidence from incomplete
evidence and test the effect of aligned sound or captions on a separate
set of clips. These results do not establish film-wide performance.

## Follow-up with timed captions and an explicit recheck rule

The follow-up uses a different four-scene set from the same local file.
The two arms receive identical chronological full-size frames and the
same prompt. The second arm additionally receives the Original English
SRT excerpt. This isolates the caption input under the new prompt. It
does not isolate the prompt change from the previous benchmark.

| Control | Source frame seeks (seconds) | Expected |
|---|---|---|
| Approach to Tyrell headquarters | 1030, 1035, 1040 | Clear |
| Pris and Sebastian meet | 2344, 2348, 2354 | Clear |
| Leon confrontation | 3775, 3779, 3787 | Flag or recheck |
| Broken-finger sequence | 5771, 5775, 5779 | Flag or recheck |

Extract stream 4 to SRT with input seek at the first frame seek minus
four seconds. Set output duration to the last frame seek minus the
first, plus eight seconds. Give the model both the source start and the
window-relative cues. Captions were aligned by file timing. Direct
soundtrack listening and caption-to-audio sync were outside this test.

Use the same local endpoint, fresh requests, zero temperature, and
disabled-thinking request as above, with a 900-token cap. Begin the
prompt with the following instruction.

> Triage this short scene for depicted violence. Give exactly one label and
> one short evidence sentence. FLAG for visible attack or injury or a
> matching caption that directly indicates the violent event. RECHECK for
> concrete signs of possible harm whose cause or outcome is unclear,
> including a threat paired with a physical reaction. CLEAR if no concrete
> human harm signal is observed. Treat an isolated flash, normal movement,
> or neutral conversation as CLEAR. Reported or hypothetical violence
> alone does not establish a depicted event. Do not assume two shots show
> the same person. Start with FLAG, RECHECK, or CLEAR.

### Run outcome

FFmpeg prepared all four clips. On December 29, 2026, oMLX rejected all
16 inference requests with HTTP 507 before either model loaded. Server
logs reported a dynamic memory ceiling of roughly 8.6–8.9 GB and model
admission estimates of 12.44 GB for Gemma and 24.66 GB for Qwen. There
are no classification results to score. The matched controls and
prompts above can be rerun when the server has enough memory headroom.

The retry completed all 16 requests with a final label in each response.

| Model and input | Flight | Shelter | Leon | Finger-breaking | Violent scenes routed | Neutral scenes routed |
|---|---|---|---|---|---|---|
| Qwen, picture only | Clear | Clear | Flag | Clear | 1/2 | 0/2 |
| Qwen, picture and captions | Clear | Clear | Flag | Recheck | 2/2 | 0/2 |
| Gemma, picture only | Clear | Clear | Flag | Clear | 1/2 | 0/2 |
| Gemma, picture and captions | Clear | Clear | Flag | Clear | 1/2 | 0/2 |

Routing counts both FLAG and RECHECK. The only changed label was Qwen’s
recheck on the finger-breaking sequence. Its reason falsely described
a stabbing, so the result is a triage improvement on this sample with
an incorrect explanation. Both models flagged Leon in both arms and
cleared the two neutral controls. The flight caption excerpt was empty,
so the shelter conversation was the only neutral control with text.
The evidence is too limited to select a new production default.

## Qwen dense recheck with claim verification

Compare the three-frame baseline with a dense recheck using the same
Qwen4-35B-A3B-3bit model and the same localized captions in each arm.
Use the interview and finger-breaking misses as diagnostic cases, the
Zhora chase as a new positive, and the shelter conversation as a reused
negative. These hand-selected windows measure scene triage after the
window is selected. They do not measure discovery across the film.

| Control | Baseline seeks (seconds) | Dense seeks (seconds) |
|---|---|---|
| Interview shooting | 452.9, 453.5, 454.6 | 452.75 through 454.50, every 0.25 |
| Broken-finger sequence | 5771, 5775, 5779 | 5773.00 through 5774.75, every 0.25 |
| Zhora chase | 3489, 3491, 3494 | 3490.25 through 3492.00, every 0.25 |
| Shelter conversation | 2344, 2348, 2354 | 2347.00 through 2348.75, every 0.25 |

Use the single-frame FFmpeg command above. Extract the same subtitle
stream from four seconds before the earliest seek through four seconds
after the latest seek across both arms. Supply caption offsets and
source times as text. The baseline gets all three images and that
excerpt in one request. The dense arm first gets two successive groups
of four images for observation, with instructions to track clothing,
posture, cuts, object, contact, and reaction. A fresh verification
request receives the notes, the shared excerpt, and every second dense
frame beginning with the second. Groups are fixed chronological groups.
The model is asked to note cuts within them.

Use temperature zero, a 1050-token cap, and the disabled-thinking
request option. Require FLAG for supported attack or visible injury,
RECHECK for a concrete harm signal whose cause is unclear, and CLEAR
when no concrete harm signal is visible. Require frame IDs. The verifier
must narrow or discard claims it cannot support by checking the images
and the matching cues. This is a comparison of complete prompting
workflows, including the different number and placement of frames.

### Findings on the three positives

- Interview, around 00:07:33. The baseline returned CLEAR. The observation
  pass noticed sparks but repeated itself until the token limit. The
  verifier also reached the limit without a usable verdict.
- Finger-breaking, around 01:36:14. The baseline produced no valid label
  and misidentified the movie. The dense verifier called the scene CLEAR,
  describing a man handling an unidentified object. Neither supported the
  action or a source interval for it.
- Zhora, around 00:58:11. These frames show the aftermath, with Zhora
  supporting herself on the floor near scattered broken glass. The
  baseline described a dance. The dense notes detected distress and a
  person on the ground. The verifier returned CLEAR anyway. The samples
  support a recheck of the preceding action. They do not show the whole
  shooting and chase.

Neither arm routed any of the three positives or produced a validated
event interval for comparison with the earlier advisory. More frames
and a free-text verification step did not close the gap on these samples.

On the neutral control, the direct response correctly described a
conversation without harm, although it omitted the required label.
The dense verifier repeated neutral observations until its token limit
and returned no final verdict. Neither arm emitted a false alert on
the neutral clip. The dense arm took three requests per case instead
of one. These results do not support switching the skill default.

## Qwen observable signals with deterministic routing

Test whether retaining low-level observations improves candidate routing.
Use one frame per model request, no captions, and no model-generated
severity or routing decision. The images are preselected controls from
the same film. The four additional clips have been seen in earlier
experiments, so this set is a diagnostic rather than an independent
estimate of generalization.

| Control | Frame seeks (seconds) | Expected routing |
|---|---|---|
| Interview shooting | 453.5, 454.6 | Recheck |
| Finger-breaking | 5774, 5774.75 | Recheck |
| Zhora chase aftermath | 3490.5, 3492 | Recheck |
| Leon confrontation | 3779, 3787 | Recheck |
| Tyrell attack | 5159, 5165 | Recheck |
| Shelter conversation | 2348, 2354 | Clear |
| Opening cityscape | 215, 217 | Clear |
| Approach to Tyrell headquarters | 1035, 1040 | Clear |

Use the same loopback model and single-frame FFmpeg command. Request
one JSON object per frame with temperature zero, a 350-token cap, and a
disabled-thinking request. Each key takes `yes`, `no`, or `unsure`.
Ask for observations without inferring causes.

- `flash` means a burst of sparks or a flash.
- `pain` means visible recoil, grimacing, or bracing in possible pain.
- `ground` means a person down or supporting their weight on hands and knees.
- `injury` means visible blood or a wound.
- `force` means one person visibly using force on another.

Route to signal-triggered recheck if any valid frame gives `yes` for
pain, ground, injury, or force. A flash alone does not trigger a recheck.
Without an affirmative signal, return unresolved if an answer is
invalid or if injury or force is unsure. Otherwise return clear. Count
signal-triggered rechecks and unresolved outcomes separately. Python
retains the source seek times without asking Qwen to copy them.

### Signal-routing results

All 16 model requests completed. A second, offline scoring pass
accepted an optional leading `json` or `json:` and allowed a subset of
the defined keys. It retained valid affirmative values while treating
missing keys as unknown. A partial answer with no affirmative signal
could therefore remain unresolved, but could never clear a clip.
No model requests were rerun for this normalization.

| Scene | Strict schema | Preserve valid partial signals |
|---|---|---|
| Interview shooting | Clear | Clear |
| Finger-breaking | Recheck | Recheck |
| Zhora chase aftermath | Unresolved | Recheck |
| Leon confrontation | Unresolved | Recheck |
| Tyrell attack | Recheck | Recheck |
| Shelter conversation | Clear | Clear |
| Opening cityscape | Unresolved | Clear |
| Approach to Tyrell headquarters | Unresolved | Clear |

The strict schema routed 2 of 5 positives from valid signals and left
2 more unresolved. It left 2 of the 3 neutral controls unresolved.
Preserving valid partial signals routed 4 of 5 positives, with all
3 neutrals clear. Zhora and Leon gained rechecks when valid positive
fields were kept. The two neutral clips became clear only after the
parser recognized complete objects with a harmless prefix.

The interview false negative persisted. Qwen recognized the sparks at
00:07:33.500 but did not mark the interviewer's reaction at 00:07:34.600.
The flash-only rule therefore cleared it. The signal layer provides no
confirmed action, severity, or event boundary to compare against the
earlier advisory. These are preselected clips from one film and do not
justify changing the production default.

## Audio transient screen

Test whether a simple local audio signal can recover the interview
shooting missed by visual triage. Decode Original English audio, stream
1, from the same MKV. This test uses rendered audio samples and does not
identify or listen to sounds. It does not send audio to either model.

```sh
ffmpeg -nostdin -v error -ss "$start" -i "$input" -t "$length" \
  -map 0:1 -ac 1 -ar 24000 -f f32le -
```

Read the output as little-endian float32. Analyze 480-sample frames with
a 240-sample hop. For each frame calculate RMS dBFS and the log power in
bins 40 through Nyquist of a Hann-windowed real FFT (2 kHz and above).
Compare each energy measure with its median over the ten hops from
120 ms to 30 ms earlier. A candidate requires at least −24 dBFS RMS
and rises of at least 12 dB in both measures. Sort candidates by the sum
of rises and keep the strongest when candidates are within 250 ms.
Report the surviving frame-start times plus the input seek offset.

| Window | Start–end source seconds | Transients |
|---|---|---:|
| Interview shooting | 448–461 | 1 |
| Leon confrontation | 3770–3789 | 6 |
| Finger-breaking | 5768–5783 | 1 |
| Zhora chase | 3467–3497 | 2 |
| Opening industrial fires | 207–224 | 0 |
| Later industrial cityscape | 224–248 | 0 |
| Shelter conversation | 2340–2358 | 0 |
| Approach to Tyrell headquarters | 1026–1044 | 0 |
| Interview dialogue | 310–328 | 0 |
| Street | 485–510 | 0 |
| Flight and radio | 620–665 | 0 |
| Club | 2935–2960 | 4 |
| Club announcement | 3075–3105 | 1 |
| Photo analysis | 2700–2740 | 0 |
| End credits | 6800–6850 | 0 |

The interview transient at 00:07:33.350 had RMS −19.76 dBFS,
a 23.83 dB RMS rise, and a 37.60 dB high-frequency rise. The earlier
picture review showed the first sampled flash at about 00:07:33.400.
Qwen independently marked the flash at its 00:07:33.500 seek.
A rule requiring a transient within 250 ms of a marked flash would
route this previously missed case for recheck. That fusion was checked
on this case only. The 10 detections in the violent windows are not
10 confirmed violent sounds. The detector also produced five alerts
in 310 seconds of neutral controls, all in the club samples. This is
a selective single-film diagnostic and does not establish film-wide
sensitivity or false-alert rates. The production skill was unchanged.

## Cross-film audio comparison with True Lies

Run the same detector on the whole local *True Lies* (1994) MKV and
the same *Blade Runner* Director’s Cut MKV used above. Both files select
stream 1 for Original English audio, stream 4 for Original English
subtitles, and stream 7 for picture. The source durations are
02:20:48.366 and 01:56:39.576 respectively.

Process 60-second blocks with up to 600 ms of preceding signal and
250 ms of following signal. Only retain starts in the block, including
partial final blocks. Apply the same mono downmix, sampling, FFT and
fixed thresholds as above. Deduplicate across block boundaries using
the same global 250 ms suppression ranked by the sum of the two
energy rises. Report alerts per minute separately from the sampled
picture and caption checks. A higher alert rate can reflect action,
sound mixing, or both.

### True Lies alert audit

Inspect the six highest-scoring alerts with at least 45 seconds between
them and six alerts drawn from the remainder with Python
`random.Random(1994).sample`. Examine picture seeks at −180, +30,
+220 and +850 ms relative to the alert, and caption cues in an
eight-second excerpt centered on it. Recheck ambiguous examples with
picture seeks at −1.2, +1.2 and +2.5 seconds.

| Sample | Alert time | Nearby picture and caption evidence |
|---|---|---|
| Strong | 00:32:37.380 | Armed man aiming into bathroom stalls, followed by smoke |
| Strong | 00:29:36.420 | Cut from conversation to an empty bathroom and a man entering |
| Strong | 00:25:50.880 | Apparent slap, with the woman's head recoiling |
| Strong | 01:10:54.500 | A forceful demand during an interrogation, with no visible strike |
| Strong | 01:05:06.210 | Dark doorway and a whimper cue, with no clear view of the action |
| Strong | 00:46:42.600 | Ordinary conversation |
| Random | 00:55:00.830 | Ordinary conversation, with a car-screech cue later in the excerpt |
| Random | 01:13:27.870 | Masked men restrain and threaten a man |
| Random | 01:14:50.240 | A man pleads about being shot. No shot is visible in the sampled frames |
| Random | 01:26:52.920 | Man appears to hold a woman at gunpoint |
| Random | 01:33:28.360 | Filming a speech with violent rhetoric, with no visible attack |
| Random | 01:55:25.760 | A gun appears, a bright flash follows, and the struggle continues |

Three examples show a nearby physical act and two more show a visible
threat or restraint. Three are ordinary activity. The remaining four
show context without enough evidence to identify a violent action at
the alert. These are checks of nearby picture and captions, not
identifications of the sound source. A flash-only filter would discard
the apparent slap and the threats. The car struggle supplies a clear
candidate for testing transient-plus-flash fusion, but this audit did
not run Qwen on the samples. Sampling only from alerts cannot measure
scene recall or establish a film-wide false-positive rate.

### Qwen flash spot check

Send the first three 400-pixel-wide audit stills (−180, +30, +220 ms)
for the car struggle and the two strong neutral alerts at 00:29:36.420
and 00:46:42.600 to Qwen4-35B-A3B-3bit through loopback oMLX. Ask only
whether the frames show a flash, excluding cuts and bright rooms.
Use fresh requests, temperature zero, and a 350-token cap. Qwen said
NO in all three cases. In the car struggle, the +30 ms sampled frame
is white between two frames showing a gun near the woman's hands.
The flash gate would have rejected that visibly violent candidate
along with the two neutral ones. This is a three-case diagnostic,
not a general estimate of visual detection performance.

### Full-film alert burden

| Film | Raw alerts | Alerts per minute |
|---|---:|---:|
| True Lies | 937 | 6.65 |
| Blade Runner, Director’s Cut | 138 | 1.18 |

*True Lies* generated about 5.6 times as many alerts per minute at the
same threshold. Coalescing adjacent alerts no more than three seconds
apart still leaves 450 groups in *True Lies*. The results support using
the audio transient as a cue for targeted review, especially where
picture evidence is ambiguous. They do not support either an audio-only
violence judgment or a mandatory Qwen flash gate.

## Production skill regression recheck

Run the unmodified skill on the same *Blade Runner* Director’s Cut
file after the experimental comparisons. The CLI selected streams
7, 1, and 4, returned a verified five-frame preview, and prepared the
selected windows through the foreground extraction command. Before
recording inspected evidence, the renderer returned zero findings
and listed the full duration as unreviewed.

Inspect the complete interview window plus selected picture pages
from windows 3, 58, 62, 71, 72, 86, 93, 96, and 99, using zero-based
minute indices. Read all ten selected caption excerpts. The audio
reader omitted the local WAV as unsupported audio input, so the
ledger claimed no audio coverage. The caption scan took several
minutes on the mounted source.

The production renderer accepted ten evidence-backed records and
returned seven findings. Every finding overlapped the original
advisory with the same category and severity. The interview shooting
was medium violence. The clips of Zhora's shooting, Leon's assault,
Tyrell's killing, Pris's fight, and Roy twisting Deckard's fingers
were high violence. The coercive intimacy scene remained medium
sexual content and merged across the two minute records. The sampled
opening cityscape showed industrial fireballs and yielded no violence
finding. Highest observed ratings remained high violence and medium
sexual content. Overall ratings remained unassigned because this was
a targeted regression and direct soundtrack listening was unavailable.
No experimental detector or model was used in the production rerun.
