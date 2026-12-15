# Star Trek The Next Generation season 1 alignment fixtures

Each directory has the full recording's DVR Original, Whisper Words, and reviewed
Combined subtitle files. Combined starts with the current aligner output plus
display-time extension. It records the intended merge before profanity masking
and includes recoverable promos and commercials from the recording.

| Fixture | Episode | Review notes |
| --- | --- | --- |
| `st_tng_s01e09` | The Battle | Audio review confirmed “What is the purpose of this? What…” at 10:23–10:30. The combined file keeps both DVR cues and omits the Whisper duplicate. Audio review also confirmed that “Damn.” is audible and the previous fallback mute (21:45.860–21:46.298) came early. The measured word spans 1306.661563–1307.283939 seconds. “I’ll call the Doctor again” starts at 1309.208437 seconds. The projected mute covers 21:45.896–21:48.029. At 35:43 the commercial cut removed “Captain Picard has”, so the reference starts with the surviving “Beamed himself to the Stargazer.” |
| `st_tng_s01e14` | Angel One | Kept the Whisper-supported additions in dialogue. The combined fixture retains “sexual pleasure” at 09:33 for independent filtering tests. |
| `st_tng_s01e15` | 11001001 | Audio review confirmed one “Picard. Access.”, kept at the Whisper timing, recovered the following Bynars line, and restored display time in the sparse-transcription passage around 35:37–36:01. |
| `st_tng_s01e17` | When the Bough Breaks | Audio review confirmed the promo and ad corrections at 16:10 and 48:39, the single delivery of “That’s why I’ve got to keep them talking” at 25:37, and the quickly spoken “of” in “and of your problems” at 57:09. There is no repeat at 26:05 and no audible “Thank you” at 59:56. |
| `st_tng_s01e24` | We'll Always Have Paris | Restored separate readable cues for “What?” and “The truth.” using the space before the next spoken anchor. |
| `st_tng_s01e26` | The Neutral Zone | Retained the unmasked “boob tube” exchange and omitted an isolated Whisper phrase at 11:33 attached to a 28-second word timestamp. Audio review confirmed there is no speech from 11:00 to 11:35. |

The review used the two subtitle streams, with the audio confirmations noted
above. Some short cues remain where the available subtitle evidence does not
support moving nearby speech.

## Missing-word mute candidate

In The Neutral Zone, the DVR captions “Damn.” at 35:23.143–35:24.643.
Whisper anchors the preceding line through 35:23.700 and omits the word.
The filter uses the aligned cue fallback at 35:23.700–35:24.643 without
projecting a replacement. Playback confirmed that “Damn” occurs after this
interval. The measured word spans 2126.251452–2126.864587 seconds.
“Mr. Data” starts at 2130.613279 seconds.
