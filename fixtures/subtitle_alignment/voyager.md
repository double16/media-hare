# Voyager subtitle fixtures

The source MKVs are from the DVR season directory. All five recordings have filter version 19 and audio-to-text version 7. Each fixture contains the full extracted English subtitle streams. Filtered and Filtered Only capture the deployed output before tuning.

| Fixture | Source recording | Streams | Alignment confidence | PFILTER_STOPPED |
| --- | --- | --- | ---: | --- |
| [st_voyager_s01e04](st_voyager_s01e04) | Star Trek Voyager (1995) - S01E04 - Phage.mkv | Original, Words, Filtered, Filtered Only | 28.7 | — |
| [st_voyager_s01e09](st_voyager_s01e09) | Star Trek Voyager (1995) - S01E09 - Prime Factors.mkv | Original, Words, Filtered, Filtered Only | 38.5 | 00:11:57.420–00:11:59.620 |
| [st_voyager_s01e12](st_voyager_s01e12) | Star Trek Voyager (1995) - S01E12 - Cathexis.mkv | Original, Words, Filtered, Filtered Only | 47.6 | — |
| [st_voyager_s01e13](st_voyager_s01e13) | Star Trek Voyager (1995) - S01E13 - Faces.mkv | Original, Words, Filtered, Filtered Only | 43.4 | 00:27:06.250–00:27:09.650 |
| [st_voyager_s01e14](st_voyager_s01e14) | Star Trek Voyager (1995) - S01E14 - Jetrel.mkv | Original, Words | 6.2 | — |

## Review points

- **Phage, 58:18.** A 29.5-second Words entry for “you're” is near the caption whose end moves to 58:50. The next two filtered cues last 1 ms each.
- **Prime Factors, 38:14.** The Words entry “stay.” spans 60 seconds. Around 39:17, the filtered stream also contains a 1 ms cue. The stop-list example at 11:57 is in a commercial.
- **Cathexis, 01:57.** The Words entry “governess” lasts 28.44 seconds and several following filtered cues last 1 ms. The censored phrase around 22:44 has matching word timestamps. The censored cue around 40:53 has no overlapping Words entries and is a whole-cue fallback case.
- **Faces, 06:47.** Whisper misrecognizes “piquant” as a profanity and the filtered subtitle preserves the original wording. The stop-list match at 27:06 masks the full cue.
- **Jetrel.** Words contains 1,146 standalone question-mark cues out of 1,543 total, including sustained runs during captioned dialogue.

## Audio verification

Comparing decoded Original and Filtered audio in 20 ms frames confirmed these approximate attenuation windows. The measurements use a mono mix at 8 kHz and mark frames where Filtered RMS is below one tenth of Original RMS during audible source audio.

| Excerpt | Observed attenuation |
| --- | --- |
| Cathexis, word-level mask | 00:22:43.760–00:22:44.260 |
| Cathexis, whole-cue fallback | 00:40:52.960–00:40:54.720 |
| Faces, “piquant” | No sustained attenuation detected in 00:06:45–00:06:51 |
| Faces, stop-list match | 00:27:06.260–00:27:09.640 |

The regression tests assert computed spans from subtitle timestamps. The decoded audio measurements are approximate observations from the deployed recordings.

## Combined references

Each episode also has an unmasked combined reference. These were built
independently of the production aligner. Exact local word matches guide timing,
nearby matches support short cues, and the DVR supplies timing where evidence is
weak. Original text survives in order, with supported Words insertions such as
“able to disrupt it” in Phage and “what I mean to say is” in Faces. Selected
coherent Words-only speech fills caption gaps, including commercials and promos.

A subsequent comparison with the production aligner accepted supported word
insertions and retiming where the new cue fits its neighbors. It also recovered
additional promo and commercial speech and removed a duplicated viewscreen
fragment in Cathexis. The references retain contextual brand spellings such as
Chime and Saatva.

These references were reviewed from the subtitle streams. The audio check above
covers masking excerpts only. Where transcription is garbled, missing, or
ambiguous, the reference keeps the available DVR text and omits uncertain
additions. Some tightly spaced cues have limited display time.

Jetrel, Phage, Faces, and Prime Factors have required full-episode alignment comparisons.
Faces has separate strict expected failures for the Naväge wording and the
quiet crying cue. The rest of the episode is compared normally. Cathexis
still has a full-episode expected failure. The full-episode DVR token
preservation and cue-order tests are required independently of those comparisons.
Run the comparisons with `pytest --runxfail -k combined_voyager` from
`dvrprocess` to see the remaining text differences and selected timing errors.

## Targeted audio recheck

A fresh run of the local Whisper base model on decoded Original audio was
compared with the embedded medium-model Words stream. The two transcriptions
support the following reference changes. Timings from the short clips are
approximate.

| Episode and time | Finding |
| --- | --- |
| Phage, 47:03 | Both passes support “Introducing Mando.” |
| Prime Factors, 21:31–22:06 | Both passes support the additional Eckankar and Uncommon Goods ad lines. |
| Cathexis, 01:55–02:06 | Both passes recover “I can make sure we have another governess by next week.” The short-clip pass places “governess” around 01:57 and avoids the overlong endpoint. |
| Jetrel, 05:44–05:57 | Both passes recover the rest of the Domino’s offer. The short-clip pass places the following Parodontax ad around 05:49. Later cues in that ad use the offset from “Clinically proven.” |

The short-clip pass did not confirm Cathexis’s “And I” or Phage’s additional
“Help me” repetitions in the disputed intervals. Faces’s lawn mower line was
recognized with conflicting wording. Those ambiguities remain open. This was a
comparison of two machine transcriptions of the audio.

The follow-up clips also supported the ShopMando web address in Prime Factors
and the missing Lovesac lines, warm-layers promo, and “he wanted” in Cathexis.
The “let’s dig in day” fragment in Phage and the speech-like fragment near the
SuperZilla ad in Faces were not corroborated by the short-clip pass.

## Playback review

- **Faces, 20:58.610–21:01.190.** Playback confirms “The lawn mower by
  Manscaped.” The combined reference uses the brand spelling and the embedded
  Words timestamps.
- **Faces, after the SuperZilla ad until about 46:19.** Playback confirms
  there is no speech. The Whisper fragment around 45:51 is a false insertion.
- **Phage, 37:04.600–37:24.700.** Playback confirms there is no additional
  speech between the DVR-captioned “HELP ME!” and “You’re doing just fine,
  Mr. Paris.” The repeated Whisper line is a false insertion.
- **Phage, 54:49.718–55:00.299.** Playback confirms there is no speech
  between “Schedule a free consultation” and “His simulated organs are
  primitive.” The Whisper fragment “Let’s dig in day” is a false insertion.

Focused regressions cover all three silent gaps. The gap-recovery guard uses
collapsed or stretched word timings and repetition of the preceding caption.
A separate Faces regression checks recovery of the lawn mower line. The
combined fixture supplies the playback-confirmed Manscaped spelling, while
the embedded Words input supplies “landscape.”

Playback confirms repeated “BlueChew” in the Phage ads near 38:29 and
45:48. The Phage comparison accepts the Words spelling “Bluetooth” only
in those ads. The Faces comparison likewise accepts the Words spellings
“landscape” and “China” in the documented Manscaped and Chime ad lines.
These allowances apply only to the test comparison. Where the DVR supplies
text, the aligner already preserves its wording through a Whisper
substitution.

Additional Faces playback review confirmed the longer ads at 43:39 and 54:12.
The reference uses the aligner's wording there per the ad-spelling policy.
Playback rejected the repeated “And... and” near 29:49 and heard only quiet
crying near 58:19. At 56:20 the reviewed audio says “not available at select
Sam’s Clubs.” The reference preserves that wording because the difference
from “now available” changes the meaning.

Prime Factors playback confirms a single “that” in “that moonlights” near
42:20. The comparison accepts the known Eckankar, Chime, and Saatva variants
only in their ad passages. Cathexis playback confirms a sigh near 02:29 and
intro music without speech near 06:15. Focused expected failures track the
false speech insertions in those two passages.
