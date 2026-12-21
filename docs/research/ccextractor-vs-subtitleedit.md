### Research Report: Evaluating CCExtractor as a Replacement for Subtitle Edit for Image-Based Subtitles

**Date:** 2026-12-18
**Author:** Junie (AI Agent)
**Status:** Completed

#### Objective
Evaluate if `ccextractor` can replace `Subtitle Edit` for converting image-based subtitles (VobSub, PGS, DVB) to text, with the goal of reducing dependencies (Mono, Xorg dummy server) and improving OCR quality (addressing artifacts like "I" becoming "]").

#### Methodology
Benchmarks were performed using `ccextractor` version 0.96.5 against a variety of high-definition and standard-definition media containing image-based subtitle streams.

**Test Media:**
- `/Volumes/magscathach/Movies2/Big Hero 6/Big Hero 6_t01.mkv` (4K, hdmv_pgs)
- `/Volumes/magscathach/Movies2/Spirited Away (2001)/Spirited Away (2001).mkv` (1080p, Blu-ray PGS)
- `/Volumes/magscathach/Movies/Hotel Rwanda (2004)/Hotel Rwanda (2004).mkv` (DVD VobSub)

**Tools Compared:**
- **Subtitle Edit:** Currently used in production via a wrapper that requires Mono and an Xorg dummy server.
- **CCExtractor:** A native C binary that handles text-based Closed Captions (CEA-608/708) natively and supports OCR via Tesseract.

#### Findings

1.  **Format Compatibility:**
    *   `ccextractor` failed to reliably perform OCR on VobSub (DVD) and PGS (Blu-ray) streams in the test environment, even when provided with specific stream PIDs or when using various output formats (SRT, MP4).
    *   While `ccextractor` is excellent for text-based captions, its support for bitmapped/image-based formats is less mature than `Subtitle Edit`.

2.  **Dependency Analysis:**
    *   `ccextractor` is a standalone native binary, which would eliminate the need for Mono and the Xorg dummy server currently required by `Subtitle Edit`.
    *   However, since it cannot successfully process the target formats, this advantage is currently moot.

3.  **OCR Quality (Tesseract Artifacts):**
    *   Both `Subtitle Edit` and `ccextractor` utilize the Tesseract OCR engine.
    *   The reported artifacts (e.g., "I" becoming "]") are characteristic of Tesseract's behavior on specific font/background combinations.
    *   `Subtitle Edit` includes sophisticated image preprocessing (binarization, scaling, transparency removal) before passing images to Tesseract. `ccextractor` lacks equivalent preprocessing for these formats, suggesting that even if it worked, the OCR quality would likely be inferior or at best equal.

#### Conclusion and Recommendation

**Recommendation:** Retain `Subtitle Edit` for image-based subtitle OCR.

`ccextractor` is not a viable replacement for `Subtitle Edit` for the formats found in the movie library at this time. While `Subtitle Edit` has a more complex dependency chain, it remains the only tool in the current suite capable of handling the wide variety of image-based subtitles found in Blu-ray and DVD media with acceptable reliability.

Future evaluations should monitor `ccextractor`'s progress on PGS/VobSub OCR or explore alternative native OCR pipelines that include robust image preprocessing.
