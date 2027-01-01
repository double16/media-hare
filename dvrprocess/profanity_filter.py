#!/usr/bin/env python3

import atexit
import copy
import gc
import getopt
import hashlib
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from enum import Enum
from itertools import accumulate, groupby
from math import ceil, floor
from pathlib import Path
from statistics import mean, stdev
from typing import NamedTuple, Optional, Tuple, Union
from unicodedata import normalize

import common
import language_tool_python
import pysrt
import torch
import whisper
from ass_parser import AssEventList, AssFile, CorruptAssLineError, read_ass, write_ass
from common import config, constants, edl_util, fsutil, progress, subtitle, tools
from common.proc_invoker import StreamCapturingProgress
from num2words import num2words
from numpy import average, concatenate, loadtxt
from pysrt import SubRipFile, SubRipItem, SubRipTime
from thefuzz import fuzz
from whisper import timing as whisper_timing
from whisper.model import Whisper

# Increment when a coding change materially effects the output
FILTER_VERSION = 39
AUDIO_TO_TEXT_VERSION = 7
AUDIO_TO_TEXT_SUBTITLE_VERSION = 6
# Bump manually when a benchmark justifies refreshing existing OCR subtitles.
OCR_SUBTITLE_VERSION = 1

# exit code for content had filtering applied, file has been significantly changed
CMD_RESULT_FILTERED = 0
# exit code for content version mark has been updated, file has been trivially changed
CMD_RESULT_MARKED = 1
# exit code for content is unchanged
CMD_RESULT_UNCHANGED = 2
# exit code for general error
CMD_RESULT_ERROR = 255

# When creating text from bitmaps or audio, what is the minimum percentage of dictionary words we require?
WORD_FOUND_PCT_THRESHOLD = 93.0

# Number of milliseconds between words to assume a new sentence.
SILENCE_FOR_NEW_SENTENCE = 1200
# Number of milliseconds between words that may fit a sound effect.
SILENCE_FOR_SOUND_EFFECT = 500

ASSA_TYPEFACE_REMOVE = re.compile(r"[{][\\][iubsIUBS]\d+[}]")

WHISPER_MODEL_NAME_FALLBACK = "medium"
WHISPER_MODEL_NAME = os.getenv("WHISPER_MODEL", WHISPER_MODEL_NAME_FALLBACK)
__WHISPER_MODELS: list[Optional[Whisper]] = list()
WHISPER_BEAM_SIZE = 5
WHISPER_PATIENCE = 2.5

logger = logging.getLogger(__name__)

debug = False


def usage():
    print(
        f"""{sys.argv[0]}

Filter audio and subtitles for profanity.
- The original audio and subtitles are kept titled 'Original'. Filtered streams are titled 'Filtered' and are the
  default streams.
- The default audio and subtitle streams are used for filtering. Any additional streams are preserved.
- The script may be run multiple times on the same video and the file will only be changed if the result changes.
- Filtered streams will be removed if changes occur such that filtering is no longer needed.
- The 'censor_list.txt' file contains phrases that are muted and the phrase is marked out in the subtitle.
- The 'stop_list.txt' file contains phrases that are muted and the entire subtitle is marked.
- The 'allow_list.txt' file contains phrases that match `censor_list.txt` but should be allowed.
- Use --mark-skip to skip filtering, or set the tag 'PFILTER_SKIP' in the video to 'y' or 't'.

--dry-run
    Output command that would be used but do nothing
--mute-voice-channels
    Mute only voice channels for audio with 3+ channels
--mute-all-channels
    Mute all channels for audio with 3+ channels
--keep
    Keep original file in a backup prefixed by ".~"
--debug
    Only create hidden output file for debugging
--work-dir={config.get_work_dir()}
--remove
    Remove filtering
--mark-skip
    Mark file(s) for the filter to skip. If a file has been filtered, filtering will be removed. 
--unmark-skip
    Unmark file(s) for the filter to skip, so they will be filtered. Filtering will be performed. 
--force
    Force re-filtering
    
Environment:
    LANGUAGE_TOOL_HOST=127.0.0.1
    LANGUAGE_TOOL_PORT=8100
""",
        file=sys.stderr,
    )


_whisper_dtw = whisper_timing.dtw


def _whisper_dtw_with_mps(matrix: torch.Tensor):
    # Whisper's CPU DTW casts to float64, which Metal cannot do.
    return _whisper_dtw(matrix.cpu() if matrix.device.type == "mps" else matrix)


def load_whisper_model(model_name: str) -> Whisper:
    if torch.cuda.is_available() or not torch.backends.mps.is_available():
        return whisper.load_model(model_name)

    logger.info("Using MPS for Whisper model %s", model_name)
    model = whisper.load_model(model_name, device="cpu")
    # Word timing uses the sparse buffer's indices to select attention heads.
    # Keep that buffer on CPU because MPS does not support sparse tensors.
    alignment_heads = model.alignment_heads
    model.alignment_heads = None
    try:
        model.to("mps")
    finally:
        model.alignment_heads = alignment_heads
    whisper_timing.dtw = _whisper_dtw_with_mps
    return model


def lazy_get_whisper_models() -> list[Optional[Whisper]]:
    global __WHISPER_MODELS
    if not __WHISPER_MODELS:
        logger.info(f"Loading whisper model {WHISPER_MODEL_NAME}")
        __WHISPER_MODELS.append(load_whisper_model(WHISPER_MODEL_NAME))
        # fall back to medium because sometimes large returns no transcription
        if WHISPER_MODEL_NAME != WHISPER_MODEL_NAME_FALLBACK:
            logger.info(f"Loading fall back whisper model {WHISPER_MODEL_NAME_FALLBACK}")
            __WHISPER_MODELS.append(load_whisper_model(WHISPER_MODEL_NAME_FALLBACK))
    return __WHISPER_MODELS


def transcribe_with_whisper(models, key, model_name: str, **options):
    model = models[key]
    if model is None:
        model = models[key] = load_whisper_model(model_name)
    if model.device.type == "mps":
        recommended = torch.mps.recommended_max_memory()
        high_watermark = float(os.getenv("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "1.7"))
        limit = recommended * high_watermark if high_watermark > 0 else recommended
        allocated = torch.mps.driver_allocated_memory()
        if limit > 0 and allocated >= 0.9 * limit:
            logger.info(
                "Reloading Whisper model %s under MPS memory pressure (%.1f%% of limit)",
                model_name,
                100 * allocated / limit,
            )
            torch.mps.synchronize()
            models[key] = None
            model = None
            gc.collect()
            torch.mps.empty_cache()
            model = models[key] = load_whisper_model(model_name)
    return model.transcribe(**options)


def profanity_filter(*args, **kwargs) -> int:
    final_result = 0
    for input_file in list(args):
        try:
            final_result = max(do_profanity_filter(input_file, **kwargs), final_result)
        except CorruptAssLineError:
            logger.error("Corrupt ASS subtitle in %s", args[0])
            final_result = CMD_RESULT_ERROR
    return final_result


def do_profanity_filter(
    input_file,
    dry_run=False,
    keep=False,
    force=False,
    filter_skip=None,
    mark_skip=None,
    unmark_skip=None,
    language=constants.LANGUAGE_ENGLISH,
    workdir=None,
    verbose=False,
    mute_channels: Union[None, config.MuteChannels] = None,
) -> int:
    if mark_skip and unmark_skip:
        logger.fatal("mark-skip and unmark-skip both set")
        return CMD_RESULT_ERROR

    if not os.path.isfile(input_file):
        logger.fatal(f"{input_file} does not exist")
        return CMD_RESULT_ERROR

    filename = os.path.realpath(input_file)
    base_filename = os.path.basename(filename)
    input_type = base_filename.split(".")[-1]
    dir_filename = os.path.dirname(filename)
    if workdir is None:
        workdir = config.get_work_dir()

    logger.info(f"filtering {filename}")

    # Temporary File Name for transcoding, we want to keep on the same filesystem as the input
    temp_base = os.path.join(workdir, f".~{'.'.join(base_filename.split('.')[0:-1])}")
    debug_base = os.path.join(dir_filename, f"{'.'.join(base_filename.split('.')[0:-1])}")
    temp_filename = os.path.join(dir_filename, f".~{'.'.join(base_filename.split('.')[0:-1])}.transcoded.{input_type}")
    # Hides filename from user UI and Dropbox
    hidden_filename = f"{dir_filename}/.~{base_filename}"
    if debug:
        output_filename = os.path.join(
            dir_filename, f"{'.'.join(base_filename.split('.')[0:-1])}.filtered.{input_type}"
        )
    else:
        output_filename = os.path.join(dir_filename, f"{'.'.join(base_filename.split('.')[0:-1])}.{input_type}")

    if input_type != "mkv":
        logger.fatal("Only MKV is supported")
        return CMD_RESULT_ERROR

    if common.assert_not_transcoding(input_file, exit=False) != 0:
        return CMD_RESULT_ERROR

    os.nice(12)

    # A limited set of codecs appear to be in the Plex Transcoder 1.19.5
    input_info = common.find_input_info(filename)

    if dry_run:
        logger.info(f"{input_info}")

    if mark_skip:
        filter_skip = True
    if filter_skip is None and not unmark_skip:
        filter_skip = common.is_truthy(
            input_info.get(constants.K_FORMAT, {}).get(constants.K_TAGS, {}).get(constants.K_FILTER_SKIP)
        )

    if mute_channels is None:
        mute_channels_tag = (
            input_info.get(constants.K_FORMAT, {}).get(constants.K_TAGS, {}).get(constants.K_MUTE_CHANNELS)
        )
        if mute_channels_tag is not None:
            mute_channels = config.mute_channels(mute_channels_tag)

    streams_file = 0

    #
    # Construct command
    #

    # Global arguments
    arguments = []
    arguments.extend(
        ["-hide_banner", "-y", "-analyzeduration", common.ANALYZE_DURATION, "-probesize", common.PROBE_SIZE]
    )

    arguments.extend(["-i", filename])

    subtitle_extract_command = arguments.copy()

    # Load word lists
    censor_list = load_censor_list()
    stop_list = load_stop_list()
    allow_list = load_allow_list()

    # Compute filter hash
    filter_hash = compute_filter_hash(censor_list, stop_list, allow_list)

    # Compare and exit if the same
    current_filter_version = (
        input_info.get(constants.K_FORMAT, {}).get(constants.K_TAGS, {}).get(constants.K_FILTER_VERSION)
    )
    current_filter_hash = input_info.get(constants.K_FORMAT, {}).get(constants.K_TAGS, {}).get(constants.K_FILTER_HASH)
    current_audio2text_version = (
        input_info.get(constants.K_FORMAT, {}).get(constants.K_TAGS, {}).get(constants.K_AUDIO_TO_TEXT_VERSION)
    )
    current_audio2text_subtitle_version = (
        input_info.get(constants.K_FORMAT, {}).get(constants.K_TAGS, {}).get(constants.K_AUDIO_TO_TEXT_SUBTITLE_VERSION)
    )
    current_ocr_subtitle_version = (
        input_info.get(constants.K_FORMAT, {}).get(constants.K_TAGS, {}).get(constants.K_OCR_SUBTITLE_VERSION)
    )
    transcribe_notes = (
        input_info.get(constants.K_FORMAT, {}).get(constants.K_TAGS, {}).get(constants.K_AUDIO_TO_TEXT_NOTES)
    )

    ocr_version = _parse_ocr_version(current_ocr_subtitle_version)
    ocr_marker_stale = ocr_version < OCR_SUBTITLE_VERSION
    logger.info(
        "current filter hash = %s, current filter version = %s, current audio-to-text version = %s, current OCR subtitle version = %s",
        current_filter_hash,
        current_filter_version,
        current_audio2text_version,
        current_ocr_subtitle_version,
    )

    if not force:
        if current_filter_version and int(current_filter_version) > FILTER_VERSION:
            logger.info("Future filter version found: %s", current_filter_version)
            return CMD_RESULT_UNCHANGED
        if current_audio2text_version and int(current_audio2text_version) > AUDIO_TO_TEXT_VERSION:
            logger.info("Future audio2text version found: %s", current_audio2text_version)
            return CMD_RESULT_UNCHANGED
        if (
            current_audio2text_subtitle_version
            and int(current_audio2text_subtitle_version) > AUDIO_TO_TEXT_SUBTITLE_VERSION
        ):
            logger.info("Future audio2text subtitle version found: %s", current_audio2text_subtitle_version)
            return CMD_RESULT_UNCHANGED
        if ocr_version > OCR_SUBTITLE_VERSION:
            logger.info("Future OCR subtitle version found: %s", current_ocr_subtitle_version)
            return CMD_RESULT_UNCHANGED

    # Find original and filtered subtitle
    subtitle_original, subtitle_filtered, subtitle_filtered_forced, subtitle_words = (
        common.find_original_and_filtered_streams(
            input_info, constants.CODEC_SUBTITLE, constants.CODEC_SUBTITLE_TEXT_BASED, language
        )
    )
    # Find original and filtered audio stream
    audio_original, audio_filtered, _, _ = common.find_original_and_filtered_streams(
        input_info, constants.CODEC_AUDIO, None, language
    )
    tags_filename = f"{temp_base}.tags.xml"
    if not debug:
        common.TEMPFILENAMES.append(tags_filename)

    has_image_subtitle = has_bitmap_subtitle(input_info, language)
    original_tags = (subtitle_original or {}).get(constants.K_TAGS, {})
    audio_to_text_subtitle_version = original_tags.get(constants.K_AUDIO_TO_TEXT_SUBTITLE_VERSION) or original_tags.get(
        constants.K_AUDIO_TO_TEXT_VERSION, ""
    )
    original_ocr_marker = original_tags.get(constants.K_OCR_SUBTITLE_VERSION)
    provenance = original_subtitle_provenance(subtitle_original, current_audio2text_version)
    missing_text_with_bitmap = has_image_subtitle and not subtitle_original
    # Human-authored subtitles outrank OCR; bitmap subtitles outrank
    # transcription. --force overrides provenance and redoes both.
    refresh_ocr = False
    if has_image_subtitle and subtitle_original and not force:
        if provenance is OriginalProvenance.OCR:
            refresh_ocr = _parse_ocr_version(original_ocr_marker) < OCR_SUBTITLE_VERSION
        elif provenance is OriginalProvenance.TRANSCRIBED:
            refresh_ocr = ocr_marker_stale
    needs_ocr = missing_text_with_bitmap or (not filter_skip and has_image_subtitle and (force or refresh_ocr))
    # A current Words transcription is required for alignment and filtering
    # regardless of Original provenance.
    needs_words = need_words_transcribed(subtitle_words, current_audio2text_version, force)
    remove_filtered = filter_skip and any((audio_filtered, subtitle_filtered, subtitle_filtered_forced))

    if filter_skip:
        if not (needs_ocr or remove_filtered):
            if mark_skip:
                return _tag_as_skipped(
                    filename, tags_filename, input_info, dry_run=dry_run, debug=debug, verbose=verbose
                )
            return CMD_RESULT_UNCHANGED
    else:
        if (
            not force
            and current_filter_hash == filter_hash
            and current_filter_version == str(FILTER_VERSION)
            and current_audio2text_version in [None, "", str(AUDIO_TO_TEXT_VERSION)]
            and current_audio2text_subtitle_version in [None, "", str(AUDIO_TO_TEXT_SUBTITLE_VERSION)]
        ):
            if not needs_ocr and not ocr_marker_stale and not needs_words:
                logger.info("Stream is already filtered")
                return CMD_RESULT_UNCHANGED
            if not needs_ocr and not needs_words:
                logger.info("%s: no OCR refresh needed, updating the file marker", base_filename)
                tags = input_info[constants.K_FORMAT].get(constants.K_TAGS, {}).copy()
                tags[constants.K_OCR_SUBTITLE_VERSION] = str(OCR_SUBTITLE_VERSION)
                if not dry_run and not debug:
                    common.write_mkv_tags(tags, tags_filename)
                    tools.mkvpropedit.run([filename, "--tags", f"global:{tags_filename}"])
                return CMD_RESULT_UNCHANGED

    media_duration = float(input_info[constants.K_FORMAT][constants.K_DURATION])
    subtitle_srt_generated = None
    subtitle_srt_words = None
    audio_to_text_version = current_audio2text_version
    audio_to_text_filter = original_tags.get(constants.K_AUDIO_TO_TEXT_FILTER, "")
    if needs_ocr:
        try:
            subtitle_srt_generated = ocr_subtitle_bitmap_to_srt(input_info, temp_base, language, verbose=verbose)
        except (FileNotFoundError, subprocess.CalledProcessError) as exc:
            logger.warning("%s: OCR failed: %s", base_filename, exc)
    ocr_succeeded = subtitle_srt_generated is not None
    if ocr_succeeded:
        audio_to_text_subtitle_version = ""
    elif filter_skip and not remove_filtered:
        if mark_skip:
            return _tag_as_skipped(filename, tags_filename, input_info, dry_run=dry_run, debug=debug, verbose=verbose)
        return CMD_RESULT_UNCHANGED

    if audio_original and not filter_skip:
        if not ocr_succeeded and detect_transcribed_by_version_3(
            current_audio2text_version, input_info, subtitle_original
        ):
            subtitle_original[constants.K_TAGS][constants.K_AUDIO_TO_TEXT_VERSION] = "3"
            audio_to_text_subtitle_version = "3"

        if needs_words:
            logger.info("%s Transcribing for words", base_filename)
            audio_channels = int(audio_original.get(constants.K_CHANNELS, 0))
            # audio_to_text_filter = "acompressor=threshold=-30dB:ratio=3:attack=10:release=200:knee=6:makeup=6,loudnorm=I=-16:TP=-1.5"
            audio_to_text_filter = "loudnorm=I=-16:TP=-1.5"
            if audio_channels > 2:
                # audio_to_text_filter = 'pan=stereo|FL<FL+FC|FR<FR+FC,'+audio_to_text_filter
                audio_to_text_filter = "pan=mono|FC<FC+0.5*FL+0.5*FR," + audio_to_text_filter
            subtitle_srt_words, transcribe_notes = audio_to_words_srt(
                input_info, audio_original, workdir, audio_to_text_filter, language
            )
            audio_to_text_version = AUDIO_TO_TEXT_VERSION
            if subtitle_srt_words and os.stat(subtitle_srt_words).st_size == 0:
                subtitle_srt_words = None

        if (
            subtitle_srt_generated is None
            and (subtitle_srt_words or subtitle_words)
            and need_original_subtitle_transcribed(
                subtitle_original, audio_to_text_subtitle_version, media_duration, force
            )
        ):
            logger.info("%s Generating original subtitle from transcription", base_filename)
            subtitle_original_words_filename = None
            if not subtitle_srt_words:
                subtitle_original_words_filename = f"{temp_base}.original.words.srt"
                common.TEMPFILENAMES.append(subtitle_original_words_filename)
                args = [
                    "-nostdin",
                    "-loglevel",
                    "error",
                    "-i",
                    input_info["format"]["filename"],
                    "-map",
                    f"0:{subtitle_words[constants.K_STREAM_INDEX]}",
                    "-c",
                    "copy",
                    "-f",
                    "srt",
                    subtitle_original_words_filename,
                ]
                tools.ffmpeg.run(args, check=True)
            _srt_text = words_to_subtitle_srt(
                input_info, subtitle_srt_words or subtitle_original_words_filename, workdir, language
            )
            if _srt_text and os.stat(_srt_text).st_size > 0:
                audio_to_text_subtitle_version = AUDIO_TO_TEXT_SUBTITLE_VERSION
                subtitle_srt_generated = _srt_text

    tags = input_info[constants.K_FORMAT].get(constants.K_TAGS, {}).copy()
    tags[constants.K_FILTER_HASH] = filter_hash
    tags[constants.K_FILTER_VERSION] = FILTER_VERSION
    tags[constants.K_AUDIO_TO_TEXT_VERSION] = audio_to_text_version if audio_to_text_version else ""
    tags[constants.K_AUDIO_TO_TEXT_FILTER] = audio_to_text_filter if audio_to_text_filter else ""
    tags[constants.K_AUDIO_TO_TEXT_SUBTITLE_VERSION] = (
        audio_to_text_subtitle_version if audio_to_text_subtitle_version else ""
    )
    tags[constants.K_AUDIO_TO_TEXT_NOTES] = transcribe_notes if transcribe_notes else ""
    # Keep failed OCR eligible for a retry, even when a fallback subtitle is published.
    ocr_tag_update = None
    if ocr_succeeded or (ocr_marker_stale and not needs_ocr and not refresh_ocr):
        ocr_tag_update = str(OCR_SUBTITLE_VERSION)
        tags[constants.K_OCR_SUBTITLE_VERSION] = ocr_tag_update
    elif needs_ocr and not ocr_marker_stale:
        ocr_tag_update = ""
        tags.pop(constants.K_OCR_SUBTITLE_VERSION, None)
    if mute_channels:
        tags[constants.K_MUTE_CHANNELS] = mute_channels.name
    if common.should_replace_media_title(input_info):
        tags[constants.K_MEDIA_TITLE] = common.get_media_title_from_filename(input_info)
    tags[constants.K_MEDIA_PROCESSOR] = constants.V_MEDIA_PROCESSOR

    if not filter_skip and not subtitle_original and subtitle_srt_generated is None:
        # mark as filtered so we don't repeat
        logger.fatal("Cannot find text based subtitle")
        common.write_mkv_tags(tags, tags_filename)
        if not dry_run and not debug:
            tools.mkvpropedit.run([filename, "--tags", f"global:{tags_filename}"])
        return CMD_RESULT_UNCHANGED

    if not audio_original and not filter_skip:
        logger.fatal("Cannot find audio stream for original")
        # The generated subtitle cannot be published without original audio.
        if ocr_succeeded:
            return CMD_RESULT_UNCHANGED
        common.write_mkv_tags(tags, tags_filename)
        if not dry_run and not debug:
            tools.mkvpropedit.run([filename, "--tags", f"global:{tags_filename}"])
        return CMD_RESULT_UNCHANGED

    if subtitle_srt_generated is not None:
        subtitle_codec = constants.CODEC_SUBTITLE_SRT
    else:
        subtitle_codec = (subtitle_original or {}).get(constants.K_CODEC_NAME, constants.CODEC_SUBTITLE_SRT)
        if subtitle_codec == constants.CODEC_SUBTITLE_SUBRIP:
            subtitle_codec = constants.CODEC_SUBTITLE_SRT
    subtitle_original_filename = f"{temp_base}.original.{subtitle_codec}"
    subtitle_filtered_filename = f"{temp_base}.filtered.{subtitle_codec}"
    subtitle_filtered_forced_filename = f"{temp_base}.filtered-forced.{subtitle_codec}"
    subtitle_filtered_previous_filename = f"{temp_base}.filtered.previous.{subtitle_codec}"
    subtitle_words_filename = f"{temp_base}.words.srt"
    if not debug:
        common.TEMPFILENAMES.append(subtitle_original_filename)
        common.TEMPFILENAMES.append(subtitle_filtered_filename)
        common.TEMPFILENAMES.append(subtitle_filtered_forced_filename)
        common.TEMPFILENAMES.append(subtitle_filtered_previous_filename)
        common.TEMPFILENAMES.append(subtitle_words_filename)

    subtitle_original_idx = (subtitle_original or {}).get(constants.K_STREAM_INDEX)
    subtitle_filtered_idx = (subtitle_filtered or {}).get(constants.K_STREAM_INDEX)
    subtitle_filtered_forced_idx = (subtitle_filtered_forced or {}).get(constants.K_STREAM_INDEX)
    subtitle_words_idx = (subtitle_words or {}).get(constants.K_STREAM_INDEX)
    audio_original_idx = (audio_original or {}).get(constants.K_STREAM_INDEX)
    audio_filtered_idx = (audio_filtered or {}).get(constants.K_STREAM_INDEX)

    logger.info(f"subtitle original = {subtitle_original_idx}, audio original = {audio_original_idx}")
    logger.info(
        f"subtitle filtered = {subtitle_filtered_idx}, subtitle filtered forced = {subtitle_filtered_forced_idx}, audio filtered = {audio_filtered_idx}, subtitle per words = {subtitle_words_idx}"
    )

    if filter_skip:
        if subtitle_srt_generated is not None:
            arguments.extend(["-i", subtitle_srt_generated])

        audio_output_idx = 0
        if audio_original_idx is not None:
            arguments.extend(
                [
                    "-map",
                    f"{streams_file}:{audio_original_idx}",
                    "-c:a:0",
                    "copy",
                    "-metadata:s:a:0",
                    f"title={constants.TITLE_ORIGINAL}",
                    "-disposition:a:0",
                    "default",
                ]
            )
            audio_output_idx = 1

        subtitle_output_idx = 0
        original_subtitle_output_idx = subtitle_output_idx
        if subtitle_srt_generated is not None:
            arguments.extend(["-map", f"{streams_file + 1}:0", "-metadata:s:s:0", f"language={language}"])
        elif subtitle_original_idx is not None:
            arguments.extend(["-map", f"{streams_file}:{subtitle_original_idx}"])
        if subtitle_srt_generated is not None or subtitle_original_idx is not None:
            arguments.extend(["-metadata:s:s:0", f"title={constants.TITLE_ORIGINAL}", "-disposition:s:0", "default"])
            subtitle_output_idx = 1
        if subtitle_words_idx is not None:
            arguments.extend(
                [
                    "-map",
                    f"{streams_file}:{subtitle_words_idx}",
                    f"-metadata:s:s:{subtitle_output_idx}",
                    f"title={constants.TITLE_WORDS}",
                    f"-disposition:s:{subtitle_output_idx}",
                    "-default+metadata",
                ]
            )
            subtitle_output_idx += 1

        if common.should_replace_media_title(input_info):
            arguments.extend(
                ["-metadata", f"{constants.K_MEDIA_TITLE}={common.get_media_title_from_filename(input_info)}"]
            )
        arguments.extend(["-metadata", f"{constants.K_MEDIA_PROCESSOR}={constants.V_MEDIA_PROCESSOR}"])
        arguments.extend(["-metadata", f"{constants.K_FILTER_HASH}="])
        arguments.extend(["-metadata", f"{constants.K_FILTER_VERSION}="])
        arguments.extend(
            [
                "-metadata",
                f"{constants.K_AUDIO_TO_TEXT_VERSION}={audio_to_text_version if audio_to_text_version else ''}",
            ]
        )
        arguments.extend(
            ["-metadata", f"{constants.K_AUDIO_TO_TEXT_FILTER}={audio_to_text_filter if audio_to_text_filter else ''}"]
        )
        arguments.extend(
            [
                "-metadata",
                f"{constants.K_AUDIO_TO_TEXT_SUBTITLE_VERSION}={audio_to_text_subtitle_version if audio_to_text_subtitle_version else ''}",
            ]
        )
        if ocr_tag_update is not None:
            arguments.extend(["-metadata", f"{constants.K_OCR_SUBTITLE_VERSION}={ocr_tag_update}"])
        arguments.extend(
            ["-metadata", f"{constants.K_AUDIO_TO_TEXT_NOTES}={transcribe_notes if transcribe_notes else ''}"]
        )
        arguments.extend(["-metadata", f"{constants.K_FILTER_STOPPED}="])
        if mark_skip:
            arguments.extend(["-metadata", f"{constants.K_FILTER_SKIP}=true"])
        if mute_channels:
            arguments.extend(["-metadata", f"{constants.K_MUTE_CHANNELS}={mute_channels.name}"])
        arguments.extend(["-c:s", "copy"])
    else:
        subtitle_filtered_stream = 1
        arguments.extend(["-i", subtitle_filtered_filename])
        subtitle_filtered_forced_stream = 2
        arguments.extend(["-i", subtitle_filtered_forced_filename])
        input_file_index = 3

        if not debug:
            subtitle_extract_command.extend(["-v", "quiet"])

        if subtitle_srt_generated is not None:
            subtitle_original_filename = subtitle_srt_generated
            arguments.extend(["-i", subtitle_srt_generated])
            subtitle_srt_generated_file = input_file_index
            input_file_index += 1
        else:
            subtitle_extract_command.extend(
                ["-map", f"{streams_file}:{subtitle_original_idx}", subtitle_original_filename]
            )
        if subtitle_filtered_idx is not None:
            subtitle_extract_command.extend(
                ["-map", f"{streams_file}:{subtitle_filtered_idx}", subtitle_filtered_previous_filename]
            )
        if subtitle_srt_words is not None:
            subtitle_words_filename = subtitle_srt_words
            arguments.extend(["-i", subtitle_srt_words])
            subtitle_srt_words_file = input_file_index
            input_file_index += 1
        elif subtitle_words_idx is not None:
            subtitle_extract_command.extend(["-map", f"{streams_file}:{subtitle_words_idx}", subtitle_words_filename])
        if "-map" in subtitle_extract_command:
            if verbose:
                logger.info(tools.ffmpeg.array_as_command(subtitle_extract_command))
            tools.ffmpeg.run(subtitle_extract_command, check=True)

        timed_words = SubRipFile()
        if (subtitle_srt_words or subtitle_words_idx is not None) and os.path.isfile(subtitle_words_filename):
            try:
                timed_words = pysrt.open(subtitle_words_filename)
            except (OSError, UnicodeError, ValueError) as exc:
                logger.warning("Cannot read word timings: %s", exc)
        word_timeline = CensorWordTimeline(timed_words, language)

        # subtitles
        filtered_spans = []
        stopped_spans = []
        projected_speech = {}
        material_alignment = False
        # Keep the legacy alignment threshold for publishing a timing-only correction.
        alignment_threshold_ms = 100
        try:
            media_duration_ms = int(float(input_info["format"]["duration"]) * 1000)
        except (KeyError, TypeError, ValueError, OverflowError):
            media_duration_ms = None
        if subtitle_codec == constants.CODEC_SUBTITLE_ASS:
            ass_data = read_ass(subtitle.clean_ssa(Path(subtitle_original_filename)))
            for event in ass_data.events:
                event.text = ASSA_TYPEFACE_REMOVE.sub("", event.text)
            if audio_to_text_subtitle_version:
                logger.info("Subtitle from transcription, subtitle alignment skipped")
            elif timed_words:
                ass_data_aligned = copy.deepcopy(ass_data)
                try:
                    aligned, aligned_stats = fix_subtitle_audio_alignment(
                        ass_data_aligned,
                        timed_words,
                        lang=language,
                        filename=base_filename,
                        input_info=input_info,
                        projected_speech=projected_speech,
                    )
                except ValueError as e:
                    logger.warning("Cannot use aligned subtitles: %s", e)
                    aligned = False
                    aligned_stats = None
                if debug:
                    write_ass(ass_data, Path(f"{debug_base}.aligned.{subtitle_codec}"))
                    shutil.copy(subtitle_original_filename, f"{debug_base}.original.{subtitle_codec}")
                if aligned:
                    logger.info("Using aligned subtitle: %s", aligned_stats)
                    material_alignment = _subtitle_cues_changed(
                        ass_data, ass_data_aligned, timing_threshold_ms=alignment_threshold_ms
                    )
                    ass_data = ass_data_aligned
                if aligned_stats:
                    tags[constants.K_SUB_ALIGNMENT_STATS] = aligned_stats
            else:
                logger.info("No words file, subtitle alignment skipped")
            ass_data_forced = copy.copy(ass_data)
            ass_data_forced.events = AssEventList()
            filter_progress = progress.progress(f"{base_filename} filtering", 0, len(list(ass_data.events)))
            cue_events = [event for _, event in subtitle.new_subtitle_file_facade(ass_data).events()]
            word_counts = []
            forced_events = []
            for event_idx, event in enumerate(ass_data.events):
                original_text = event.text
                word_counts.append(subtitle_display_word_count(original_text))
                filtered_text, stopped, censor_ranges = _filter_text(censor_list, stop_list, allow_list, original_text)
                filter_progress.progress(event_idx)
                if filtered_text != original_text:
                    if stopped:
                        if _is_unspoken_trailing_annotation(
                            original_text, censor_list, stop_list, allow_list, word_timeline, event.start, event.end
                        ):
                            continue
                    event.text = filtered_text
                    forced_events.append(event)
                    filtered_spans.extend(
                        word_timeline.mute_event(
                            cue_events,
                            event_idx,
                            original_text,
                            censor_ranges,
                            projected_speech.get(id(event)),
                            stopped=stopped,
                        )
                    )
                    if stopped:
                        stopped_spans.append([event.start, event.end])
            extend_subtitle_display_times(ass_data, word_counts, media_duration_ms)
            for event in forced_events:
                ass_data_forced.events.append(copy.copy(event))
            write_ass(ass_data, Path(subtitle_filtered_filename))
            write_ass(ass_data_forced, Path(subtitle_filtered_forced_filename))
            filter_progress.stop()
        elif subtitle_codec in [constants.CODEC_SUBTITLE_SRT, constants.CODEC_SUBTITLE_SUBRIP]:
            srt_data = pysrt.open(subtitle_original_filename)
            if audio_to_text_subtitle_version:
                logger.info("Subtitle from transcription, subtitle alignment skipped")
            elif timed_words:
                srt_data_aligned = copy.deepcopy(srt_data)
                try:
                    aligned, aligned_stats = fix_subtitle_audio_alignment(
                        srt_data_aligned,
                        timed_words,
                        lang=language,
                        filename=base_filename,
                        input_info=input_info,
                        projected_speech=projected_speech,
                    )
                except ValueError as e:
                    logger.warning("Cannot use aligned subtitles: %s", e)
                    aligned = False
                    aligned_stats = None
                if aligned:
                    logger.info("Using aligned subtitle: %s", aligned_stats)
                    material_alignment = _subtitle_cues_changed(
                        srt_data, srt_data_aligned, timing_threshold_ms=alignment_threshold_ms
                    )
                    srt_data = srt_data_aligned
                if aligned_stats:
                    tags[constants.K_SUB_ALIGNMENT_STATS] = aligned_stats
                if debug:
                    srt_data.save(Path(f"{debug_base}.aligned.{subtitle_codec}"), "utf-8")
                    shutil.copy(subtitle_original_filename, f"{debug_base}.original.{subtitle_codec}")
            else:
                logger.info("No words file, subtitle alignment skipped")
            srt_data_forced = copy.copy(srt_data)
            srt_data_forced.data = []
            filter_progress = progress.progress(f"{base_filename} filtering", 0, len(list(srt_data)))
            cue_events = [event for _, event in subtitle.new_subtitle_file_facade(srt_data).events()]
            word_counts = []
            for event_idx, event in enumerate(srt_data):
                original_text = event.text
                word_counts.append(subtitle_display_word_count(original_text))
                filtered_text, stopped, censor_ranges = _filter_text(censor_list, stop_list, allow_list, original_text)
                filter_progress.progress(event_idx)
                if filtered_text != original_text:
                    if stopped:
                        if _is_unspoken_trailing_annotation(
                            original_text,
                            censor_list,
                            stop_list,
                            allow_list,
                            word_timeline,
                            event.start.ordinal,
                            event.end.ordinal,
                        ):
                            continue
                    event.text = filtered_text
                    srt_data_forced.data.append(event)
                    filtered_spans.extend(
                        word_timeline.mute_event(
                            cue_events,
                            event_idx,
                            original_text,
                            censor_ranges,
                            projected_speech.get(id(event)),
                            stopped=stopped,
                        )
                    )
                    if stopped:
                        stopped_spans.append([event.start.ordinal, event.end.ordinal])
            extend_subtitle_display_times(srt_data, word_counts, media_duration_ms)
            if len(srt_data.data) == 0:
                srt_data.data.append(SubRipItem())
            srt_data.save(Path(subtitle_filtered_filename), "utf-8")
            # Forced SRT file will be invalid unless we have at least one entry
            if len(srt_data_forced.data) == 0:
                srt_data_forced.data.append(SubRipItem())
            srt_data_forced.save(Path(subtitle_filtered_forced_filename), "utf-8")
            filter_progress.stop()
        else:
            logger.info(f"Unknown subtitle codec {subtitle_codec}")
            return CMD_RESULT_ERROR

        if stopped_spans:
            tags[constants.K_FILTER_STOPPED] = span_list_to_str(stopped_spans)
        else:
            tags.pop(constants.K_FILTER_STOPPED, None)
        if constants.K_FILTER_SKIP in tags:
            del tags[constants.K_FILTER_SKIP]
        common.write_mkv_tags(tags, tags_filename)

        has_masks = bool(filtered_spans)
        keep_filtered_subtitle = has_masks or material_alignment
        filtered_changed = (
            keep_filtered_subtitle != (subtitle_filtered_idx is not None)
            or has_masks != (subtitle_filtered_forced_idx is not None)
            or has_masks != (audio_filtered_idx is not None)
        )
        if not filtered_changed and keep_filtered_subtitle:
            if has_masks:
                filtered_changed = not subtitle.cmp_subtitle_text(
                    subtitle_codec, subtitle_filtered_filename, subtitle_filtered_previous_filename
                )
            else:
                filtered_changed = _subtitle_cues_changed(
                    subtitle.read_subtitle_data(subtitle_codec, subtitle_filtered_previous_filename),
                    subtitle.read_subtitle_data(subtitle_codec, subtitle_filtered_filename),
                )
        # If no changes, apply hash attribute
        # Remux when there are newly generated subtitle inputs or the filter version changed.
        if (
            not force
            and not filtered_changed
            and not subtitle_srt_generated
            and not subtitle_srt_words
            and current_filter_version in [str(FILTER_VERSION), None, ""]
        ):
            logger.info("%s No changes, updating filter hash", base_filename)
            if not dry_run and not debug:
                tools.mkvpropedit.run([filename, "--tags", f"global:{tags_filename}"])
            return CMD_RESULT_MARKED

        arguments.extend(["-metadata", f"{constants.K_FILTER_HASH}={filter_hash}"])
        arguments.extend(["-metadata", f"{constants.K_FILTER_VERSION}={FILTER_VERSION}"])
        arguments.extend(
            [
                "-metadata",
                f"{constants.K_AUDIO_TO_TEXT_VERSION}={audio_to_text_version if audio_to_text_version else ''}",
            ]
        )
        arguments.extend(
            ["-metadata", f"{constants.K_AUDIO_TO_TEXT_NOTES}={transcribe_notes if transcribe_notes else ''}"]
        )
        arguments.extend(
            ["-metadata", f"{constants.K_AUDIO_TO_TEXT_FILTER}={audio_to_text_filter if audio_to_text_filter else ''}"]
        )
        if ocr_tag_update is not None:
            arguments.extend(["-metadata", f"{constants.K_OCR_SUBTITLE_VERSION}={ocr_tag_update}"])
        if stopped_spans or constants.K_FILTER_STOPPED in input_info[constants.K_FORMAT].get(constants.K_TAGS, {}):
            arguments.extend(["-metadata", f"{constants.K_FILTER_STOPPED}={span_list_to_str(stopped_spans)}"])
        arguments.extend(["-metadata", f"{constants.K_FILTER_SKIP}="])
        if common.should_replace_media_title(input_info):
            arguments.extend(
                ["-metadata", f"{constants.K_MEDIA_TITLE}={common.get_media_title_from_filename(input_info)}"]
            )
        arguments.extend(["-metadata", f"{constants.K_MEDIA_PROCESSOR}={constants.V_MEDIA_PROCESSOR}"])
        if constants.K_SUB_ALIGNMENT_STATS in tags:
            arguments.extend(
                ["-metadata", f"{constants.K_SUB_ALIGNMENT_STATS}={tags[constants.K_SUB_ALIGNMENT_STATS]}"]
            )
        arguments.extend(["-c:s", "copy"])

        # Filtered audio stream
        audio_output_idx = 0
        # For surround sound, filter only the channel in which we expect speech
        # https://stackoverflow.com/questions/33533401/volume-adjust-and-channel-merge-on-video-using-ffmpeg
        if has_masks:
            # FFmpeg checks volume enables at frame starts. Large decoded frames
            # can skip a short mute interval entirely.
            mute_filters = ["asetnsamples=n=128:p=0"]
            for span in filtered_spans:
                mute_filters.append(f"volume=enable='between(t,{span[0] / 1000.0},{span[1] / 1000.0})':volume=0")

            common.map_opus_audio_stream(
                arguments,
                input_info["streams"][audio_original_idx],
                audio_stream_idx=streams_file,
                output_stream_spec=f"a:{audio_output_idx}",
                audio_filters=mute_filters,
                mute_channels=mute_channels,
                # Repair gaps before frame splitting and apply the same timeline
                # to every channel. The first decoded timestamp is the origin.
                audio_input_filters=("aresample=async=1:min_hard_comp=0.01",),
            )
            arguments.extend(
                [
                    f"-metadata:s:a:{audio_output_idx}",
                    f"title={constants.TITLE_FILTERED}",
                    f"-disposition:a:{audio_output_idx}",
                    "default",
                ]
            )
            audio_output_idx += 1

        # Original audio stream
        arguments.extend(
            [
                "-map",
                f"{streams_file}:{audio_original_idx}",
                f"-c:a:{audio_output_idx}",
                "copy",
                f"-metadata:s:a:{audio_output_idx}",
                f"title={constants.TITLE_ORIGINAL}",
            ]
        )
        if audio_output_idx == 0:
            arguments.extend([f"-disposition:a:{audio_output_idx}", "default"])
        else:
            arguments.extend([f"-disposition:a:{audio_output_idx}", "0"])
        audio_output_idx += 1

        # Filtered subtitle stream
        subtitle_output_idx = 0
        if keep_filtered_subtitle:
            arguments.extend(
                [
                    "-map",
                    f"{subtitle_filtered_stream}:0",
                    f"-metadata:s:s:{subtitle_output_idx}",
                    f"title={constants.TITLE_FILTERED}",
                    f"-metadata:s:s:{subtitle_output_idx}",
                    f"language={language}",
                    f"-disposition:s:{subtitle_output_idx}",
                    "default",
                ]
            )
            subtitle_output_idx += 1
        if has_masks:
            arguments.extend(
                [
                    "-map",
                    f"{subtitle_filtered_forced_stream}:0",
                    f"-metadata:s:s:{subtitle_output_idx}",
                    f"title={constants.TITLE_FILTERED_FORCED}",
                    f"-metadata:s:s:{subtitle_output_idx}",
                    f"language={language}",
                    f"-disposition:s:{subtitle_output_idx}",
                    "-default+forced",
                ]
            )
            subtitle_output_idx += 1

        # Original subtitle stream
        original_subtitle_output_idx = subtitle_output_idx
        if subtitle_srt_generated is not None:
            arguments.extend(["-map", f"{subtitle_srt_generated_file}:0"])
        elif subtitle_original_idx is not None:
            arguments.extend(["-map", f"{streams_file}:{subtitle_original_idx}"])

        arguments.extend(
            [
                f"-metadata:s:s:{subtitle_output_idx}",
                f"title={constants.TITLE_ORIGINAL}",
                f"-metadata:s:s:{subtitle_output_idx}",
                f"language={language}",
            ]
        )
        if subtitle_output_idx == 0:
            arguments.extend([f"-disposition:s:{subtitle_output_idx}", "default"])
        else:
            arguments.extend([f"-disposition:s:{subtitle_output_idx}", "0"])
        subtitle_output_idx += 1

        if subtitle_srt_words is not None:
            arguments.extend(["-map", f"{subtitle_srt_words_file}:0"])
            arguments.extend(
                [
                    f"-metadata:s:s:{subtitle_output_idx}",
                    f"title={constants.TITLE_WORDS}",
                    f"-metadata:s:s:{subtitle_output_idx}",
                    f'{constants.K_AUDIO_TO_TEXT_VERSION}={audio_to_text_version if audio_to_text_version else ""}',
                    f"-metadata:s:s:{subtitle_output_idx}",
                    f"language={language}",
                    f"-disposition:s:{subtitle_output_idx}",
                    "-default+metadata",
                ]
            )
            subtitle_output_idx += 1
        elif subtitle_words_idx is not None:
            arguments.extend(["-map", f"{streams_file}:{subtitle_words_idx}"])
            arguments.extend(
                [
                    f"-metadata:s:s:{subtitle_output_idx}",
                    f"title={constants.TITLE_WORDS}",
                    f"-metadata:s:s:{subtitle_output_idx}",
                    f'{constants.K_AUDIO_TO_TEXT_VERSION}={audio_to_text_version if audio_to_text_version else ""}',
                    f"-metadata:s:s:{subtitle_output_idx}",
                    f"language={language}",
                    f"-disposition:s:{subtitle_output_idx}",
                    "-default+metadata",
                ]
            )
            subtitle_output_idx += 1

    if subtitle_srt_generated is not None or subtitle_original_idx is not None:
        original_metadata = f"-metadata:s:s:{original_subtitle_output_idx}"
        if ocr_succeeded:
            arguments.extend([original_metadata, f"{constants.K_OCR_SUBTITLE_VERSION}={OCR_SUBTITLE_VERSION}"])
        elif subtitle_srt_generated is not None:
            arguments.extend(
                [
                    original_metadata,
                    f"{constants.K_AUDIO_TO_TEXT_VERSION}={audio_to_text_version or ''}",
                    original_metadata,
                    f"{constants.K_AUDIO_TO_TEXT_SUBTITLE_VERSION}={audio_to_text_subtitle_version}",
                    original_metadata,
                    f"{constants.K_AUDIO_TO_TEXT_NOTES}={transcribe_notes or ''}",
                ]
            )
        elif original_ocr_marker:
            if audio_to_text_subtitle_version:
                arguments.extend([original_metadata, f"{constants.K_OCR_SUBTITLE_VERSION}="])
            elif constants.K_AUDIO_TO_TEXT_NOTES in original_tags:
                arguments.extend([original_metadata, f"{constants.K_AUDIO_TO_TEXT_NOTES}="])

    # Remaining audio streams
    for extra_audio in list(
        filter(
            lambda stream: stream[constants.K_CODEC_TYPE] == constants.CODEC_AUDIO
            and stream[constants.K_STREAM_INDEX] not in [audio_original_idx, audio_filtered_idx],
            input_info["streams"],
        )
    ):
        logger.debug(f"Extra audio stream: {extra_audio}")
        arguments.extend(
            [
                "-map",
                f"{streams_file}:{extra_audio[constants.K_STREAM_INDEX]}",
                f"-c:a:{audio_output_idx}",
                "copy",
                f"-disposition:a:{audio_output_idx}",
                "0",
            ]
        )
        audio_output_idx += 1

    # Remaining subtitle streams
    for extra_subtitle in list(
        filter(
            lambda stream: stream[constants.K_CODEC_TYPE] == constants.CODEC_SUBTITLE
            and stream[constants.K_STREAM_INDEX]
            not in [
                (subtitle_original or {}).get(constants.K_STREAM_INDEX),
                subtitle_filtered_idx,
                subtitle_filtered_forced_idx,
                subtitle_words_idx,
            ],
            input_info["streams"],
        )
    ):
        logger.debug(f"Extra subtitle stream: {extra_subtitle}")
        arguments.extend(
            [
                "-map",
                f"{streams_file}:{extra_subtitle[constants.K_STREAM_INDEX]}",
                f"-disposition:s:{subtitle_output_idx}",
                "0",
            ]
        )
        subtitle_output_idx += 1

    arguments.extend(["-avoid_negative_ts", "disabled", "-start_at_zero", "-copyts", "-async", "1"])
    if input_type == "mkv":
        arguments.extend(["-max_interleave_delta", "0"])

    # Video
    arguments.extend(["-c:v", "copy", "-map", f"{streams_file}:v?"])

    # Remove closed captions because they are unfiltered
    if not filter_skip:
        video_info = common.find_video_stream(input_info)
        has_closed_captions = video_info and video_info.get("closed_captions", 0) > 0
        if has_closed_captions:
            input_video_codec = common.resolve_video_codec(video_info["codec_name"])
            if input_video_codec == "h264":
                arguments.extend(["-bsf:v", "filter_units=remove_types=6"])

    # Metadata
    arguments.extend(
        [
            "-map_chapters",
            str(streams_file),
            "-map_metadata",
            str(streams_file),
            "-c:t",
            "copy",
            "-map",
            f"{streams_file}:t?",
        ]
    )

    # Fixes: Too many packets buffered for output stream (can be due to late start subtitle)
    # http://stackoverflow.com/questions/49686244/ddg#50262835
    arguments.extend(["-max_muxing_queue_size", "1024"])

    arguments.append(temp_filename)

    if dry_run:
        logger.info(tools.ffmpeg.array_as_command(arguments))
        return CMD_RESULT_FILTERED

    # Check again because there is time between the initial check and when we write to the file
    if common.assert_not_transcoding(input_file, exit=False) != 0:
        return CMD_RESULT_ERROR
    try:
        Path(temp_filename).touch(mode=0o664, exist_ok=False)
    except FileExistsError:
        return CMD_RESULT_ERROR

    logger.info(f"Starting filtering of {filename} to {temp_filename}")
    logger.info(tools.ffmpeg.array_as_command(arguments))
    tools.ffmpeg.run(arguments, check=True)

    if os.stat(temp_filename).st_size == 0:
        logger.fatal(f"Output at {temp_filename} is zero length")
        return CMD_RESULT_ERROR

    #
    # Encode Done. Performing Cleanup
    #
    logger.info(f"Finished filtering of {filename} to {temp_filename}")

    fsutil.match_owner_and_perm(target_path=temp_filename, source_path=filename)

    # Hide original file in case OUTPUT_TYPE is the same as input
    if not debug:
        os.replace(filename, hidden_filename)
    try:
        os.replace(temp_filename, output_filename)
    except OSError:
        # Put original file back as fall back
        os.replace(hidden_filename, filename)
        logger.fatal(f"Failed to move converted file: {temp_filename}")
        return CMD_RESULT_ERROR

    if not keep and not debug:
        os.remove(hidden_filename)

    logger.info("Filtering done")

    return CMD_RESULT_FILTERED


def load_censor_list() -> list[re.Pattern]:
    # TODO: allow multiple lists based on 'levels' (R, PG, G ?) and allow selection at runtime
    result = loadtxt(os.path.join(os.path.dirname(common.__file__), "censor_list.txt"), dtype="str", delimiter="\xff")
    result = list(filter(phrase_list_accept_condition, result))
    sort_sub = re.compile("[^A-Za-z]+")
    result.sort(key=lambda e: len(sort_sub.sub("", e)), reverse=True)
    result = list(map(lambda e: phrase_to_pattern(e), result))
    result = list(map(lambda e: re.compile(e, flags=re.IGNORECASE), result))
    return result


def load_stop_list() -> list[re.Pattern]:
    # TODO: allow multiple lists based on 'levels' (R, PG, G ?) and allow selection at runtime
    result = loadtxt(os.path.join(os.path.dirname(common.__file__), "stop_list.txt"), dtype="str", delimiter="\xff")
    result = list(filter(phrase_list_accept_condition, result))
    sort_sub = re.compile("[^A-Za-z]+")
    result.sort(key=lambda e: len(sort_sub.sub("", e)), reverse=True)
    result = list(map(lambda e: phrase_to_pattern(e), result))
    result = list(map(lambda e: re.compile(e, flags=re.IGNORECASE), result))
    return result


def load_allow_list() -> list[re.Pattern]:
    result = loadtxt(os.path.join(os.path.dirname(common.__file__), "allow_list.txt"), dtype="str", delimiter="\xff")
    result = list(filter(phrase_list_accept_condition, result))
    sort_sub = re.compile("[^A-Za-z]+")
    result.sort(key=lambda e: len(sort_sub.sub("", e)), reverse=True)
    result = list(map(lambda e: phrase_to_pattern(e), result))
    result = list(map(lambda e: re.compile(e, flags=re.IGNORECASE), result))
    return result


def compute_filter_hash(censor_list=None, stop_list=None, allow_list=None):
    if censor_list is None:
        censor_list = load_censor_list()
    if stop_list is None:
        stop_list = load_stop_list()
    if allow_list is None:
        allow_list = load_allow_list()
    hash_input = (
        str(FILTER_VERSION)
        + ",".join(list(map(lambda r: r.pattern, censor_list)))
        + ",".join(list(map(lambda r: r.pattern, stop_list)))
        + ",".join(list(map(lambda r: r.pattern, allow_list)))
    )
    filter_hash = hashlib.sha512(hash_input.encode("utf-8")).hexdigest()
    logger.info(f"expected filter hash = {filter_hash}, expected filter version = {FILTER_VERSION}")
    return filter_hash


def is_filter_version_outdated(tags: dict[str, str], streams: list = None) -> bool:
    """
    Determines if the filter version is out of date, indicating more work than usual to update the filter.
    :param tags: global format tags
    :param streams: when supplied, a missing or stale Words stream also
        counts as outdated; when absent, only global tags are consulted.
    :return: True if the version is out of date or missing.
    """
    if tags is None:
        return True
    current_filter_version = int(tags.get(constants.K_FILTER_VERSION, "0"))
    if current_filter_version < FILTER_VERSION:
        return True
    if tags.get(constants.K_AUDIO_TO_TEXT_VERSION, None):
        current_audio2text_version = int(tags.get(constants.K_AUDIO_TO_TEXT_VERSION))
        if current_audio2text_version < AUDIO_TO_TEXT_VERSION:
            return True
    if tags.get(constants.K_AUDIO_TO_TEXT_SUBTITLE_VERSION, None):
        current_audio2text_subtitle_version = int(tags.get(constants.K_AUDIO_TO_TEXT_SUBTITLE_VERSION))
        if current_audio2text_subtitle_version < AUDIO_TO_TEXT_SUBTITLE_VERSION:
            return True
    if streams is not None:
        _, _, _, words = common.find_original_and_filtered_streams(
            {"streams": streams},
            constants.CODEC_SUBTITLE,
            constants.CODEC_SUBTITLE_TEXT_BASED,
            constants.LANGUAGE_ENGLISH,
        )
        if need_words_transcribed(words, tags.get(constants.K_AUDIO_TO_TEXT_VERSION), False):
            return True
    return _parse_ocr_version(tags.get(constants.K_OCR_SUBTITLE_VERSION)) < OCR_SUBTITLE_VERSION


def _parse_int_version(value) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return -1


def _parse_ocr_version(value) -> int:
    return _parse_int_version(value)


class OriginalProvenance(Enum):
    """Where a text 'Original' subtitle came from, by precedence."""

    HUMAN = "human"
    OCR = "ocr"
    TRANSCRIBED = "transcribed"


def original_subtitle_provenance(subtitle_original: dict, current_audio2text_version: str = None):
    """
    Classify a text 'Original' stream from its tags. OCR outranks
    transcription; an OCR marker wins even if audio-to-text tags remain.
    A stream carrying AUDIO2TEXT_NOTES but no version tags is treated as
    transcribed when the global AUDIO2TEXT_VERSION shows word transcription
    was performed (legacy files that lost the per-stream version tags).
    Returns None when there is no text Original stream.
    """
    if not subtitle_original:
        return None
    tags = subtitle_original.get(constants.K_TAGS, {}) or {}
    if tags.get(constants.K_OCR_SUBTITLE_VERSION):
        return OriginalProvenance.OCR
    if tags.get(constants.K_AUDIO_TO_TEXT_SUBTITLE_VERSION) or tags.get(constants.K_AUDIO_TO_TEXT_VERSION):
        return OriginalProvenance.TRANSCRIBED
    if tags.get(constants.K_AUDIO_TO_TEXT_NOTES) and current_audio2text_version:
        return OriginalProvenance.TRANSCRIBED
    return OriginalProvenance.HUMAN


def has_bitmap_subtitle(input_info: dict, language: str) -> bool:
    return bool(find_subtitle_bluray(input_info, language) or find_subtitle_dvdsub(input_info, language))


def needs_ocr_with_filter_skipped(input_info: dict, language: str) -> bool:
    original, _, _, _ = common.find_original_and_filtered_streams(
        input_info, constants.CODEC_SUBTITLE, constants.CODEC_SUBTITLE_TEXT_BASED, language
    )
    return not original and has_bitmap_subtitle(input_info, language)


def need_words_transcribed(subtitle_words: dict, current_audio2text_version: str = None, force: bool = False) -> bool:
    """
    Determine if a current Words transcription is needed. The Words
    stream's own AUDIO2TEXT_VERSION tag is authoritative; the global
    version is only a fallback for untagged streams.
    :param current_audio2text_version: global format tag fallback
    :return: True for words needed
    """
    if force:
        return True
    if not subtitle_words:
        return True
    words_tags = subtitle_words.get(constants.K_TAGS, {}) or {}
    version = words_tags.get(constants.K_AUDIO_TO_TEXT_VERSION) or current_audio2text_version
    return _parse_int_version(version) < AUDIO_TO_TEXT_VERSION


def need_original_subtitle_transcribed(
    subtitle_original: dict, current_audio2text_subtitle_version: str, media_duration: float, force: bool
) -> bool:
    """
    Determine if the original subtitle needs transcribed from audio.
    :param subtitle_original:
    :return: True for original needed, True for words needed
    """

    if not subtitle_original:
        return True

    if not current_audio2text_subtitle_version and not force:
        return False

    try:
        duration_s = subtitle_original.get("tags", {}).get("DURATION", "")
        if duration_s:
            duration = edl_util.parse_edl_ts(duration_s)
            if duration < (media_duration * 0.60):
                return True
    except Exception:
        pass

    if not current_audio2text_subtitle_version:
        # current subtitle wasn't transcribed
        return False

    if force:
        return True

    return int(current_audio2text_subtitle_version) < AUDIO_TO_TEXT_SUBTITLE_VERSION


def _open_subtitle_stream(input_info: dict, subtitle_info: dict) -> subprocess.Popen[str]:
    args = [
        "-nostdin",
        "-loglevel",
        "error",
        "-i",
        input_info["format"]["filename"],
        "-map",
        f"0:{subtitle_info[constants.K_STREAM_INDEX]}",
        "-c",
        "copy",
        "-f",
        "srt",
        "-",
    ]
    logger.info("ffmpeg %s", " ".join(args))
    return tools.ffmpeg.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=1, text=True)


PATTERN_DETECT_TRANSCRIBED_BY_VERSION_3 = re.compile(r"[A-Z.,]")


def detect_transcribed_by_version_3(current_audio2text_version: str, input_info: dict, subtitle_original: dict):
    """
    In audio version 3 we didn't always set the stream audio to text version. Imply it here.
    :param current_audio2text_version:
    :param input_info:
    :param subtitle_original:
    :return: True of subtitle was transcribed by version 3
    """
    if (
        current_audio2text_version == "3"
        and subtitle_original
        and subtitle_original.get(constants.K_TAGS, {}).get(constants.K_AUDIO_TO_TEXT_VERSION, "") == ""
        and subtitle_original.get(constants.K_CODEC_NAME, "") == constants.CODEC_SUBTITLE_SUBRIP
        and constants.K_STREAM_INDEX in subtitle_original
    ):
        logger.info("Checking original subtitle to determine if it was transcribed in version 3")
        # extract and check value for no caps and no punctuation
        subtitle_original_proc = _open_subtitle_stream(input_info, subtitle_original)
        transcribed = True
        for sub in pysrt.stream(subtitle_original_proc.stdout):
            if PATTERN_DETECT_TRANSCRIBED_BY_VERSION_3.search(sub.text):
                transcribed = False
                break
        if transcribed:
            logger.info("Detected original subtitle was transcribed in version 3")
        subtitle_original_proc.stdout.close()
        if subtitle_original_proc.wait() in [130, 255]:
            raise KeyboardInterrupt()
        return transcribed
    return False


def ocr_subtitle_bitmap_to_srt(input_info, temp_base, language=None, verbose=False):
    """
    Attempts to find a bitmap subtitle stream and run OCR to generate an SRT file.
    :return: file name as string or None
    """
    global debug

    subtitle_filename = None

    subtitle_srt_filename = f"{temp_base}.srt"
    if not debug:
        common.TEMPFILENAMES.append(subtitle_srt_filename)
    if os.access(subtitle_srt_filename, os.R_OK):
        if debug:
            return subtitle_srt_filename
        else:
            os.remove(subtitle_srt_filename)

    bluray = find_subtitle_bluray(input_info, language)
    if bluray:
        bluray = bluray[0]
        subtitle_filename = f"{temp_base}.sup"
        if not debug:
            common.TEMPFILENAMES.append(subtitle_filename)
        extract_command = [
            "-hide_banner",
            "-y",
            "-analyzeduration",
            common.ANALYZE_DURATION,
            "-probesize",
            common.PROBE_SIZE,
            "-i",
            input_info["format"]["filename"],
            "-map",
            f"0:{bluray[constants.K_STREAM_INDEX]}",
            "-c:s",
            "copy",
            subtitle_filename,
        ]
        if verbose:
            logger.info(tools.ffmpeg.array_as_command(extract_command))
        tools.ffmpeg.run(extract_command, check=True)

    dvd = find_subtitle_dvdsub(input_info, language)
    if dvd:
        dvd = dvd[0]
        subtitle_filename = f"{temp_base}.vob"
        if not debug:
            common.TEMPFILENAMES.append(subtitle_filename)
        extract_command = [
            "-hide_banner",
            "-y",
            "-analyzeduration",
            common.ANALYZE_DURATION,
            "-probesize",
            common.PROBE_SIZE,
            "-i",
            input_info["format"]["filename"],
            "-map",
            f"0:{dvd[constants.K_STREAM_INDEX]}",
            "-c:s",
            "dvdsub",
            subtitle_filename,
        ]
        if verbose:
            logger.info(tools.ffmpeg.array_as_command(extract_command))
        tools.ffmpeg.run(extract_command, check=True)
        # seconv generates the VobSub index and palette during demuxing.
        subtitle_idx_filename = f"{temp_base}.idx"
        if not debug:
            common.TEMPFILENAMES.append(subtitle_idx_filename)
            common.TEMPFILENAMES.append(f"{temp_base}.sub")

    if subtitle_filename is None:
        return None

    tools.subtitle_edit.run([subtitle_filename], check=True)
    if not os.access(subtitle_srt_filename, os.R_OK):
        logger.error("SRT not generated from OCR")
        return None

    word_found_pct = words_in_dictionary_pct(
        subtitle_srt_filename, language, float(input_info[constants.K_FORMAT][constants.K_DURATION])
    )
    if word_found_pct < WORD_FOUND_PCT_THRESHOLD:
        logger.error(f"OCR text appears to be incorrect, {word_found_pct}% words found in {language} dictionary")
        return None

    return subtitle_srt_filename


def whisper_language(language: str) -> str:
    """
    Get the language code for the Whisper transcriber from the three character language code.
    :param language: three character language code
    :returns: language code appropriate for Whisper
    """
    if language == "spa":
        return "es"
    if language in ["eng", "en"]:
        return "en"
    return language[0:2]


def audio_to_words_srt(
    input_info: dict, audio_original: dict, workdir, audio_filter: str = None, language=None
) -> (Union[str, None], Union[str, None]):
    """
    Create a SRT subtitle with an event for each word.
    :return: srt filename for words
    """
    global debug

    freq = 48000
    num_channels = 1  # num_channels 2 doesn't work (2024-02-17), it takes the input as mono

    temp_fd, words_filename = tempfile.mkstemp(dir=workdir, suffix=".srt")
    os.close(temp_fd)
    if not debug:
        common.TEMPFILENAMES.append(words_filename)

    temp_fd, audio_filename = tempfile.mkstemp(dir=workdir, suffix=".wav")
    os.close(temp_fd)
    if not debug:
        common.TEMPFILENAMES.append(audio_filename)

    extract_command = [
        "-y",
        "-nostdin",
        "-loglevel",
        "error",
        "-i",
        input_info["format"]["filename"],
        "-map",
        f"0:{audio_original[constants.K_STREAM_INDEX]}",
        "-ar",
        str(freq),
    ]
    if audio_filter:
        if "pan=" in audio_filter:
            if "stereo" in audio_filter:
                num_channels = 2
            else:
                num_channels = 1
        else:
            extract_command.extend(["-ac", str(num_channels)])
        extract_command.extend(["-af", audio_filter])
    else:
        extract_command.extend(["-ac", str(num_channels)])
    extract_command.extend(["-f", "wav", audio_filename])

    whisper_result = []
    audio_progress = StreamCapturingProgress(
        "stderr", progress.progress(f"{os.path.basename(input_info['format']['filename'])} transcription", 0, 100)
    )
    logger.debug(tools.ffmpeg.array_as_command(extract_command))
    try:
        tools.ffmpeg.run(extract_command, check=True)

        whisper_models = lazy_get_whisper_models()
        model_names = (WHISPER_MODEL_NAME, WHISPER_MODEL_NAME_FALLBACK)
        for whisper_model_idx in range(len(whisper_models)):
            whisper_result = transcribe_with_whisper(
                whisper_models,
                whisper_model_idx,
                model_names[whisper_model_idx],
                audio=audio_filename,
                language=whisper_language(language),
                fp16=False,
                word_timestamps=True,
                verbose=False,
                beam_size=WHISPER_BEAM_SIZE,
                patience=WHISPER_PATIENCE,
            )

            # need to check for words, sometimes only music symbols are returned
            unique_words = set()
            for segment in whisper_result.get("segments", []):
                for word in segment.get("words", []):
                    word_text = "".join(filter(lambda e: e.isalpha(), word["word"]))
                    if len(word_text) > 0:
                        unique_words.add(word_text)
            if len(unique_words) > 100:
                break
            elif whisper_model_idx == 0:
                logger.warning(f"Transcribing produced {len(unique_words)} words, retrying with a different model")
    finally:
        audio_progress.finish()
        if not debug:
            os.remove(audio_filename)

    confs = []
    subs_words = []
    for segment in whisper_result["segments"]:
        for word in segment["words"]:
            if "probability" in word:
                confs.append(word["probability"])
            s = SubRipItem(
                index=len(subs_words),
                start=SubRipTime(seconds=word["start"]),
                end=SubRipTime(seconds=word["end"]),
                text=word["word"].strip(),
            )
            subs_words.append(s)

    # allow for no words, some videos don't have speech
    if len(subs_words) == 0:
        logger.warning("audio-to-text transcription empty")
        # return None

    srt_words = SubRipFile(items=subs_words, path=words_filename)
    srt_words.save(Path(words_filename), "utf-8")

    if len(confs) > 5:
        conf_min = min(confs)
        conf_max = max(confs)
        conf_avg = mean(confs)
        conf_stdev = stdev(confs)
        conf_notes = (
            f"freq {freq} af {audio_filter} conf [{conf_min:.3f},{conf_max:.3f}] {conf_avg:.3f}σ{conf_stdev:.3f}"
        )
    else:
        conf_notes = ""

    conf_notes = (
        f"{conf_notes} whisper(model={WHISPER_MODEL_NAME},beam_size={WHISPER_BEAM_SIZE},patience={WHISPER_PATIENCE})"
    )

    return words_filename, conf_notes


def words_to_subtitle_srt(input_info: dict, words_filename: str, workdir, language=None) -> Union[str, None]:
    """
    Create a SRT subtitle from transcribed words.
    :return: srt filename
    """
    temp_fd, subtitle_srt_filename = tempfile.mkstemp(dir=workdir, suffix=".srt")
    os.close(temp_fd)
    if not debug:
        common.TEMPFILENAMES.append(subtitle_srt_filename)

    subs_words = pysrt.open(Path(words_filename), "utf-8")
    subs_text = srt_words_to_sentences(subs_words, language)
    srt = SubRipFile(items=subs_text, path=subtitle_srt_filename)
    srt.save(Path(subtitle_srt_filename), "utf-8")

    word_found_pct = words_in_dictionary_pct(
        subtitle_srt_filename, language, float(input_info[constants.K_FORMAT][constants.K_DURATION])
    )
    if word_found_pct < WORD_FOUND_PCT_THRESHOLD:
        logger.error(
            f"audio-to-text transcription appears to be incorrect, {word_found_pct}% words found in {language} dictionary"
        )
        return None

    return subtitle_srt_filename


class LangToolSpellchecker(object):
    def __init__(self, lang_tool: language_tool_python.LanguageTool):
        self._lang_tool = lang_tool
        # Results are a pure function of the exact word string for a given
        # LanguageTool instance, and callers reuse one spellchecker for a
        # whole transcription (srt_words_to_sentences, words_in_dictionary_pct).
        # Transcriptions repeat function words many times, so memoizing avoids
        # a LanguageTool server round-trip per occurrence.
        self._spell_cache: dict[str, bool] = {}

    def spell(self, word: str) -> bool:
        if word in self._spell_cache:
            return self._spell_cache[word]
        result = True
        for match in self._lang_tool.check(word):
            if match.ruleIssueType == "misspelling" and match.ruleId.startswith("MORFOLOGIK_RULE"):
                result = False
                break
        self._spell_cache[word] = result
        return result


def get_spell_checker(language: str) -> Optional[LangToolSpellchecker]:
    lang_tool = _get_lang_tool(language)
    if lang_tool is None:
        return None
    return LangToolSpellchecker(lang_tool)


PATTERN_WORDS_IN_DICT_SPLIT = re.compile("[^A-Za-z' ]+")


def words_in_dictionary_pct(subtitle_srt_filename, language: str, duration: float) -> float:
    spellchecker = get_spell_checker(language)
    if spellchecker is None:
        logger.warning("spell checker not found, skipping dictionary check")
        return 100.0

    word_count = 0
    word_found_count = 0
    srt_data = pysrt.open(subtitle_srt_filename)
    for event in list(srt_data):
        for word in PATTERN_WORDS_IN_DICT_SPLIT.sub(" ", event.text).split():
            word_count += 1
            if spellchecker.spell(word):
                word_found_count += 1
    if word_count < 100 and duration > 630:
        logger.warning(f"word count less than 100 for duration {duration}, returning 0%")
        return 0.0
    word_found_pct = ceil(100.0 * float(word_found_count) / (float(word_count) + 0.001))
    logger.info(f"SRT words = {word_count}, found = {word_found_count}, {word_found_pct}%")
    return word_found_pct


def find_subtitle_dvdsub(input_info, language=None):
    return one_or_zero_streams(
        common.find_streams_by_codec_and_language(
            input_info, constants.CODEC_SUBTITLE, [constants.CODEC_SUBTITLE_DVDSUB], language
        )
    )


def find_subtitle_bluray(input_info, language=None):
    return one_or_zero_streams(
        common.find_streams_by_codec_and_language(
            input_info, constants.CODEC_SUBTITLE, [constants.CODEC_SUBTITLE_BLURAY], language
        )
    )


def one_or_zero_streams(streams):
    default_streams = list(
        filter(lambda stream: stream.get("disposition") and stream.get("disposition").get("default") > 0, streams)
    )
    if len(default_streams) > 0:
        return default_streams[0:1]
    return streams[0:1]


def span_list_to_str(span_list: list) -> str:
    if span_list is None:
        return ""
    return ",".join(
        map(lambda span: common.s_to_ts(span[0] / 1000.0) + "-" + common.s_to_ts(span[1] / 1000.0), span_list)
    )


STOP_CLEAN_PATTERN = re.compile("^((?:[{].*?[}])*)")
# Identifies a word break in both SRT and ASS. ASS is more complex than SRT and has it's own markup.
WORD_BREAKS = r"((?:\\s|[,!]|[{].+?[}]|[\\\\]x[0-9a-fA-F]+|[\\\\][Nh])+|\\b|$)"
# When the censor list uses the regex "^" for the beginning of text, this is substituted to make it work
NO_PREVIOUS_WORD = r"(?<!\\w\\s)"
# Matches subtitles that have text already filtered using various symbols
PRE_FILTERED = re.compile(r"[!@#$%^&*+]\s?(?:[@#$%^&*+]\s?){2,}", flags=re.IGNORECASE)
# The string to use for masking
MASK_STR = "***"
TRAILING_PUNCUATION = re.compile(r"\*\*\*([,!.?\'’]+)")
REDUNANT_REPLACEMENTS = re.compile(r"(\*\*\*[\s,]*)+\*\*\*")


def contains_pattern_repl(matchobj, allow_ranges: list[tuple]) -> str:
    original = matchobj.group(0)
    for allow_range in allow_ranges:
        if allow_range[0] <= matchobj.start(0) < allow_range[1] or allow_range[0] <= matchobj.end(0) < allow_range[1]:
            return original

    masked = ""
    logger.debug("%s", str(matchobj.groups()))
    for group_idx in range(1, len(matchobj.groups()) + 1):
        if group_idx % 2 == 0:
            masked = masked + MASK_STR
        elif matchobj.group(group_idx) is not None:
            masked = masked + matchobj.group(group_idx)
        pass
    return masked


def _stop_match_ranges(stop_pattern, text, allow_ranges):
    return [
        match.span()
        for match in stop_pattern.finditer(text)
        if not any(left <= match.start() < right or left <= match.end() < right for left, right in allow_ranges)
    ]


def filter_text(
    censor_list: list[re.Pattern], stop_list: list[re.Pattern], allow_list: list[re.Pattern], text
) -> Tuple[str, bool]:
    """
    Filter text using the lists.
    :param censor_list: phrases in the censor list are removed from the text, such as adjectives or exclamations
    :param stop_list: phrases in the stop list indicate suspicious subject and all text is removed
    :param allow_list: phrases to allow that match censor_list
    :param text:
    :return: filtered text, True if phrase in stop list was found
    """

    filtered, stopped, _ = _filter_text(censor_list, stop_list, allow_list, text)
    return filtered, stopped


def _filter_text(censor_list, stop_list, allow_list, text):
    # Track source offsets through sequential substitutions, which can change text length.
    origins = list(range(len(text)))
    censor_ranges = []
    pre_filtered = bool(PRE_FILTERED.search(text))

    allow_ranges: list[tuple] = []
    for allow_pattern in allow_list:
        try:
            for m in allow_pattern.finditer(text):
                allowed_span, _ = get_allow_range(m)
                allow_ranges.append(allowed_span)
        except re.error as e:
            print(f"ERROR in allow list: {allow_pattern.pattern}")
            raise e

    if pre_filtered:
        text2 = PRE_FILTERED.sub(MASK_STR, text)
        if text2 == text:
            # We need the text to change to mute the audio
            text = text2 + " _"
        else:
            text = text2
    for stop_pattern in stop_list:
        try:
            stop_ranges = _stop_match_ranges(stop_pattern, text, allow_ranges)
            if stop_ranges:
                text = STOP_CLEAN_PATTERN.search(text).expand(rf"\1{MASK_STR}")
                return text, True, [] if pre_filtered else stop_ranges
        except re.error as e:
            print(f"ERROR in stop list: {stop_pattern.pattern}")
            raise e
    for contains_pattern in censor_list:
        try:
            next_origins = []
            cursor = 0

            def replace_match(match):
                nonlocal cursor
                replacement = contains_pattern_repl(match, allow_ranges)
                if replacement == match[0] or pre_filtered:
                    return replacement
                next_origins.extend(origins[cursor : match.start()])
                cursor = match.end()
                for group in range(1, len(match.groups()) + 1):
                    start, end = match.span(group)
                    if group % 2:
                        if start >= 0:
                            next_origins.extend(origins[start:end])
                    else:
                        positions = [position for position in origins[start:end] if position is not None]
                        if positions:
                            censor_ranges.append((positions[0], positions[-1] + 1))
                        next_origins.extend([None] * len(MASK_STR))
                return replacement

            text = contains_pattern.sub(replace_match, text)
            if cursor:
                origins = next_origins + origins[cursor:]
        except re.error as e:
            print(f"ERROR in censor list: {contains_pattern.pattern}")
            raise e
    # clean up trailing punctuation
    text = TRAILING_PUNCUATION.sub(MASK_STR, text)
    # clean up redundant replacements
    text = REDUNANT_REPLACEMENTS.sub(MASK_STR, text)
    return text, False, censor_ranges


# Ignore subtitle formatting and speaker annotations when matching spoken words.
DISPLAY_MARKUP = r"\{[^}]*}|<[^>]*>|\[[^\]]*]|\([^)]*\)|\\[Nnh]|(?m:^[ \t]*-?[A-Z][A-Z .'-]+:)|"
DISPLAY_WORD = r"(?P<word>[^\W_]+(?:['’][^\W_]+)*)"
DISPLAY_WORDS = re.compile(DISPLAY_MARKUP + DISPLAY_WORD)
MUTE_DISPLAY_WORDS = re.compile(
    DISPLAY_MARKUP + r"\$(?P<dollars>[0-9]{1,3}(?:,[0-9]{3}){1,3}|[0-9]{1,12})(?!\w|[.,][0-9])|" + DISPLAY_WORD
)


MATCHED_MUTE_PADDING_MS = 125
ASS_ANNOTATION_TAIL_MS = 1500


TRAILING_CAPTION_ANNOTATION = re.compile(
    r"(?P<dialogue>(?:\{[^}]*\}|[^{}()\[\]])+[.!?])(?P<separator>(?:\r?\n|\\[Nn])(?:[ \t]|\\h|\{[^}]*\})*)"
    r"(?P<annotation>\([^()\n]+\)|\[[^\[\]\n]+\])",
)


def _is_unspoken_trailing_annotation(text, censor_list, stop_list, allow_list, timeline, start, end):
    match = TRAILING_CAPTION_ANNOTATION.fullmatch(text)
    if match is None:
        return False
    dialogue, separator, annotation = match.groups()
    return (
        _filter_text(censor_list, stop_list, allow_list, dialogue)[0] == dialogue
        and _filter_text([], stop_list, allow_list, annotation)[1]
        and timeline.has_exact_dialogue(
            dialogue, start, end, trailing_ms=ASS_ANNOTATION_TAIL_MS if re.search(r"\\[Nn]", separator) else 0
        )
    )


class CensorWordTimeline:
    def __init__(self, words, language):
        self.language = language
        self.words = sorted(words, key=lambda word: word.start.ordinal)
        self.starts = [word.start.ordinal for word in self.words]
        self.ends = [word.end.ordinal for word in self.words]
        self.max_ends = list(accumulate(self.ends, max))
        self.tokens = [_transcribed_word_to_plain_tokens(word.text, language) for word in self.words]

    def _displayed_tokens(self, text, censor_ranges, pattern):
        displayed = []
        censored = set()
        unmatched_ranges = set(censor_ranges)
        # Some caption decoders emit a solid square in place of an apostrophe.
        # Preserve source offsets while matching the surrounding contraction.
        for match in pattern.finditer(re.sub(r"(?<=[a-zA-Z])■(?=[a-zA-Z])", "'", text)):
            if match.lastgroup == "dollars":
                amount = int(match["dollars"].replace(",", ""))
                unit = "dollar" if amount == 1 else "dollars"
                tokens = _transcribed_word_to_plain_tokens(f"{num2words(amount)} {unit}", self.language)
            elif match.lastgroup == "word":
                tokens = _transcribed_word_to_plain_tokens(match[0], self.language)
            else:
                continue
            overlapping = {
                (left, right) for left, right in censor_ranges if left < match.end() and match.start() < right
            }
            if overlapping and tokens:
                censored.update(range(len(displayed), len(displayed) + len(tokens)))
                unmatched_ranges.difference_update(overlapping)
            displayed.extend(tokens)
        return displayed, censored, unmatched_ranges

    def has_exact_dialogue(self, text, start, end, *, trailing_ms=0):
        first = bisect_right(self.max_ends, start)
        last = bisect_left(self.starts, end)
        if first >= last or self.starts[first] != start or not 0 <= end - self.ends[last - 1] <= trailing_ms:
            return False
        if any(
            self.starts[i] < start
            or self.starts[i] >= self.ends[i]
            or self.ends[i] > end
            or _is_transcribed_word_suspicious(self.words[i], self.language)
            for i in range(first, last)
        ):
            return False
        displayed, _, _ = self._displayed_tokens(text, (), DISPLAY_WORDS)
        heard = [token for tokens in self.tokens[first:last] for token in tokens]
        return bool(displayed) and displayed == heard

    def _match_across_cue_edge(self, displayed, start, end, *, stopped=False):
        if len(displayed) < 2:
            return None
        # Longer exact stop cues provide context for relocating a displaced cue.
        can_relocate = stopped and len(displayed) >= 5
        search_margin = 2000 if can_relocate else 1000
        first = bisect_right(self.max_ends, start - search_margin)
        last = bisect_left(self.starts, end + search_margin)
        heard = [(token, index) for index in range(first, last) for token in self.tokens[index]]
        matches = []
        for offset in range(len(heard) - len(displayed) + 1):
            run = heard[offset : offset + len(displayed)]
            if [token for token, _ in run] == displayed:
                matches.append(run)
        if len(matches) != 1:
            return None
        run = matches[0]
        left, right = run[0][1], run[-1][1]
        indices = range(left, right + 1)
        if (
            len(self.tokens[left]) != 1
            or len(self.tokens[right]) != 1
            or self.starts[left] >= self.ends[left]
            or self.starts[right] >= self.ends[right]
            or any(
                not self.tokens[i]
                or self.starts[i] > self.ends[i]
                or _is_transcribed_word_suspicious(self.words[i], self.language)
                for i in indices
            )
        ):
            return None
        begin, finish = self.starts[left], max(self.ends[i] for i in indices)
        if (
            begin < max(0, start - search_margin)
            or finish > end + search_margin
            or (not can_relocate and (begin >= end or finish <= start))
            or (begin >= start and finish <= end)
            or (left and self.max_ends[left - 1] > begin)
            or (right + 1 < len(self.starts) and self.starts[right + 1] < finish)
        ):
            return None
        return run

    def _displaced_censor_words(self, displayed, censored, start, end, *, stopped=False):
        if len(displayed) - len(censored) < 4:
            return None
        margin = 3000 if stopped else 6000
        max_cost = 2 if stopped else 1
        first = bisect_right(self.max_ends, start - margin)
        last = bisect_left(self.starts, end + margin)
        heard = [(token, index) for index in range(first, last) for token in self.tokens[index]]
        heard_tokens = [token for token, _ in heard]
        candidates = {}
        target_tokens = {displayed[position] for position in censored}
        for offset in range(len(heard)):
            for size in range(len(displayed) - max_cost, len(displayed) + max_cost + 1):
                window = heard_tokens[offset : offset + size]
                if len(window) != size or not target_tokens.issubset(window):
                    continue
                edits = SequenceMatcher(None, displayed, window, autojunk=False).get_opcodes()
                mapping = {
                    left + step: offset + right + step
                    for kind, left, finish, right, _ in edits
                    if kind == "equal"
                    for step in range(finish - left)
                }
                cost = sum(max(b - a, d - c) for kind, a, b, c, d in edits if kind != "equal")
                if (
                    cost > max_cost
                    or not censored <= mapping.keys()
                    or len(mapping) - len(censored) < 4
                    or (stopped and (0 not in mapping or len(displayed) - 1 not in mapping))
                ):
                    continue
                left = heard[min(mapping.values())][1]
                right = heard[max(mapping.values())][1]
                if any(
                    self.starts[index + 1] - self.ends[index] > SILENCE_FOR_NEW_SENTENCE for index in range(left, right)
                ):
                    continue
                if any(
                    self.starts[index] > self.ends[index]
                    or _is_transcribed_word_suspicious(self.words[index], self.language)
                    for index in range(left, right + 1)
                ):
                    continue
                targets = tuple(sorted({heard[mapping[position]][1] for position in censored}))
                begin, finish = self.starts[left], max(self.ends[left : right + 1])
                if stopped and (
                    begin < max(0, start - margin)
                    or finish > end + margin
                    or any(not self.tokens[index] for index in range(left, right + 1))
                    or (left and self.max_ends[left - 1] > begin)
                    or (right + 1 < len(self.starts) and self.starts[right + 1] < finish)
                    or any(self.starts[index] >= self.ends[index] for index in (*targets, left, right))
                ):
                    continue
                candidate = (cost, begin, finish)
                candidates[targets] = min(candidate, candidates.get(targets, candidate))
        if not candidates:
            return None
        best = min(candidate[0] for candidate in candidates.values())
        matches = [targets for targets, candidate in candidates.items() if candidate[0] == best]
        if len(matches) != 1:
            return None
        targets = matches[0]
        _, begin, finish = candidates[targets]
        if stopped:
            if (
                begin >= end
                or finish <= start
                or all(start <= self.starts[index] and self.ends[index] <= end for index in targets)
            ):
                return None
        elif any(self.starts[index] < end and self.ends[index] > start for index in targets):
            return None
        return targets, (begin, finish)

    def mute_event(self, events, index, text, censor_ranges, projected_speech, *, stopped):
        event = events[index]
        relocated = []
        spans = self.mute_spans(
            text, censor_ranges, event.start(), event.end(), projected_speech, stopped=stopped, relocated=relocated
        )
        if relocated:
            start, end = relocated[0]
            lower = events[index - 1].end() if index else 0
            upper = events[index + 1].start() if index + 1 < len(events) else max(event.end(), end)
            for neighbor in events[max(0, index - 1) : index] + events[index + 1 : index + 2]:
                if (
                    start < neighbor.end()
                    and neighbor.start() < end
                    and self.has_exact_dialogue(
                        neighbor.text(), neighbor.start(), neighbor.end(), trailing_ms=ASS_ANNOTATION_TAIL_MS
                    )
                ):
                    return [(event.start(), event.end())]
            if lower <= start < end <= upper:
                event.set_start(start)
                event.set_end(end)
        return spans

    def mute_spans(
        self,
        text,
        censor_ranges,
        start,
        end,
        projected_speech=None,
        *,
        stopped=False,
        matched_padding_ms=MATCHED_MUTE_PADDING_MS,
        relocated=None,
    ):
        fallback = [(start, end)]
        if not self.words or (not censor_ranges and not stopped):
            return fallback
        displayed, censored, unmatched_ranges = self._displayed_tokens(text, censor_ranges, DISPLAY_WORDS)
        edge_match = self._match_across_cue_edge(displayed, start, end, stopped=stopped)
        if stopped:
            if not censored or unmatched_ranges:
                return fallback
            if edge_match is None:
                # Fold accents in the clean caption context before tokenization strips
                # non-ASCII characters. Keep stop text and all source offsets intact.
                context = "".join(
                    char if any(left <= i < right for left, right in censor_ranges) else normalize("NFD", char)[0]
                    for i, char in enumerate(text)
                )
                displayed, censored, unmatched_ranges = self._displayed_tokens(context, censor_ranges, DISPLAY_WORDS)
                if not censored or unmatched_ranges:
                    return fallback
                recovered = self._displaced_censor_words(displayed, censored, start, end, stopped=True)
                if recovered:
                    _, speech = recovered
                    if relocated is not None:
                        relocated.append(speech)
                    return [speech]
                return fallback
            target_indices = {edge_match[position][1] for position in censored}
            if all(start <= self.starts[index] and self.ends[index] <= end for index in target_indices):
                return fallback
            left, right = edge_match[0][1], edge_match[-1][1]
            # A relocated cue may include the lead-in to its stop phrase. Avoid
            # extending across a separate clean word after the target.
            if self.starts[right] >= end and len(displayed) - 1 not in censored:
                return fallback
            return [(self.starts[left], max(self.ends[index] for _, index in edge_match))]
        if not censored or unmatched_ranges:
            return fallback

        heard = edge_match or [
            (token, index)
            for index in range(bisect_right(self.max_ends, start), bisect_left(self.starts, end))
            if self.ends[index] > start
            for token in self.tokens[index]
        ]

        def match_in_order(display, transcript):
            remaining = iter(transcript)
            return [
                next((position for position in remaining if heard[position][0] == token), None) for token in display
            ]

        # The earliest and latest complete matches bound every possible ordered match.
        earliest = match_in_order(displayed, range(len(heard)))
        if None in earliest and "$" in text and self.language in ("en", "eng", "en_US"):
            spoken_display, spoken_censored, unmatched = self._displayed_tokens(text, censor_ranges, MUTE_DISPLAY_WORDS)
            spoken_earliest = match_in_order(spoken_display, range(len(heard)))
            if spoken_censored and not unmatched and None not in spoken_earliest:
                displayed, censored, earliest = spoken_display, spoken_censored, spoken_earliest
        if None in earliest and self.language in ("en", "eng", "en_US") and len(displayed) == len(heard) + 1:
            spoken = [token for token, _ in heard]
            contractions = [
                i
                for i in sorted(censored)
                if 0 < i < len(heard) - 1
                and displayed[i + 1] in ("is", "has")
                and spoken[i] == displayed[i] + "'s"
                and displayed[:i] == spoken[:i]
                and displayed[i + 2 :] == spoken[i + 1 :]
            ]
            if len(contractions) == 1:
                # The expanded auxiliary has no independent timestamp.
                contraction = contractions[0]
                censored = {i if i <= contraction else i - 1 for i in censored}
                displayed = spoken
                earliest = list(range(len(heard)))
        latest = match_in_order(reversed(displayed), reversed(range(len(heard))))[::-1]
        displaced_words = None
        displaced_cue = None
        if any(earliest[position] is None for position in censored):
            recovered = self._displaced_censor_words(displayed, censored, start, end)
            if recovered:
                displaced_words, displaced_cue = recovered
        if displaced_words:
            masked_positions = set()
        elif None in earliest:
            # A single uncensored substitution still leaves a clear positional match.
            if len(displayed) != len(heard):
                if (
                    projected_speech
                    and 0 <= projected_speech[0] < projected_speech[1]
                    and any(earliest[i] is None for i in censored)
                ):
                    heard_tokens = {token for token, _ in heard}
                    if any(displayed[i] not in heard_tokens for i in censored):
                        return [projected_speech]
                return fallback
            differences = {i for i, (token, (spoken, _)) in enumerate(zip(displayed, heard)) if token != spoken}
            if len(differences) != 1 or differences & censored:
                return fallback
            masked_positions = censored
        elif any(earliest[i] != latest[i] for i in censored):
            return fallback
        else:
            masked_positions = {earliest[i] for i in censored}
        masked_words = set(displaced_words or ()) | {heard[position][1] for position in masked_positions}
        if any(index in masked_words and position not in masked_positions for position, (_, index) in enumerate(heard)):
            return fallback
        if any(
            self.starts[i] < 0
            or self.starts[i] > self.ends[i]
            or (
                self.starts[i] == self.ends[i]
                and not (
                    i - 1 in masked_words
                    and i + 1 in masked_words
                    and self.starts[i - 1] < self.ends[i - 1] == self.starts[i] == self.starts[i + 1]
                    and self.starts[i + 1] < self.ends[i + 1]
                )
            )
            or _is_transcribed_word_suspicious(self.words[i], self.language)
            for i in masked_words
        ):
            return fallback

        spans = []
        for _, run in groupby(enumerate(sorted(masked_words)), key=lambda pair: pair[1] - pair[0]):
            indices = [index for _, index in run]
            first = indices[0]
            mute_start = self.starts[first]
            word_duration = self.ends[first] - mute_start
            if word_duration <= 100:
                # Very short ASR timings can mark the end of a word and miss its onset.
                # Limit the lead-in and preserve the opening third of the preceding word.
                earliest_start = max(0 if displaced_words else start, mute_start - min(80, 160 - word_duration))
                if first:
                    previous_start = self.starts[first - 1]
                    previous_end = self.ends[first - 1]
                    if previous_end < mute_start:
                        earliest_start = max(earliest_start, previous_end)
                    else:
                        earliest_start = max(earliest_start, previous_start + (previous_end - previous_start) // 3)
                mute_start = min(mute_start, earliest_start)
            mute_end = max(self.ends[index] for index in indices)
            if matched_padding_ms > 0:
                # Additional padding may occupy gaps, including outside the aligned cue.
                previous_end = self.max_ends[first - 1] if first else 0
                following = indices[-1] + 1
                padded_end = mute_end + matched_padding_ms
                if following < len(self.starts):
                    padded_end = min(padded_end, self.starts[following])
                mute_start = min(mute_start, max(previous_end, 0, self.starts[first] - matched_padding_ms))
                mute_end = max(mute_end, padded_end)
            spans.append((mute_start, mute_end))
        if relocated is not None and displaced_cue is not None:
            relocated.append(displaced_cue)
        return spans


def get_allow_range(m: re.Match[str]) -> tuple[tuple[int, int], str]:
    original = m.string
    # print(f"get_allow_range(): original = {original}")
    begin = m.span(0)[0]
    end = m.span(0)[1]
    # print(f"get_allow_range(): begin = {begin}, end = {end}")
    while begin < (end - 1) and original[begin].isspace():
        begin += 1
    while begin < (end - 1) and original[end - 1].isspace():
        end -= 1
    # print(f"get_allow_range(): begin = {begin}, end = {end}")
    return (begin, end), original[begin:end]


PHRASE_FANCY_WORD_BREAKS = re.compile(r"([^\s^$]+)\s*", flags=re.IGNORECASE)
PHRASE_BEGINNING_MARKER = re.compile(r"[\^]")
PHRASE_STARTING_WORD_BREAK = re.compile(r".")
PHRASE_GROUPING = re.compile(r"\(")


def phrase_to_pattern(phrase):
    """
    Transforms a phrase, which is roughly a regex, into something that will match both SRT and ASS markup.
    """
    phrase_grouping = PHRASE_GROUPING.sub("(?:", phrase)
    phrase_fancy_word_breaks = PHRASE_FANCY_WORD_BREAKS.sub(r"(\1)" + WORD_BREAKS, phrase_grouping)
    phrase_beginning_marker = PHRASE_BEGINNING_MARKER.sub(NO_PREVIOUS_WORD, phrase_fancy_word_breaks)
    phrase_starting_word_break = PHRASE_STARTING_WORD_BREAK.sub(WORD_BREAKS, ".") + phrase_beginning_marker
    return phrase_starting_word_break


def phrase_list_accept_condition(e):
    e = e.strip()
    if len(e) == 0:
        return False
    return e[0] != "#"


def _tag_as_skipped(
    filename: str, tags_filename: str, input_info: dict, dry_run: bool, debug: bool, verbose: bool
) -> int:
    """
    Mark a file to skip the filter.
    :param filename:
    :param tags_filename:
    :param input_info:
    :return: CMD_RESULT_UNCHANGED or CMD_RESULT_MARKED
    """
    tags = input_info.get(constants.K_FORMAT, {}).get(constants.K_TAGS, {}).copy()
    if common.is_truthy(tags.get(constants.K_FILTER_SKIP)):
        # already marked
        return CMD_RESULT_UNCHANGED

    tags[constants.K_FILTER_SKIP] = "true"
    for key in [
        constants.K_FILTER_HASH,
        constants.K_FILTER_VERSION,
        constants.K_FILTER_STOPPED,
        constants.K_MUTE_CHANNELS,
    ]:
        if key in tags:
            del tags[key]
    if common.should_replace_media_title(input_info):
        tags[constants.K_MEDIA_TITLE] = common.get_media_title_from_filename(input_info)
    tags[constants.K_MEDIA_PROCESSOR] = constants.V_MEDIA_PROCESSOR
    common.write_mkv_tags(tags, tags_filename)
    if not dry_run and not debug:
        tools.mkvpropedit.run([filename, "--tags", f"global:{tags_filename}"])
    return CMD_RESULT_MARKED


def find_subtitle_element_idx_ge(time_ordinals: list[int], start: int) -> int:
    """
    Find leftmost element greater than or equal to x
    https://docs.python.org/3/library/bisect.html
    """
    i = bisect_left(time_ordinals, start)
    if i != len(time_ordinals):
        return i
    raise ValueError


def find_subtitle_element_idx_le(time_ordinals: list[int], start: int) -> int:
    """
    Find rightmost element less than or equal to x
    https://docs.python.org/3/library/bisect.html
    """
    i = bisect_right(time_ordinals, start)
    if i:
        return i - 1
    raise ValueError


SUBTITLE_TEXT_TO_PLAIN_REMOVE = re.compile(r"\[.*?]|\(\D.*?\)|\{.*?}|<.*?>")
SUBTITLE_TEXT_TO_PLAIN_WS = re.compile(r"\\[A-Za-z]|[,.?$!*&()\"-]|\W'|'\W|[\u007F-\uFFFF]")
SUBTITLE_TEXT_TO_PLAIN_SQUEEZE_WS = re.compile(r"\s+")
SUBTITLE_TEXT_TO_PLAIN_NUMBERS = re.compile(r"(\d+(?:\.\d+)?)")
SUBTITLE_TEXT_TO_PLAIN_ORDINALS = re.compile(r"(\d+)(?:st|nd|rd|th)")
SUBTITLE_TEXT_TO_PLAIN_CURRENCY = re.compile(r"\$([0-9]{1,3}(?:,?[0-9]{3})*(?:\.[0-9]+)?)")
SUBTITLE_TEXT_TO_PLAIN_ABBREV_DICT = {
    "dr.": "doctor",
    "mr.": "mister",
    "mrs.": "misses",
}
SUBTITLE_TEXT_TO_PLAIN_ABBREV_PATTERN = re.compile(
    "(" + "|".join(map(lambda e: e.replace(".", "[.]"), SUBTITLE_TEXT_TO_PLAIN_ABBREV_DICT.keys())) + ")",
    flags=re.IGNORECASE,
)


class TextToTranscribed(object):
    def __init__(self, pattern: re.Pattern, lang: str):
        self.pattern = pattern
        self.lang = lang

    def replacements(self, match: re.Match[str]) -> list[str]:
        return [match[0]]


class FancyQuotesTranscribed(TextToTranscribed):
    fancy_pattern = re.compile(r"[\u0060\u00B4\u2018\u2019\u201C\u201D]")

    def __init__(self, lang: str):
        super().__init__(self.fancy_pattern, lang)

    def replacements(self, match: re.Match[str]) -> list[str]:
        quote = match.group(0)
        if quote in "\u0060\u00b4\u2018\u2019":
            return ["'"]
        if quote in "\u201c\u201d":
            return ['"']
        return [quote]


class ConstantReplacementTranscribed(TextToTranscribed):
    def __init__(self, pattern: re.Pattern, lang: str, replacement: str):
        super().__init__(pattern, lang)
        self.replacement = [replacement]

    def replacements(self, match: re.Match[str]) -> list[str]:
        return self.replacement


class Num2WordsTranscribed(TextToTranscribed):
    def __init__(self, pattern: re.Pattern, lang: str, to: str):
        super().__init__(pattern, lang)
        self.to = to

    def replacements(self, match: re.Match[str]) -> list[str]:
        return [num2words(match.group(1), to=self.to, lang=self.lang)]


class CardinalNumTranscribed(TextToTranscribed):
    def __init__(self, lang: str):
        super().__init__(SUBTITLE_TEXT_TO_PLAIN_NUMBERS, lang)

    def replacements(self, match: re.Match[str]) -> list[str]:
        numbers = match.group(1).replace(",", "")
        results = [num2words(numbers, lang=self.lang)]
        if numbers.isdigit():
            if len(numbers) > 2:
                # use a word per digit, such as a spoken account number
                digits = [num2words(ch, lang=self.lang) for ch in numbers]
                results.append(" ".join(digits))
            if len(numbers) == 3:
                # Match numbers like "622" = "six twenty two"
                results.append(num2words(numbers[0], lang=self.lang) + " " + num2words(numbers[1:], lang=self.lang))
            if len(numbers) == 4:
                # Match numbers like "1822" = "eighteen twenty two"
                # results.append(num2words(numbers[0:1], lang=self.lang))
                # results.append(num2words(numbers[2:], lang=self.lang))
                results.append(num2words(numbers, to="year", lang=self.lang))

        return results


class CurrencyTranscribed(TextToTranscribed):
    def __init__(self, lang: str):
        super().__init__(SUBTITLE_TEXT_TO_PLAIN_CURRENCY, lang)

    def replacements(self, match: re.Match[str]) -> list[str]:
        result = num2words(match.group(1).replace(",", ""), to="currency", lang=self.lang)
        if "$" in match.group(0) and (self.lang in ["en", "eng"] or self.lang.endswith("_US")):
            result = result.replace("euro", "dollar")
        return [result]


class AbbreviationsTranscribed(TextToTranscribed):
    def __init__(self, lang: str):
        super().__init__(SUBTITLE_TEXT_TO_PLAIN_ABBREV_PATTERN, lang)

    def replacements(self, match: re.Match[str]) -> list[str]:
        abbrev = match.group(1).lower()
        return [abbrev, SUBTITLE_TEXT_TO_PLAIN_ABBREV_DICT[abbrev]]


class HomonymsTranscribed(TextToTranscribed):
    def __init__(self, lang: str):
        self._homonyms: dict[str, set[str]] = {}
        self.load_homonyms(lang)
        pattern = r"|".join(map(lambda e: r"\b" + e + r"\b", self._homonyms.keys()))
        super().__init__(re.compile(pattern), lang)

    def load_homonyms(self, lang: str):
        homonyms = loadtxt(
            os.path.join(os.path.dirname(common.__file__), f"../resources/homonyms-{lang}.txt"),
            dtype="str",
            delimiter="\xff",
            ndmin=1,
        )
        slang = loadtxt(
            os.path.join(os.path.dirname(common.__file__), f"../resources/slang-{lang}.txt"),
            dtype="str",
            delimiter="\xff",
            ndmin=1,
        )
        lines = concatenate((homonyms, slang))
        for line in filter(phrase_list_accept_condition, lines):
            words = set(filter(lambda e: len(e) > 0, map(lambda e: e.strip(), line.split(","))))
            if len(words) < 2:
                continue
            for word in words:
                if word in self._homonyms:
                    self._homonyms[word] = self._homonyms[word].union(words)
                else:
                    self._homonyms[word] = words

    def replacements(self, match: re.Match[str]) -> list[str]:
        word = match.group(0).lower()
        if word in self._homonyms:
            logger.debug("Found homonym %s : %s", word, self._homonyms[word])
            return list(self._homonyms[word])
        else:
            return [word]


TEXT_TO_TRANSCRIBED = [
    FancyQuotesTranscribed("en"),
    ConstantReplacementTranscribed(SUBTITLE_TEXT_TO_PLAIN_REMOVE, "en", ""),
    HomonymsTranscribed("en"),
    CurrencyTranscribed("en"),
    Num2WordsTranscribed(SUBTITLE_TEXT_TO_PLAIN_ORDINALS, "en", "ordinal"),
    CardinalNumTranscribed("en"),
    AbbreviationsTranscribed("en"),
    ConstantReplacementTranscribed(SUBTITLE_TEXT_TO_PLAIN_WS, "en", " "),
    ConstantReplacementTranscribed(SUBTITLE_TEXT_TO_PLAIN_SQUEEZE_WS, "en", " "),
]


def _subtitle_text_to_plain(text: str, lang="en") -> list[str]:
    """
    Clean up subtitle text to remove non-spoken markers
    remove [ Name ]
    remove ( Name )
    remove { ASS tags }
    replace "\\N" with " "
    remove '.' from abbreviations
    all lowercase to match closer to transcription
    squeeze whitespace to match closer to transcription
    numbers to text
    """
    results = [text]

    for transform in TEXT_TO_TRANSCRIBED:
        processing: list[tuple[str, int]] = [(result, 0) for result in results]
        processed = []
        while processing:
            current = processing.pop(0)
            match = transform.pattern.search(current[0], current[1])
            if match is None:
                processed.append(current[0])
            else:
                replacements = transform.replacements(match)
                if len(replacements) > 0:
                    for replacement in replacements:
                        replaced = current[0][0 : match.start(0)] + replacement + current[0][match.end(0) :]
                        processing.append((replaced, match.start(0) + len(replacement)))
                else:
                    processing.append((current[0], match.end(0)))
        results = processed

    results = list(set([result.lower().strip() for result in results]))
    results.sort()
    return results


def _is_transcribed_word_suspicious(event: SubRipItem, lang: str = "eng") -> bool:
    return _is_transcribed_word_ambiguous(event.text, lang) and event.duration.ordinal > 700


def _is_transcribed_word_ambiguous(word: str, lang: str = "eng") -> bool:
    return word in ["the", "in", "is", "an", "yeah", "that", "hm", "hmm", "to"]


def _transcribed_word_to_plain_tokens(word: str, lang="en") -> list[str]:
    plain = word.lower()
    plain = FancyQuotesTranscribed.fancy_pattern.sub(
        lambda match: FancyQuotesTranscribed(lang).replacements(match)[0], plain
    )
    plain = SUBTITLE_TEXT_TO_PLAIN_REMOVE.sub("", plain)
    plain = SUBTITLE_TEXT_TO_PLAIN_WS.sub(" ", plain)
    plain = SUBTITLE_TEXT_TO_PLAIN_SQUEEZE_WS.sub(" ", plain).strip()
    return plain.split()


ENG_VOWELS = ["a", "e", "i", "o", "u", "y"]


def _capitalize(text: str, language: str, spellchecker) -> str:
    if text in ["i", "dr", "dr.", "mr", "mr.", "mrs", "mrs.", "ms", "ms."]:
        return text.capitalize()
    if text.startswith("i'"):
        return text.capitalize()

    # single letters, probably abbreviation
    if len(text) == 1 and text not in ["a"]:
        return text.capitalize()
    # multiple periods, probably abbreviation
    if text.count(".") > 1:
        return text.upper()

    if spellchecker is None:
        return text
    if language is None:
        return text
    if spellchecker.spell(text):
        return text
    # short with adjacent constants, probably abbreviation
    if 2 <= len(text) <= 3 and text[0] not in ENG_VOWELS and text[1] not in ENG_VOWELS:
        return text.upper()
    return text.capitalize()


def _is_question(sentence: str, lang: str) -> bool:
    if not sentence:
        return False
    words = sentence.split()
    if len(words) == 0:
        return False
    return words[0].lower() in ["who", "what", "when", "where", "why", "how"]


def _add_punctuation(sentence: str, lang: str) -> str:
    if not sentence:
        return sentence
    if _is_question(sentence, lang):
        return sentence + "?"
    else:
        return sentence + "."


_LANG_TOOLS = {}
LTP_DOWNLOAD_VERSION = "6.6"


def _get_lang_tool(language: str) -> Union[None, language_tool_python.LanguageTool]:
    global _LANG_TOOLS
    lang_tool_lang = "en-US"
    # TODO: normalize language
    if language and not language.startswith("en"):
        if len(language) > 2:
            lang_tool_lang = language[0:2]
    if lang_tool_lang in _LANG_TOOLS:
        return _LANG_TOOLS[lang_tool_lang]
    try:
        if "LANGUAGE_TOOL_PORT" in os.environ:
            lang_tool = language_tool_python.LanguageTool(
                language=lang_tool_lang,
                remote_server=f"http://{os.environ.get('LANGUAGE_TOOL_HOST', '127.0.0.1')}:{os.environ['LANGUAGE_TOOL_PORT']}",
            )
        else:
            lang_tool = language_tool_python.LanguageTool(
                language=lang_tool_lang, language_tool_download_version=LTP_DOWNLOAD_VERSION
            )
            atexit.register(lambda: lang_tool.close())

        _LANG_TOOLS[lang_tool_lang] = lang_tool
        return lang_tool
    except Exception as e:
        logger.warning("language tool instantiation failure for %s: %s", lang_tool_lang, e)
        return None


def srt_words_to_sentences(words: list[SubRipItem], language: str, *, correct_text=True) -> list[SubRipItem]:
    """
    Collects words into "sentences". There may be multiple sentences per language rules, but we're calling
    sentences a collection of words.
    Use https://pypi.org/project/language-tool-python/ to correct assembled sentences.
    Guidelines:
    https://www.capitalcaptions.com/services/closed-captioning-services/closed-captioning-guidelines/
    - ... maximum 40 characters.
    - Maximum two lines.
    - Adult’s closed caption reading speed set to maximum 250 words per minute/20 characters per second.
    - Children’s closed caption reading speed set to maximum 200 words per minute/17 characters per second.
    - Minimum caption display time 1 second.
    - Maximum caption display time 8 seconds.
    - Caption timings should be set to sync exactly with the start and stop of audio.
    - Where caption timings need to be lengthened to allow for reading speed, extension time should be added after speech finishes and never before it starts.
    """
    chars_per_sentence = 40
    linebreaks_per_sentence = 2
    min_duration_ms = 1000
    max_duration_ms = 8000
    newline = "\n"
    words = list(filter(lambda e: not _is_transcribed_word_suspicious(e), words))
    has_punctuation = any(filter(lambda e: e.text[-1] in [".", "?", "!"], words))
    has_capitalization = any(filter(lambda e: e.text[0].isupper() and e.text[-1].islower(), words))
    logger.debug(f"has_punctuation = {has_punctuation}, has_capitalization = {has_capitalization}")
    sentences: list[SubRipItem] = []
    spellchecker = get_spell_checker(language) if correct_text else None
    s = None
    new_s = True
    for word in words:
        if _is_transcribed_word_suspicious(word, language):
            continue
        if s is not None:
            if has_punctuation:
                if word.text[0].isalpha() and not s.text.strip()[-1].isalpha():
                    new_s = True
            elif word.start.ordinal - s.end.ordinal > SILENCE_FOR_NEW_SENTENCE:
                s.text = _add_punctuation(s.text, language)
                new_s = True

            if (
                word.end.ordinal - s.start.ordinal > max_duration_ms
                and word.start.ordinal - s.end.ordinal > min_duration_ms
            ):
                s = None
            elif s.end.ordinal - s.start.ordinal > min_duration_ms:
                if len(s.text) + 1 + len(word.text) > chars_per_sentence * linebreaks_per_sentence:
                    s = None

        if s is None:
            if has_capitalization:
                text = word.text
            else:
                if new_s:
                    text = word.text.capitalize()
                else:
                    text = _capitalize(word.text, language, spellchecker)
            new_s = False

            s = SubRipItem(index=len(sentences), start=word.start, end=word.end, text=text)
            sentences.append(s)
        else:
            s.end = word.end
            if has_capitalization:
                word_capitalized = word.text
            else:
                word_capitalized = _capitalize(word.text, language, spellchecker)
            if s.text.endswith(newline):
                s.text = s.text + word_capitalized
            else:
                s.text = s.text + " " + word_capitalized

    if s is not None and not has_punctuation:
        s.text = _add_punctuation(s.text, language)

    if correct_text and not (has_capitalization and has_punctuation):
        lang_tool = _get_lang_tool(language)
        try:
            if lang_tool is not None:
                for sentence in sentences:
                    sentence.text = lang_tool.correct(sentence.text)
        except Exception as e:
            logger.warning("language tool failure: %s", e)

    for sentence in sentences:
        new_text = ""
        new_text_last_line_count = 0
        words = sentence.text.split()
        for word_idx, word in enumerate(words):
            is_last_word = word_idx == len(words) - 1
            if (
                not is_last_word
                and new_text_last_line_count > 0
                and new_text_last_line_count + 1 + len(word) > chars_per_sentence
            ):
                new_text = new_text + newline + word
                new_text_last_line_count = len(word)
            elif new_text:
                new_text = new_text + " " + word
                new_text_last_line_count += 1 + len(word)
            else:
                new_text = word
                new_text_last_line_count = len(word)
        sentence.text = new_text

    return sentences


class SubtitleAlignmentCandidate(NamedTuple):
    event_idx: int
    start_word_idx: int
    end_word_idx: int
    start_ms: int
    end_ms: int
    score: float
    ratio: int


class SubtitleAlignmentState(NamedTuple):
    last_word_idx: int
    score: float
    prev_idx: Union[int, None]
    candidate: Union[SubtitleAlignmentCandidate, None]


def subtitle_display_word_count(text: str) -> int:
    visible = re.sub(r"\{[^}]*\}|<[^>]*>", "", text)
    visible = re.sub(r"\\[Nnh]", " ", visible)
    return sum(any(character.isalnum() for character in token) for token in visible.split())


def subtitle_display_target_ms(word_count: int) -> int:
    return min(4000, max(1000, 300 * word_count))


def _subtitle_cues_changed(
    original: Union[AssFile, SubRipFile], updated: Union[AssFile, SubRipFile], timing_threshold_ms: int = 0
) -> bool:
    """Compare cue content and average start and end adjustments."""
    before = [event for _, event in subtitle.new_subtitle_file_facade(original).events()]
    after = [event for _, event in subtitle.new_subtitle_file_facade(updated).events()]
    if len(before) != len(after):
        return True
    start_adjustment = end_adjustment = 0
    for previous, current in zip(before, after):
        if previous.text() != current.text():
            return True
        start_adjustment += abs(previous.start() - current.start())
        end_adjustment += abs(previous.end() - current.end())
    return max(start_adjustment, end_adjustment) > timing_threshold_ms * len(before)


def extend_subtitle_display_times(
    subtitles: Union[AssFile, SubRipFile],
    word_counts: Optional[list[int]] = None,
    media_duration_ms: Optional[int] = None,
) -> None:
    """Pad rendered cues using the word counts captured before masking, if available."""
    events = [event for _, event in subtitle.new_subtitle_file_facade(subtitles).events()]
    if word_counts is None:
        word_counts = [subtitle_display_word_count(event.text()) for event in events]
    for index, (event, word_count) in enumerate(zip(events, word_counts)):
        if not word_count:
            continue
        target = event.start() + subtitle_display_target_ms(word_count)
        limit = events[index + 1].start() if index + 1 < len(events) else media_duration_ms
        end = min(target, limit) if limit is not None else target
        if end > event.end():
            event.set_end(end)


def fix_subtitle_audio_alignment(
    subtitle_inout: Union[AssFile, SubRipFile],
    words: SubRipFile,
    lang="en",
    should_add_new_events=True,
    filename: str = None,
    input_info: dict = None,
    projected_speech: Optional[dict[int, tuple[int, int]]] = None,
) -> tuple[bool, str]:
    """
    Fix subtitle timings by aligning subtitle events to transcribed words with a monotonic global match.

    The original subtitles remain the source of display text. Whisper words supply timing anchors and missing
    text only when the chosen alignment leaves transcribed words unclaimed between subtitle events.
    """
    max_offset_ms = 5000
    max_word_duration_ms = 10000
    max_candidate_silence_ms = SILENCE_FOR_NEW_SENTENCE * 2
    max_states = 250

    subtitle_facade = subtitle.new_subtitle_file_facade(subtitle_inout)
    # Whisper can stretch a single word across a long gap. Its end can then
    # push several otherwise valid DVR cues forward during overlap resolution.
    words_filtered = [
        word
        for word in words
        if word.duration.ordinal <= max_word_duration_ms and not _is_transcribed_word_suspicious(word, lang)
    ]
    if len(words_filtered) == 0:
        return False, (
            "Skipping subtitle audio alignment due to no valid transcribed words, "
            "confidence=n/a, max_offset_jump_ms=n/a"
        )
    logger.debug("Removed %i suspicious words from transcription", len(words) - len(words_filtered))

    events: list[subtitle.SubtitleElementFacade] = []
    original_range_ms: list[tuple[int, int]] = []
    original_duration_ms: list[int] = []
    for _, event in subtitle_facade.events():
        event.set_normalized_texts(_subtitle_text_to_plain(event.text()))
        events.append(event)
        original_range_ms.append((event.start(), event.end()))
        original_duration_ms.append(event.duration())

    if len(events) == 0:
        return False, ""

    words_start_ms = [word.start.ordinal for word in words_filtered]
    words_start_end_ms = [(word.start.ordinal, word.end.ordinal) for word in words_filtered]
    word_tokens = [_transcribed_word_to_plain_tokens(word.text, lang) for word in words_filtered]

    if filename:
        progress_task_name = filename + " "
    else:
        progress_task_name = ""
    align_progress = progress.progress(f"{progress_task_name}subtitle alignment", 0, 4)

    # Prefix count of gaps larger than the candidate silence limit, indexed
    # by first word index: silence_prefix[k] counts such gaps starting at
    # indices < k. A span's gaps are therefore an O(1) range subtraction.
    silence_prefix = [0]
    for silence_idx in range(len(words_filtered) - 1):
        gap_ms = words_filtered[silence_idx + 1].start.ordinal - words_filtered[silence_idx].end.ordinal
        silence_prefix.append(silence_prefix[-1] + (1 if gap_ms > max_candidate_silence_ms else 0))

    def candidate_has_large_silence(start_word_idx: int, end_word_idx: int) -> bool:
        if end_word_idx - start_word_idx < 2:
            return False
        return silence_prefix[end_word_idx - 1] - silence_prefix[start_word_idx] > 0

    # Spans are re-scored for neighbouring events whose ±5s windows overlap.
    # Cache the joined text and its tokens per word span so a span is built
    # once; the cached values are exactly what the uncached construction made.
    transcribed_span_cache: dict[tuple[int, int], tuple[str, tuple[str, ...]]] = {}

    def transcribed_span(start_word_idx: int, end_word_idx: int) -> tuple[str, tuple[str, ...]]:
        key = (start_word_idx, end_word_idx)
        cached = transcribed_span_cache.get(key)
        if cached is not None:
            return cached
        tokens: list[str] = []
        for word_idx in range(start_word_idx, end_word_idx):
            tokens.extend(word_tokens[word_idx])
        span = (" ".join(tokens), tuple(tokens))
        transcribed_span_cache[key] = span
        return span

    def normalized_transcribed_text(start_word_idx: int, end_word_idx: int) -> str:
        return transcribed_span(start_word_idx, end_word_idx)[0]

    def token_coverage(event_tokens: tuple[str, ...], candidate_tokens: tuple[str, ...]) -> float:
        if not event_tokens or not candidate_tokens:
            return 0.0
        matcher = SequenceMatcher(None, event_tokens, candidate_tokens, autojunk=False)
        matched = sum(block.size for block in matcher.get_matching_blocks())
        return (2.0 * matched) / (len(event_tokens) + len(candidate_tokens))

    # Normalized variants are re-split for every candidate of an event, and
    # their word count is recomputed per candidate. Cache both while the
    # candidate lists are being built; normalized texts do not change then.
    event_match_cache: dict[int, tuple[tuple[tuple[str, tuple[str, ...]], ...], int]] = {}

    def event_match_variants(event_idx: int) -> tuple[tuple[tuple[str, tuple[str, ...]], ...], int]:
        cached = event_match_cache.get(event_idx)
        if cached is not None:
            return cached
        variants = tuple((text, tuple(text.split())) for text in events[event_idx].normalized_texts())
        word_count = max((len(tokens) for _, tokens in variants), default=0)
        cached = (variants, word_count)
        event_match_cache[event_idx] = cached
        return cached

    def best_event_text_match(
        variants: tuple[tuple[str, tuple[str, ...]], ...], candidate_text: str, candidate_tokens: tuple[str, ...]
    ) -> tuple[int, float]:
        # The best variant is the lexicographic maximum of (ratio, coverage),
        # so it is the maximum ratio and, among ratio ties, the maximum
        # coverage. Coverage -- the expensive SequenceMatcher pass -- is
        # therefore computed only for ratio-maximal variants, which gives
        # the same result as scoring every variant.
        scored = [(fuzz.ratio(text, candidate_text), tokens) for text, tokens in variants]
        best_ratio = max((ratio for ratio, _ in scored), default=0)
        best_coverage = max(
            (token_coverage(tokens, candidate_tokens) for ratio, tokens in scored if ratio == best_ratio), default=0.0
        )
        return best_ratio, best_coverage

    def candidate_score(
        event_idx: int, start_word_idx: int, end_word_idx: int
    ) -> Union[SubtitleAlignmentCandidate, None]:
        if start_word_idx >= end_word_idx:
            return None
        if end_word_idx > len(words_filtered):
            return None
        if candidate_has_large_silence(start_word_idx, end_word_idx):
            return None

        candidate_text, candidate_tokens = transcribed_span(start_word_idx, end_word_idx)
        if not candidate_text:
            return None
        variants, event_word_count = event_match_variants(event_idx)
        ratio, coverage = best_event_text_match(variants, candidate_text, candidate_tokens)
        candidate_word_count = end_word_idx - start_word_idx
        if event_word_count <= 2:
            if ratio < 88 or coverage < 0.75:
                return None
        elif ratio < 70 and coverage < 0.60:
            return None

        start_ms = words_filtered[start_word_idx].start.ordinal
        end_ms = words_filtered[end_word_idx - 1].end.ordinal
        original_duration = max(1, min(original_duration_ms[event_idx], max(5000, event_word_count * 650)))
        start_distance_ms = abs(start_ms - original_range_ms[event_idx][0])
        end_distance_ms = abs(end_ms - (original_range_ms[event_idx][0] + original_duration))
        if start_distance_ms > max_offset_ms and end_distance_ms > max_offset_ms:
            return None

        word_count_penalty = abs(candidate_word_count - event_word_count) * 1.75
        # Give candidates that cover both phrase edges preference over a shorter
        # candidate that drops the opening or closing word.
        covers_edges = any(
            tokens[:1] == candidate_tokens[:1] and tokens[-1:] == candidate_tokens[-1:] for _, tokens in variants
        )
        score = ratio + (coverage * 35.0) - word_count_penalty + (3.0 if covers_edges else 0.0)
        if score < 80:
            return None
        # Use timing to break close matches without letting a moved cue make
        # a weak textual match eligible on the next pass.
        return SubtitleAlignmentCandidate(
            event_idx=event_idx,
            start_word_idx=start_word_idx,
            end_word_idx=end_word_idx,
            start_ms=start_ms,
            end_ms=end_ms,
            score=score - start_distance_ms / 10000.0,
            ratio=ratio,
        )

    def build_candidates_for_event(event_idx: int) -> list[SubtitleAlignmentCandidate]:
        event = events[event_idx]
        if event.is_sound_effect() or event.is_normalized_text_blank() or "♪" in event.text():
            return []

        word_count = event.get_normalized_word_count()
        min_words = max(1, floor(word_count * 0.55))
        max_words = max(min_words, ceil(word_count * 1.65) + 2)
        search_start_ms = max(0, event.start() - max_offset_ms)
        search_end_ms = event.start() + max_offset_ms
        start_idx = bisect_left(words_start_ms, search_start_ms)
        end_idx = bisect_right(words_start_ms, search_end_ms)

        candidates: dict[tuple[int, int], SubtitleAlignmentCandidate] = {}
        for word_idx in range(start_idx, end_idx):
            for word_len in range(min_words, max_words + 1):
                candidate = candidate_score(event_idx, word_idx, word_idx + word_len)
                if candidate is not None:
                    key = (candidate.start_word_idx, candidate.end_word_idx)
                    if key not in candidates or candidate.score > candidates[key].score:
                        candidates[key] = candidate

        result = list(candidates.values())
        result.sort(key=lambda e: (e.score, -abs(e.start_ms - event.start())), reverse=True)
        return result[:18]

    candidate_lists = [build_candidates_for_event(event_idx) for event_idx in range(len(events))]
    align_progress.progress(1)

    is_ripped = common.is_ripped_from_media(input_info)
    if is_ripped:
        selected_candidates: list[Union[SubtitleAlignmentCandidate, None]] = [None] * len(events)
    else:
        states: list[SubtitleAlignmentState] = [SubtitleAlignmentState(-1, 0.0, None, None)]
        layers: list[list[SubtitleAlignmentState]] = []

        for event_idx, event_candidates in enumerate(candidate_lists):
            next_states: list[SubtitleAlignmentState] = []
            for state_idx, state in enumerate(states):
                next_states.append(SubtitleAlignmentState(state.last_word_idx, state.score, state_idx, None))
                for candidate in event_candidates:
                    if candidate.start_word_idx < state.last_word_idx:
                        continue
                    next_states.append(
                        SubtitleAlignmentState(
                            candidate.end_word_idx, state.score + candidate.score, state_idx, candidate
                        )
                    )

            best_by_last_word: dict[int, SubtitleAlignmentState] = {}
            for state in next_states:
                previous = best_by_last_word.get(state.last_word_idx)
                if previous is None or state.score > previous.score:
                    best_by_last_word[state.last_word_idx] = state
            states = sorted(best_by_last_word.values(), key=lambda e: e.score, reverse=True)[:max_states]
            layers.append(states)

        selected_candidates = [None] * len(events)
        if layers:
            best_state_idx = max(range(len(states)), key=lambda idx: states[idx].score)
            for event_idx in range(len(layers) - 1, -1, -1):
                state = layers[event_idx][best_state_idx]
                selected_candidates[event_idx] = state.candidate
                best_state_idx = state.prev_idx if state.prev_idx is not None else 0

    align_progress.progress(2)

    original_texts = [event.text() for event in events]
    display_matches = [
        [match for match in DISPLAY_WORDS.finditer(text) if match.lastgroup == "word"] for text in original_texts
    ]
    displayed_tokens = [
        [token for match in matches for token in _transcribed_word_to_plain_tokens(match[0], lang)]
        for matches in display_matches
    ]
    # All-caps captions have lost the capitalization that identifies names.
    # Repeated adjacent content words provide a conservative substitute.
    grammatical_words = frozenset(
        "a an and as at but by for from in is it of on or that the this to was when with".split()
    )
    content_pairs = Counter(
        pair for tokens in displayed_tokens for pair in zip(tokens, tokens[1:]) if grammatical_words.isdisjoint(pair)
    )
    previous_word_by_id = {id(word): previous for previous, word in zip(words, words[1:])}
    raw_word_index = {id(word): index for index, word in enumerate(words)}
    claimed = set()
    anchored_starts = {}
    anchored_ends = {}
    dialogue_word_counts = {}
    matched_word_counts = {}
    for event_idx, candidate in enumerate(selected_candidates):
        event = events[event_idx]
        matches = display_matches[event_idx]
        displayed = displayed_tokens[event_idx]
        if displayed and "♪" not in event.text():
            dialogue_word_counts[event_idx] = len(displayed)
        if candidate is None:
            continue
        recognized = []
        for word_idx in range(candidate.start_word_idx, candidate.end_word_idx):
            recognized.extend((token, word_idx) for token in word_tokens[word_idx])
        heard = [token for token, _ in recognized]
        blocks = SequenceMatcher(None, displayed, heard, autojunk=False).get_matching_blocks()[:-1]
        if not blocks:
            continue
        matched_word_counts[event_idx] = sum(block.size for block in blocks)
        first, last = blocks[0], blocks[-1]
        first_word = recognized[first.b][1]
        last_word = recognized[last.b + last.size - 1][1]
        for block in blocks:
            claimed.update(word_idx for _, word_idx in recognized[block.b : block.b + block.size])

        start, end = original_range_ms[event_idx]
        if not event.has_beginning_sound_effect():
            if first.a == 0:
                start = words_start_end_ms[first_word][0]
                anchored_starts[event_idx] = start
            elif first.a == 1:
                # An ambiguous word rejected for matching can still mark a boundary
                # when it immediately leads into a securely matched phrase.
                previous = previous_word_by_id.get(id(words_filtered[first_word]))
                if (
                    previous is not None
                    and _is_transcribed_word_suspicious(previous, lang)
                    and _transcribed_word_to_plain_tokens(previous.text, lang) == displayed[:1]
                    and 0 <= words_start_end_ms[first_word][0] - previous.end.ordinal <= 120
                    and previous.duration.ordinal <= 1200
                ):
                    start = previous.start.ordinal
                    anchored_starts[event_idx] = start
        matched_end = words_start_end_ms[last_word][1]
        missing_suffix = len(displayed) - last.a - last.size
        if not missing_suffix:
            anchored_ends[event_idx] = matched_end
        if not missing_suffix or end - start > 10000:
            end = matched_end
        elif missing_suffix == 1 and last_word + 1 < len(words_filtered):
            following_start, following_end = words_start_end_ms[last_word + 1]
            if 0 <= following_start - matched_end <= 400 and following_end - following_start <= 900:
                end = max(end, following_end)
        if missing_suffix:
            end = max(end, matched_end + min(1200, missing_suffix * 300))
        if start < end:
            event.set_start(start)
            event.set_end(end)

        if (
            should_add_new_events
            and len(displayed) == len(matches)
            and len(displayed) == sum(block.size for block in blocks)
        ):
            text = event.text()
            for left, right in reversed(list(zip(blocks, blocks[1:]))):
                left_end = left.b + left.size
                if left.a + left.size != right.a or left_end == right.b:
                    continue
                left_word = recognized[left_end - 1][1]
                right_word = recognized[right.b][1]
                if not 1 <= right_word - left_word - 1 <= 2:
                    continue
                prefix_end = matches[right.a - 1].end()
                position = matches[right.a].start()
                if not text[prefix_end:position].isspace():
                    continue
                neighbors = displayed[right.a - 1 : right.a + 1]
                inserted_tokens = [token for idx in range(left_word + 1, right_word) for token in word_tokens[idx]]
                # Matching can leave a short restart between two anchors
                # ("a, ooh, a little"). Keep the DVR wording in that case.
                if not inserted_tokens or not set(neighbors).isdisjoint(inserted_tokens):
                    continue
                if original_texts[event_idx].isupper():
                    if content_pairs[tuple(neighbors)] > 1:
                        continue
                elif grammatical_words.isdisjoint(neighbors) and all(
                    match[0].istitle() for match in matches[right.a - 1 : right.a + 1]
                ):
                    continue
                added = " ".join(words_filtered[idx].text for idx in range(left_word + 1, right_word))
                text = text[:position] + added + " " + text[position:]
                claimed.update(range(left_word + 1, right_word))
            if text != event.text():
                event.set_text(text)

    # Resolve overlaps before finding free time for recovered speech.
    for index, event in enumerate(events):
        if index:
            previous = events[index - 1]
            previous_original_start, previous_original_end = original_range_ms[index - 1]
            original_start, original_end = original_range_ms[index]
            preceding_end = events[index - 2].end() if index > 1 else 0
            if (
                index not in anchored_starts
                and index not in anchored_ends
                and dialogue_word_counts.get(index, 0) >= 3
                and previous.start() - previous_original_start >= 2000
                and previous.end() > event.start()
                and event.end() - previous.end() < 100
                and preceding_end <= previous_original_start < previous_original_end <= original_start < original_end
            ):
                # A late match for the previous cue can consume an entire cue
                # with no usable Words evidence. Restore both DVR intervals.
                previous.set_start(previous_original_start)
                previous.set_end(previous_original_end)
                event.set_start(original_start)
                event.set_end(original_end)
            if previous.end() > event.start():
                if index in anchored_starts and index - 1 not in anchored_ends and previous.start() < event.start():
                    previous.set_end(event.start())
                else:
                    event.set_start(previous.end())
        if event.end() <= event.start():
            event.set_end(event.start() + 1)

    # Redistribute dialogue that overlap repair squeezed against nearby anchors.
    unanchored = (
        index
        for index in range(len(events))
        if dialogue_word_counts.get(index) and index not in anchored_starts and index not in anchored_ends
    )
    for _, group in groupby(enumerate(unanchored), key=lambda pair: pair[1] - pair[0]):
        indices = [index for _, index in group]
        first, last = indices[0], indices[-1]
        if first == 0 or last + 1 == len(events):
            continue
        left, right = first - 1, last + 1
        if left not in anchored_ends and left not in anchored_starts:
            continue
        start = events[left].end()
        offset = events[left].end() - original_range_ms[left][1]
        if right in anchored_starts:
            end = events[right].start()
        else:
            end = min(events[right].start(), original_range_ms[last][1] + offset)
        if end - start < len(indices):
            continue
        if original_range_ms[right][0] - original_range_ms[left][1] > 20000:
            continue
        if min(events[index].duration() for index in indices) >= 200:
            continue
        targets = [subtitle_display_target_ms(subtitle_display_word_count(events[index].text())) for index in indices]
        total = sum(targets)
        available = end - start
        cursor = start
        remaining = total
        weight = 0
        original_left = original_range_ms[left][1]
        original_right = original_range_ms[right][0]
        right_offset = end - original_right if right in anchored_starts else offset
        for order, (index, target) in enumerate(zip(indices, targets)):
            remaining -= target
            if available >= total:
                original_start = original_range_ms[index][0]
                fraction = min(1, max(0, (original_start - original_left) / max(1, original_right - original_left)))
                estimated_start = (
                    cursor if order == 0 else original_start + round(offset + fraction * (right_offset - offset))
                )
                projected_start = min(max(cursor, estimated_start), end - remaining - target)
                cursor = projected_start + target
            else:
                projected_start = cursor
                weight += target
                cursor = start + order + 1 + (available - len(indices)) * weight // total
            events[index].set_start(projected_start)
            events[index].set_end(cursor)
            if projected_speech is not None:
                speech_end = min(cursor, projected_start + original_duration_ms[index])
                if speech_end > projected_start:
                    projected_speech[id(events[index].event)] = (projected_start, speech_end)

    align_progress.progress(3)
    new_events_count = 0
    if should_add_new_events:
        for index in range(1, len(events)):
            event = events[index]
            candidate = selected_candidates[index]
            displayed = displayed_tokens[index]
            if (
                candidate is None
                or len(displayed) < 4
                or index not in anchored_starts
                or index not in anchored_ends
                or event.has_beginning_sound_effect()
                or not original_texts[index][:1].islower()
            ):
                continue
            right = bisect_left(words_start_ms, anchored_starts[index])
            if (
                not 4 <= right < candidate.end_word_idx
                or words_start_end_ms[right][0] != event.start()
                or normalized_transcribed_text(right, candidate.end_word_idx) != " ".join(displayed)
            ):
                continue
            previous = events[index - 1]
            left = right
            while left > 0:
                word = words_filtered[left - 1]
                following = words_filtered[left]
                if (
                    left - 1 in claimed
                    or not word_tokens[left - 1]
                    or word.start.ordinal < previous.end()
                    or not 40 <= word.duration.ordinal <= 900
                    or not 0 <= following.start.ordinal - word.end.ordinal <= 120
                    or raw_word_index[id(word)] + 1 != raw_word_index[id(following)]
                    or word.text.rstrip().endswith((".", "?", "!"))
                ):
                    break
                left -= 1
            first = words_filtered[left]
            previous_word = previous_word_by_id.get(id(first))
            if (
                not 4 <= right - left <= 12
                or not original_range_ms[index][0] <= first.start.ordinal < original_range_ms[index][1]
                or not first.text[0].isupper()
                or (
                    previous_word is not None
                    and first.start.ordinal - previous_word.end.ordinal < SILENCE_FOR_NEW_SENTENCE
                )
            ):
                continue
            # Words already present in the preceding caption can be unclaimed
            # when that caption has weak alignment. Avoid repeating them.
            prefix_tokens = [token for tokens in word_tokens[left:right] for token in tokens]
            previous_tokens = displayed_tokens[index - 1]
            previous_pairs = set(zip(previous_tokens, previous_tokens[1:]))
            if any(
                pair in previous_pairs and grammatical_words.isdisjoint(pair)
                for pair in zip(prefix_tokens, prefix_tokens[1:])
            ):
                continue
            # Leave the captioned tail and its line breaks intact.
            prefix = " ".join(word.text for word in words_filtered[left:right])
            event.set_text(prefix + "\n" + event.text())
            event.set_normalized_texts(_subtitle_text_to_plain(event.text()))
            event.set_start(first.start.ordinal)
            anchored_starts[index] = first.start.ordinal
            claimed.update(range(left, right))

        # An overlong word can corroborate a missing lead-in when its onset
        # matches the single-word DVR cue and follows a clean run of speech.
        overlong_words = defaultdict(list)
        for word in words:
            if word.duration.ordinal > max_word_duration_ms:
                tokens = _transcribed_word_to_plain_tokens(word.text, lang)
                if len(tokens) == 1:
                    overlong_words[tokens[0]].append(word.start.ordinal)
        for index in range(1, len(events) - 1):
            event = events[index]
            previous, following = events[index - 1], events[index + 1]
            displayed = displayed_tokens[index]
            if (
                len(displayed) != 1
                or selected_candidates[index] is not None
                or index + 1 in anchored_starts
                or index + 1 in anchored_ends
                or index - 1 not in anchored_ends
            ):
                continue
            onsets = [
                start for start in overlong_words.get(displayed[0], ()) if 0 < start - event.start() <= max_offset_ms
            ]
            if len(onsets) != 1:
                continue
            onset = onsets[0]
            left = bisect_left(words_start_ms, previous.end())
            right = bisect_left(words_start_ms, onset, lo=left)
            end = onset + 600
            if (
                right - left < 4
                or onset - previous.end() > 4000
                or any(i in claimed or not word_tokens[i] for i in range(left, right))
                or candidate_has_large_silence(left, right)
                or not 0 <= onset - words_filtered[right - 1].end.ordinal <= 120
                or following.end() - end < 600
            ):
                continue
            prefix = " ".join(word.text for word in words_filtered[left:right])
            event.set_text(prefix + " " + event.text())
            event.set_normalized_texts(_subtitle_text_to_plain(event.text()))
            event.set_start(words_start_ms[left])
            event.set_end(end)
            following.set_start(max(end, following.start()))
            claimed.update(range(left, right))

        music_annotation = re.compile(r"\s*(?:\[[^\]]*\bmusic\b[^\]]*]|\([^)]*\bmusic\b[^)]*\))\s*", re.IGNORECASE)
        music_cues = {index for index, event in enumerate(events) if music_annotation.fullmatch(event.text())}
        rejected_music_runs = {}
        for index, event in enumerate(events):
            if index not in music_cues:
                continue
            next_start = events[index + 1].start() if index + 1 < len(events) else sys.maxsize
            start_idx = bisect_left(words_start_ms, event.start())
            limit = min(event.end() + 1200, next_start)
            end_idx = bisect_left(words_start_ms, limit, lo=start_idx)
            run = [
                word_idx
                for word_idx in range(start_idx, end_idx)
                if word_tokens[word_idx] and word_idx not in claimed and words_start_end_ms[word_idx][1] <= limit
            ]
            if (
                len(run) < 3
                or run[-1] - run[0] + 1 != len(run)
                or words_start_end_ms[run[0]][0] >= event.end()
                or candidate_has_large_silence(run[0], run[-1] + 1)
            ):
                continue
            # Repetition with collapsed word timings is weak evidence of speech over music.
            if (
                len(word_tokens[run[0]]) == 1
                and all(word_tokens[word_idx] == word_tokens[run[0]] for word_idx in run)
                and sum(words_filtered[word_idx].duration.ordinal <= 40 for word_idx in run) >= 2
            ):
                rejected_music_runs[index] = run[0]
                continue
            sentences = srt_words_to_sentences([words_filtered[word_idx] for word_idx in run], lang, correct_text=False)
            event.set_text(event.text() + "\n" + " ".join(sentence.text.replace("\n", " ") for sentence in sentences))
            event.set_end(max(event.end(), words_start_end_ms[run[-1]][1]))
            event.set_normalized_texts(_subtitle_text_to_plain(event.text()))
            claimed.update(run)

        gap_index = 0
        runs = []
        run = []
        previous_word = None
        for word_idx, word in enumerate(words_filtered):
            while gap_index < len(events) and events[gap_index].end() <= word.start.ordinal:
                gap_index += 1
            gap_start = events[gap_index - 1].end() if gap_index else 0
            gap_end = events[gap_index].start() if gap_index < len(events) else sys.maxsize
            short_internal_gap = gap_index > 0 and gap_end - gap_start < 8000
            available = (
                word_idx not in claimed
                and gap_start <= word.start.ordinal
                and word.end.ordinal <= gap_end
                and bool(word_tokens[word_idx])
                and (not short_internal_gap or word.duration.ordinal <= SILENCE_FOR_NEW_SENTENCE)
            )
            if run and (
                not available
                or run[-1][0] != gap_index
                or word.start.ordinal - previous_word.end.ordinal > SILENCE_FOR_NEW_SENTENCE
            ):
                runs.append(run)
                run = []
            if available:
                run.append((gap_index, word, word_idx))
            previous_word = word
        if run:
            runs.append(run)

        for run in runs:
            gap_index = run[0][0]
            run_words = [word for _, word, _ in run]
            if any(index in claimed for _, _, index in run) or (
                gap_index and run_words[0].start.ordinal < events[gap_index - 1].end()
            ):
                continue
            rejected_start = rejected_music_runs.get(gap_index)
            if (
                rejected_start is not None
                and gap_index - 1 in music_cues
                and words_start_ms[rejected_start] - run_words[0].start.ordinal <= 2 * max_offset_ms
                and words_start_ms[rejected_start] - run_words[-1].end.ordinal <= max_offset_ms
                and all(word_tokens[word_idx] == word_tokens[rejected_start] for _, _, word_idx in run)
            ):
                # Do not recover the lead-in to the same repeated artifact between music cues.
                continue
            following_index = run[-1][2] + 1
            shifted = []
            gap_start = events[gap_index - 1].end() if gap_index else run_words[0].start.ordinal
            if (
                gap_index < len(events)
                and len(run_words) >= 6
                and events[gap_index].start() - gap_start >= 8000
                and not run_words[-2].text.rstrip().endswith((".", "?", "!"))
                and not run_words[-1].text.rstrip().endswith((".", "?", "!"))
            ):
                boundary = events[gap_index].start()
                continuation = []
                tail_end = run_words[-1].end.ordinal
                for word_index in range(following_index, len(words_filtered)):
                    word = words_filtered[word_index]
                    if (
                        word_index in claimed
                        or not word_tokens[word_index]
                        or word.start.ordinal - tail_end > 250
                        or word.end.ordinal > boundary + 2500
                    ):
                        break
                    continuation.append(word)
                    tail_end = word.end.ordinal
                    if word.text.rstrip().endswith((".", "?", "!")):
                        break
                if (
                    continuation
                    and tail_end > boundary
                    and continuation[-1].text.rstrip().endswith((".", "?", "!"))
                    and all(
                        not tokens
                        for tokens in word_tokens[
                            bisect_left(words_start_ms, tail_end) : bisect_left(words_start_ms, tail_end + 5000)
                        ]
                    )
                ):
                    # This sentence crosses into an unanchored DVR passage.
                    # Move only the adjacent cues that need room, as a group.
                    drift = tail_end - boundary
                    for index in range(gap_index, len(events)):
                        event = events[index]
                        if shifted and event.start() >= shifted[-1].end() + drift:
                            break
                        if selected_candidates[index] is not None or not displayed_tokens[index]:
                            shifted.clear()
                            break
                        shifted.append(event)
                    if shifted:
                        run_words.extend(continuation)
            if (
                not shifted
                and len(run_words) >= 3
                and 0 < gap_index < len(events)
                and following_index < len(words_filtered)
            ):
                previous_word, tail = run_words[-2:]
                following_word = words_filtered[following_index]
                boundary = events[gap_index].start()
                if (
                    previous_word.text.rstrip().endswith((".", "?", "!"))
                    and tail.text.isalpha()
                    and 0 <= boundary - tail.end.ordinal <= 250
                    and 0 <= following_word.start.ordinal - tail.end.ordinal <= 250
                    and following_word.end.ordinal > boundary
                ):
                    # A new sentence starts in the gap but continues underneath
                    # the next caption. Keep the complete sentence before it.
                    run_words.pop()
            if len(run_words) < 2 or run_words[-1].end.ordinal - run_words[0].start.ordinal < 500:
                continue
            if (
                len(run_words) >= 4
                and run_words[0].text.endswith("...")
                and run_words[1].duration.ordinal >= 2500
                and _transcribed_word_to_plain_tokens(run_words[0].text, lang)
                == _transcribed_word_to_plain_tokens(run_words[1].text, lang)
            ):
                # Discard a stretched, repeated lead-in while keeping the
                # rest of the speech run available for recovery.
                run_words = run_words[2:]
            if (
                not shifted
                and len(run_words) >= 6
                and run_words[0].text.endswith("...")
                and run_words[1].text.startswith("...")
            ):
                before = previous_word_by_id.get(id(run_words[0]))
                after_index = raw_word_index[id(run_words[-1])] + 1
                if (
                    before is not None
                    and run_words[0].start.ordinal - before.end.ordinal > max_word_duration_ms
                    and after_index < len(words)
                    and words[after_index].duration.ordinal > max_word_duration_ms
                    and 0 <= words[after_index].start.ordinal - run_words[-1].end.ordinal <= 120
                ):
                    # Paired ellipses can mark an isolated false opening in
                    # an ASR segment bracketed by unreliable timing.
                    run_words = run_words[1:]
            if (
                len(run_words) <= 4
                and run_words[0].duration.ordinal <= 20
                and run_words[-1].end.ordinal - run_words[0].start.ordinal <= 1500
            ):
                before = previous_word_by_id.get(id(run_words[0]))
                if (
                    before is not None
                    and before.duration.ordinal > max_word_duration_ms
                    and before.end.ordinal == run_words[0].start.ordinal
                ):
                    # A short tail at the endpoint of a discarded stretched
                    # word has no independent onset to support recovery.
                    continue
            word_durations = [word.duration.ordinal for word in run_words]
            # Unsupported text in a gap needs usable word timing. Whisper may
            # bunch many words onto one instant or stretch a short fragment.
            if (
                (len(run_words) >= 4 and sum(duration <= 20 for duration in word_durations) * 2 >= len(run_words))
                or (len(run_words) == 2 and min(word_durations) <= 20 and sum(word_durations) < 1000)
                or (len(run_words) <= 4 and max(word_durations) > 4000)
            ):
                continue
            if 0 < gap_index < len(events):
                gap_duration = events[gap_index].start() - events[gap_index - 1].end()
                original_gap = original_range_ms[gap_index][0] - original_range_ms[gap_index - 1][1]
                shortened_overlong_cue = (
                    original_duration_ms[gap_index - 1] > 10000
                    and events[gap_index - 1].duration() <= 10000
                    and gap_duration >= 8000
                )
                duration = run_words[-1].end.ordinal - run_words[0].start.ordinal
                after_previous = run_words[0].start.ordinal - events[gap_index - 1].end()
                if (
                    gap_duration < 2500
                    or (gap_duration < 4000 and len(run_words) < 3)
                    or (original_gap < 2500 and not shortened_overlong_cue)
                    or (gap_duration < 8000 and events[gap_index].start() - run_words[-1].end.ordinal < 250)
                    or (duration < 2000 and after_previous < 750)
                ):
                    continue
            run_tokens = [token for word in run_words for token in _transcribed_word_to_plain_tokens(word.text, lang)]
            # A brief fragment detached from the last caption has no later
            # caption to corroborate it. Keep nearby replies and longer passages.
            if (
                gap_index == len(events)
                and len(run_tokens) < 4
                and run_words[0].start.ordinal - events[-1].end() >= 8000
            ):
                continue
            # A partial alignment can claim just the opening of a question.
            # A short DVR-only reply can sit between it and the unclaimed tail.
            duplicate = False
            first_word_index = run[0][2]
            adjacent_to_claim = (
                first_word_index - 1 in claimed
                and 0 <= run_words[0].start.ordinal - words_start_end_ms[first_word_index - 1][1] <= 120
            )
            nearby_cues = range(max(0, gap_index - 2), gap_index) if adjacent_to_claim else ()
            for index in nearby_cues:
                anchor = anchored_starts.get(index)
                if anchor is None and index + 1 < gap_index:
                    anchor = anchored_starts.get(index + 1)
                if anchor is None or not 0 <= run_words[0].start.ordinal - anchor <= SILENCE_FOR_NEW_SENTENCE:
                    continue
                match = SequenceMatcher(None, displayed_tokens[index], run_tokens, autojunk=False).find_longest_match()
                if match.size >= 3 and 2 * match.size > len(run_tokens):
                    duplicate = True
                    break
            if duplicate:
                continue
            if (
                gap_index
                and not shifted
                and len(run_tokens) >= 3
                and sum(duration >= SILENCE_FOR_NEW_SENTENCE for duration in word_durations) >= 2
            ):
                previous_index = gap_index - 1
                previous_tokens = displayed_tokens[previous_index]
                previous_end = anchored_ends.get(previous_index)
                missing_tokens = previous_tokens[len(run_tokens) :]
                # Include the raw continuation, which can contain words
                # already filtered out for unreliable duration.
                tail_start = raw_word_index[id(run_words[-1])] + 1
                tail = words[tail_start : tail_start + len(missing_tokens)]
                if (
                    previous_end is not None
                    and 0 <= run_words[0].start.ordinal - previous_end <= 45000
                    and missing_tokens
                    and previous_tokens[: len(run_tokens)] == run_tokens
                    and len(tail) == len(missing_tokens)
                    and 0 <= tail[0].start.ordinal - run_words[-1].end.ordinal <= 120
                    and sum(word.duration.ordinal <= 20 for word in tail) >= 2
                    and all(0 <= right.start.ordinal - left.end.ordinal <= 120 for left, right in zip(tail, tail[1:]))
                    and missing_tokens
                    == [token for word in tail for token in _transcribed_word_to_plain_tokens(word.text, lang)]
                ):
                    # The full repeat is present in Words, but its opening is
                    # stretched and its continuation collapses to one instant.
                    continue
            if gap_index and not shifted and len(run_words) >= 6:
                previous_index = gap_index - 1
                previous_tokens = displayed_tokens[previous_index]
                if (
                    selected_candidates[previous_index] is None
                    and len(previous_tokens) == 2
                    and len(previous_tokens[-1]) >= 5
                    and 0 <= run_words[0].start.ordinal - events[previous_index].end() <= 2500
                ):
                    for lead_length in (2, 3):
                        lead_end = run_words[lead_length - 1]
                        remainder = run_words[lead_length]
                        if (
                            not lead_end.text.endswith((".", "?", "!"))
                            or not 400 <= remainder.start.ordinal - lead_end.end.ordinal <= 1200
                        ):
                            continue
                        lead_tokens = [
                            token
                            for word in run_words[:lead_length]
                            for token in _transcribed_word_to_plain_tokens(word.text, lang)
                        ]
                        if (
                            len(lead_tokens) == lead_length
                            and lead_tokens[-1] == previous_tokens[-1]
                            and SequenceMatcher(None, previous_tokens[0], lead_tokens[-2], autojunk=False).ratio()
                            >= 0.5
                        ):
                            # The separate opening matches the end and
                            # approximates the onset of a short DVR cue.
                            # Keep the DVR spelling and recover the new sentence.
                            events[previous_index].set_start(run_words[0].start.ordinal)
                            events[previous_index].set_end(lead_end.end.ordinal)
                            run_words = run_words[lead_length:]
                            run_tokens = run_tokens[lead_length:]
                            break
            previous_texts = events[gap_index - 1].normalized_texts() if gap_index else []
            following_texts = events[gap_index].normalized_texts() if gap_index < len(events) else []
            if max(word_durations) > 4000 and len(run_tokens) >= 4 and len(run_tokens) % 2 == 0:
                phrase = run_tokens[:2]
                if run_tokens == phrase * (len(run_tokens) // 2) and any(
                    text.split()[-2:] == phrase for text in previous_texts
                ):
                    continue
            if any(text.split()[-len(run_tokens) :] == run_tokens for text in previous_texts) or any(
                text.split()[: len(run_tokens)] == run_tokens for text in following_texts
            ):
                continue
            if shifted:
                for event in shifted:
                    event.set_start(event.start() + drift)
                    event.set_end(event.end() + drift)
                claimed.update(range(following_index, following_index + len(continuation)))
            for sentence in srt_words_to_sentences(run_words, lang, correct_text=False):
                inserted = subtitle_facade.insert(gap_index + new_events_count)
                inserted.set_start(sentence.start.ordinal)
                inserted.set_end(max(sentence.start.ordinal + 1, sentence.end.ordinal))
                inserted.set_text(sentence.text)
                new_events_count += 1
        for index, event in subtitle_facade.events():
            event.set_index(index + 1)

    if projected_speech is not None:
        for index in range(1, len(events) - 1):
            event = events[index]
            previous = events[index - 1]
            after = index + 1
            original_start, original_end = original_range_ms[index]
            original_previous_end = original_range_ms[index - 1][1]
            original_next_start = original_range_ms[after][0]
            # A short cue clipped against a corroborated end can belong to
            # the same delayed DVR passage as the following unanchored cue.
            if (
                len(displayed_tokens[index]) != 1
                or selected_candidates[index] is not None
                or selected_candidates[after] is not None
                or anchored_ends.get(index - 1) != previous.end()
                or matched_word_counts.get(index - 1, 0) < 3
                or not 0 < event.duration() < min(500, (original_end - original_start) // 2)
                or not 0 <= original_start - original_previous_end <= 250
                or not 0 <= original_next_start - original_end <= 250
            ):
                continue
            offset = previous.end() - original_previous_end
            if not 0 < offset <= max_offset_ms:
                continue
            speech_start = original_start + offset
            speech_end = original_end + offset
            # Keep observed subsequent speech outside the estimated mute.
            next_word = bisect_left(words_start_ms, previous.end())
            while next_word < len(words_filtered) and words_start_end_ms[next_word][1] <= previous.end():
                next_word += 1
            if next_word < len(words_filtered):
                speech_end = min(speech_end, words_start_ms[next_word])
            if speech_start < speech_end and speech_end > event.end():
                projected_speech[id(event.event)] = (speech_start, speech_end)

    align_progress.progress(4)
    adjustments = [
        (abs(original_start - event.start()), abs(original_end - event.end()))
        for (original_start, original_end), event in zip(original_range_ms, events)
    ]
    start_adjustments, end_adjustments = zip(*adjustments)
    stats_str = (
        f"max_start_adj {max(start_adjustments):.1f}ms, "
        f"max_end_adj {max(end_adjustments):.1f}ms, "
        f"ave_start_adj {average(start_adjustments):.1f}ms, "
        f"ave_end_adj {average(end_adjustments):.1f}ms, new events {new_events_count}"
    )
    # Count only anchors that survived overlap resolution. Inserted speech does
    # not count toward confidence in the original captions.
    dialogue_words = sum(dialogue_word_counts.values())
    matched_words = 0
    supported_words = 0.0
    fully_anchored_cues = 0
    start_offsets = []
    for index in dialogue_word_counts:
        event = events[index]
        start_anchored = anchored_starts.get(index) == event.start()
        end_anchored = anchored_ends.get(index) == event.end()
        matched = matched_word_counts.get(index, 0)
        matched_words += matched
        supported_words += matched * (0.7 + 0.15 * (start_anchored + end_anchored))
        fully_anchored_cues += start_anchored and end_anchored
        if start_anchored:
            start_offsets.append(event.start() - original_range_ms[index][0])
    confidence = f"{100 * supported_words / dialogue_words:.1f}" if dialogue_words and not is_ripped else "n/a"
    offset_jumps = [abs(current - previous) for previous, current in zip(start_offsets, start_offsets[1:])]
    max_offset_jump = str(max(offset_jumps)) if offset_jumps else "n/a"
    stats_str += (
        f", confidence={confidence}, dialogue_words={dialogue_words}, matched_words={matched_words}"
        f", dialogue_cues={len(dialogue_word_counts)}, fully_anchored_cues={fully_anchored_cues}"
        f", start_anchors={len(start_offsets)}, max_offset_jump_ms={max_offset_jump}"
    )
    changed = bool(
        new_events_count
        or any(start or end for start, end in adjustments)
        or any(event.text() != text for event, text in zip(events, original_texts))
    )
    logger.info("subtitle alignment stats: %s", stats_str)
    align_progress.stop()
    return changed, stats_str


def profanity_filter_cli(argv) -> int:
    global debug

    no_curses = False
    dry_run = False
    keep = False
    force = False
    filter_skip = None
    mark_skip = None
    unmark_skip = None
    language = constants.LANGUAGE_ENGLISH
    workdir = config.get_work_dir()
    mute_channels = None

    try:
        opts, args = getopt.getopt(
            list(argv),
            "nkdrf",
            [
                "dry-run",
                "keep",
                "debug",
                "remove",
                "mark-skip",
                "unmark-skip",
                "force",
                "work-dir=",
                "mute-voice-channels",
                "mute-all-channels",
                "verbose",
                "no-curses",
            ],
        )
    except getopt.GetoptError:
        usage()
        return CMD_RESULT_ERROR
    for opt, arg in opts:
        if opt == "--help":
            usage()
            return CMD_RESULT_ERROR
        elif opt in ("-n", "--dry-run"):
            dry_run = True
            no_curses = True
        elif opt in ("-k", "--keep"):
            keep = True
        elif opt in ("-d", "--debug"):
            debug = True
        elif opt == "--verbose":
            logging.root.setLevel(logging.DEBUG)
        elif opt == "--no-curses":
            no_curses = True
        elif opt in ("-r", "--remove"):
            filter_skip = True
        elif opt == "--mark-skip":
            mark_skip = True
        elif opt == "--unmark-skip":
            unmark_skip = True
        elif opt in ("-f", "--force"):
            force = True
        elif opt == "--work-dir":
            workdir = arg
        elif opt == "--mute-voice-channels":
            mute_channels = config.MuteChannels.VOICE
        elif opt == "--mute-all-channels":
            mute_channels = config.MuteChannels.ALL

    if len(args) == 0:
        usage()
        return CMD_RESULT_ERROR

    atexit.register(common.finish)

    return common.cli_wrapper(
        profanity_filter,
        *args,
        dry_run=dry_run,
        keep=keep,
        force=force,
        filter_skip=filter_skip,
        mark_skip=mark_skip,
        unmark_skip=unmark_skip,
        workdir=workdir,
        verbose=True,
        mute_channels=mute_channels,
        language=language,
        no_curses=no_curses,
    )


if __name__ == "__main__":
    sys.exit(profanity_filter_cli(sys.argv[1:]))
