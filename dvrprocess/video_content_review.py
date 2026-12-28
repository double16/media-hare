"""Prepare local video review windows and persist inspected coverage."""

import argparse
import json
import re
import subprocess
import sys
import tempfile
from decimal import Decimal
from pathlib import Path

from PIL import Image, ImageDraw


def command(*args):
    result = subprocess.run(args, capture_output=True, text=True)
    if result.returncode:
        raise ValueError(result.stderr.strip() or f"{args[0]} exited {result.returncode}")
    return result.stdout, result.stderr


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as handle:
        json.dump(data, handle)
    Path(handle.name).replace(path)


def identity(source):
    info = source.stat()
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns]


def select(streams, kind, language=None):
    choices = []
    for stream in streams:
        tags = stream.get("tags", {})
        flags = stream.get("disposition", {})
        title = tags.get("title", "").casefold()
        if stream["codec_type"] != kind or flags.get("attached_pic") or flags.get("comment"):
            continue
        if "commentary" in title or (kind == "subtitle" and (flags.get("forced") or title == "words")):
            continue
        choices.append(
            (
                (not language or tags.get("language") == language, title == "original", flags.get("default", 0)),
                -stream["index"],
                stream,
            )
        )
    return max(choices)[2] if choices else None


def start(args):
    source = args.input.resolve(strict=True)
    output, _ = command("ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(source))
    probe = json.loads(output)
    duration = int(Decimal(probe["format"]["duration"]) * 1000)
    video = select(probe["streams"], "video")
    if not video or duration <= 0:
        raise ValueError("Expected a moving-picture stream and positive playback duration")
    audio = select(probe["streams"], "audio", args.language)
    language = args.language or (audio or {}).get("tags", {}).get("language")
    subtitle = select(probe["streams"], "subtitle", language)
    manifest = {
        "source": str(source),
        "identity": identity(source),
        "duration_ms": duration,
        "tracks": {"video": video, "audio": audio, "subtitle": subtitle},
        "windows": [[begin, min(begin + 60000, duration)] for begin in range(0, duration, 60000)],
        "captions": str(args.captions.resolve(strict=True)) if args.captions else None,
    }
    root = Path(tempfile.mkdtemp(prefix="video-review-"))
    save(root / "manifest.json", manifest)
    return {"run": str(root), **manifest}


def load(root):
    manifest = read(root / "manifest.json")
    if identity(Path(manifest["source"])) != manifest["identity"]:
        raise ValueError("Source file changed since the review started")
    return manifest


def window(manifest, index):
    if not 0 <= index < len(manifest["windows"]):
        raise ValueError("Window index out of range")
    return manifest["windows"][index]


def milliseconds(timestamp):
    hours, minutes, seconds, fraction = map(int, re.split("[:,.]", timestamp))
    return ((hours * 60 + minutes) * 60 + seconds) * 1000 + fraction


def cues(path, begin, end):
    matches = []
    for cue in re.split(r"\n\s*\n", path.read_text(encoding="utf-8-sig").strip()):
        timing = re.search(r"(\d\d:\d\d:\d\d,\d{3}) --> (\d\d:\d\d:\d\d,\d{3})", cue)
        if timing and milliseconds(timing[1]) < end and milliseconds(timing[2]) > begin:
            matches.append(cue)
    return "\n\n".join(matches)


def caption_track(root, manifest):
    if manifest["captions"]:
        return Path(manifest["captions"])
    track = manifest["tracks"]["subtitle"]
    if track is None:
        return None
    if track["codec_name"] in {"dvd_subtitle", "hdmv_pgs_subtitle", "dvb_subtitle", "xsub"}:
        raise ValueError("Bitmap captions require the reference overlay workflow")
    target = root / "captions.srt"
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=root) as work:
            candidate = Path(work) / "captions.srt"
            command(
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-i",
                manifest["source"],
                "-map",
                f"0:{track['index']}",
                "-c:s",
                "srt",
                str(candidate),
            )
            candidate.replace(target)
    return target


def extract(args):
    manifest = load(args.run)
    begin, end = (0, min(5000, manifest["duration_ms"])) if args.preview else window(manifest, args.window)
    folder = Path(tempfile.mkdtemp(prefix="extract-", dir=args.run))
    length = f"{(end - begin) / 1000:.3f}"
    base = ["ffmpeg", "-hide_banner", "-nostdin", "-ss", f"{begin / 1000:.3f}", "-i", manifest["source"], "-t", length]
    tracks = manifest["tracks"]
    selection = "select='isnan(prev_selected_t)+gte(t-prev_selected_t,1)+gt(scene,0.30)'"
    _, log = command(
        *base,
        "-map",
        f"0:{tracks['video']['index']}",
        "-an",
        "-vf",
        f"trim=duration={length},{selection},showinfo,scale=960:-2",
        "-fps_mode",
        "passthrough",
        "-start_number",
        "0",
        str(folder / "frame-%06d.jpg"),
    )
    frames = sorted(folder.glob("frame-*.jpg"))
    timing = re.findall(r"\bn:\s*(\d+).*?\bpts_time:([\d.eE+-]+)", log)
    if (
        not frames
        or len(frames) != len(timing)
        or any(
            path.name != f"frame-{int(number):06d}.jpg" or not path.stat().st_size
            for path, (number, _) in zip(frames, timing, strict=True)
        )
    ):
        raise ValueError("Extracted frames and timestamp entries do not match")
    frame_index = folder / "frames.json"
    save(
        frame_index,
        [
            {"path": str(path), "time_ms": begin + round(Decimal(time) * 1000)}
            for path, (_, time) in zip(frames, timing, strict=True)
        ],
    )
    result = {"range_ms": [begin, end], "frames": str(frame_index), "frame_count": len(frames)}
    if args.preview:
        return result
    result["window"] = args.window
    result["evidence"] = {}
    for offset in range(0, len(frames), 12):
        page = folder / f"page-{offset // 12:02}.jpg"
        sheet = Image.new("RGB", (960, 4 * 204))
        draw = ImageDraw.Draw(sheet)
        entries = read(frame_index)[offset : offset + 12]
        for number, entry in enumerate(entries, offset):
            row, column = divmod(number - offset, 3)
            x, y = column * 320, row * 204
            with Image.open(entry["path"]) as frame:
                frame.thumbnail((320, 180))
                sheet.paste(frame, (x, y))
            draw.text((x + 4, y + 184), f"frame-{number:06}  {playback(entry['time_ms'])}", fill="white")
            result["evidence"][f"frame-{number:06}"] = {
                "modality": "picture",
                "time_ms": entry["time_ms"],
                "page": str(page),
                "cell": number - offset + 1,
            }
        sheet.save(page, quality=90)

    for modality in ("audio", "captions"):
        result[modality] = None
        try:
            if modality == "audio" and tracks["audio"]:
                wav = folder / "audio.wav"
                command(
                    *base,
                    "-v",
                    "error",
                    "-map",
                    f"0:{tracks['audio']['index']}",
                    "-vn",
                    "-af",
                    "aresample=async=1:first_pts=0",
                    "-c:a",
                    "pcm_s16le",
                    str(wav),
                )
                if wav.stat().st_size <= 78:
                    raise ValueError("Audio window has no samples")
                result[modality] = str(wav)
                result["evidence"]["audio"] = {"modality": "audio", "range_ms": [begin, end]}
            if modality == "captions":
                track = caption_track(args.run, manifest)
                if track:
                    excerpt = folder / "captions.srt"
                    excerpt.write_text(cues(track, begin, end), encoding="utf-8")
                    result[modality] = str(excerpt)
                    result["evidence"]["caption-excerpt"] = {"modality": "captions", "range_ms": [begin, end]}
                    for number, match in enumerate(
                        re.finditer(r"(\d\d:\d\d:\d\d,\d{3}) --> (\d\d:\d\d:\d\d,\d{3})", excerpt.read_text()), 1
                    ):
                        result["evidence"][f"cue-{number}"] = {
                            "modality": "captions",
                            "range_ms": [max(begin, milliseconds(match[1])), min(end, milliseconds(match[2]))],
                        }
        except (OSError, ValueError) as error:
            result[f"{modality}_error"] = str(error)
    result["packet"] = str(folder / "packet.json")
    save(Path(result["packet"]), result)
    return result


def valid_range(interval, begin, end):
    return (
        isinstance(interval, list)
        and len(interval) == 2
        and all(type(endpoint) is int for endpoint in interval)
        and begin <= interval[0] < interval[1] <= end
    )


MODALITIES = ("picture", "audio", "captions")
CATEGORIES = ("Violence", "Sexual content")
LEVELS = ("low", "medium", "high")


def validate(data, root, index, begin, end):
    packet = Path(data["packet"]).resolve()
    if packet.parent.parent != root.resolve() or packet.name != "packet.json":
        raise ValueError("Expected an extraction packet from this run")
    payload = read(packet)
    if payload["window"] != index or payload["range_ms"] != [begin, end]:
        raise ValueError("Extraction packet belongs to another window")
    evidence = payload["evidence"]
    inspected = set(data["inspected"])
    if inspected - evidence.keys():
        raise ValueError("Unknown inspected evidence")
    for modality in MODALITIES:
        intervals = data["reviewed"][modality]
        if not isinstance(intervals, list) or any(not valid_range(i, begin, end) for i in intervals):
            raise ValueError(f"Invalid {modality} coverage for window {index}")
        if intervals and not any(evidence[key]["modality"] == modality for key in inspected):
            raise ValueError(f"Missing inspected {modality} evidence")
        if modality == "picture" and any(
            key not in inspected and any(a <= anchor["time_ms"] < b for a, b in intervals)
            for key, anchor in evidence.items()
            if anchor["modality"] == "picture"
        ):
            raise ValueError("Picture coverage includes uninspected frames")

    for item in data["observations"]:
        left, right = item["range_ms"]
        if (
            not valid_range(item["range_ms"], begin, end)
            or item["category"] not in CATEGORIES
            or item["level"] not in LEVELS
            or not isinstance(item["reason"], str)
            or not item["reason"].strip()
            or not item["evidence"]
            or "caption-excerpt" in item["evidence"]
            or set(item["evidence"]) - inspected
        ):
            raise ValueError("Invalid observation or evidence")
        for key in item["evidence"]:
            anchor = evidence[key]
            a, b = anchor["range_ms"] if "range_ms" in anchor else (anchor["time_ms"], anchor["time_ms"] + 1)
            if not any(max(a, left, x) < min(b, right, y) for x, y in data["reviewed"][anchor["modality"]]):
                raise ValueError("Observation evidence must overlap its reviewed range")
    if any(not valid_range(item["range_ms"], begin, end) for item in data["rechecks"]):
        raise ValueError("Invalid recheck playback range")


def record(args):
    manifest = load(args.run)
    begin, end = window(manifest, args.window)
    data = read(args.json_file) if args.json_file else json.load(sys.stdin)
    validate(data, args.run, args.window, begin, end)
    save(args.run / f"review-{args.window:04}.json", data)
    return {"recorded": args.window}


def status(args):
    manifest = load(args.run)
    pending = []
    saved = {}
    gaps = []
    for index, (begin, end) in enumerate(manifest["windows"]):
        path = args.run / f"review-{index:04}.json"
        if not path.exists():
            pending.append(index)
            continue
        data = read(path)
        try:
            validate(data, args.run, index, begin, end)
        except (OSError, ValueError, KeyError, TypeError):
            pending.append(index)
            continue
        saved[index] = str(path)
        for modality in MODALITIES:
            intervals = data["reviewed"][modality]
            cursor = begin
            for left, right in sorted(intervals):
                if cursor < left:
                    gaps.append([modality, cursor, left])
                cursor = max(cursor, right)
            if cursor < end:
                gaps.append([modality, cursor, end])
    return {"next_window": pending[0] if pending else None, "pending": pending, "records": saved, "gaps": gaps}


def playback(ms):
    seconds, fraction = divmod(ms, 1000)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02}.{fraction:03}"


def report(args):
    progress = status(args)
    rows = []
    rechecks = []
    for path in progress["records"].values():
        data = read(Path(path))
        rows.extend(data["observations"])
        rechecks.extend(data["rechecks"])
    incomplete = bool(progress["pending"] or progress["gaps"] or rechecks)
    lines = ["# Video content advisory", ""]
    for category in CATEGORIES:
        highest = max((row["level"] for row in rows if row["category"] == category), key=LEVELS.index, default=None)
        rating = f"unassigned (highest observed: {highest})" if incomplete and highest else "unassigned"
        lines.append(f"- **{category}** — {rating if incomplete else highest or 'none'}")
    lines += ["", "| Playback range (approx.) | Category | Level | Brief reason |", "|---|---|---|---|"]
    merged = []
    for row in sorted(rows, key=lambda item: (item["category"], item["level"], item["reason"], item["range_ms"])):
        if (
            merged
            and all(row[key] == merged[-1][key] for key in ("category", "level", "reason"))
            and row["range_ms"][0] <= merged[-1]["range_ms"][1]
        ):
            merged[-1]["range_ms"][1] = max(row["range_ms"][1], merged[-1]["range_ms"][1])
        else:
            merged.append(row)
    for row in sorted(merged, key=lambda item: item["range_ms"]):
        left, right = map(playback, row["range_ms"])
        reason = " ".join(row["reason"].split()).replace("|", r"\|")
        lines.append(f"| {left}–{right} | {row['category']} | {row['level']} | {reason} |")
    manifest = load(args.run)
    planned = manifest["windows"]
    lines += ["", "## Coverage", ""]
    for modality in MODALITIES:
        gaps = sorted(
            [planned[i] for i in progress["pending"]] + [[a, b] for kind, a, b in progress["gaps"] if kind == modality]
        )
        joined = []
        for left, right in gaps:
            if joined and joined[-1][1] == left:
                joined[-1][1] = right
            else:
                joined.append([left, right])
        missing = ", ".join(f"{playback(a)}–{playback(b)}" for a, b in joined)
        lines.append(f"- {modality.capitalize()} unreviewed: {missing or 'none'}")
    lines.append(f"- Pending boundary rechecks: {len(rechecks)}")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    initialize = commands.add_parser("start")
    initialize.add_argument("input", type=Path)
    initialize.add_argument("--language")
    initialize.add_argument("--captions", type=Path, help="Explicit local SRT captions")
    initialize.set_defaults(action=start)
    extraction = commands.add_parser("extract")
    extraction.add_argument("run", type=Path)
    selection = extraction.add_mutually_exclusive_group(required=True)
    selection.add_argument("--preview", action="store_true")
    selection.add_argument("--window", type=int)
    extraction.set_defaults(action=extract)
    review = commands.add_parser("record")
    review.add_argument("run", type=Path)
    review.add_argument("--window", type=int, required=True)
    review.add_argument("--json-file", type=Path)
    review.set_defaults(action=record)
    progress = commands.add_parser("status")
    progress.add_argument("run", type=Path)
    progress.set_defaults(action=status)
    rendering = commands.add_parser("report")
    rendering.add_argument("run", type=Path)
    rendering.set_defaults(action=report)
    args = parser.parse_args(argv)
    try:
        result = args.action(args)
        print(result if isinstance(result, str) else json.dumps(result))
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError) as error:
        print(f"Video review failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
