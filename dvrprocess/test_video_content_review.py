import io
import json
import shutil
from pathlib import Path

import pytest
import video_content_review as review


@pytest.fixture
def media(tmp_path, monkeypatch):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("FFmpeg is required for the integration fixture")
    monkeypatch.setattr(review.tempfile, "tempdir", str(tmp_path))
    source = tmp_path / "Film's test.mkv"
    srt = tmp_path / "test.srt"
    srt.write_text("1\n00:00:59,000 --> 00:01:00,500\nA cue\n")
    review.command(
        "ffmpeg",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        "color=size=32x32:rate=2:duration=241",
        "-f",
        "lavfi",
        "-i",
        "sine=duration=241",
        "-i",
        str(srt),
        "-c:v",
        "ffv1",
        "-c:a",
        "pcm_s16le",
        "-c:s",
        "srt",
        "-metadata:s:a:0",
        "title=Original",
        str(source),
    )
    return source


def invoke(capsys, *args):
    assert review.main(list(map(str, args))) == 0
    return json.loads(capsys.readouterr().out)


def test_review_and_resume(media, capsys, monkeypatch):
    manifest = invoke(capsys, "start", media)
    run = manifest["run"]
    assert manifest["windows"] == [[0, 60000], [60000, 120000], [120000, 180000], [180000, 240000], [240000, 241000]]
    preview = invoke(capsys, "extract", run, "--preview")
    assert preview["frame_count"] == 5
    assert invoke(capsys, "status", run)["next_window"] == 0
    for index in (0, 1):
        result = invoke(capsys, "extract", run, "--window", index)
        assert result["audio"]
        assert "A cue" in Path(result["captions"]).read_text()
        if index == 0:
            first = result
    assert review.main(["report", run]) == 0
    assert "| Violence |" not in capsys.readouterr().out
    review.save(Path(run) / "review-0000.json", {"reviewed": {"picture": [[0, 60000]]}})
    assert invoke(capsys, "status", run)["next_window"] == 0
    data = {
        "reviewed": {"picture": [[0, 1000]], "audio": [], "captions": [[0, 60000]]},
        "packet": first["packet"],
        "inspected": ["frame-000000", "cue-1"],
        "observations": [
            {
                "range_ms": [0, 100],
                "category": "Violence",
                "level": "low",
                "reason": "Fixture",
                "evidence": ["frame-000000"],
            }
        ],
        "rechecks": [],
    }
    data["inspected"].append("unknown")
    payload = Path(run) / "input.json"
    review.save(payload, data)
    assert review.main(["record", run, "--window", "0", "--json-file", str(payload)]) == 1
    assert "Unknown inspected evidence" in capsys.readouterr().err
    data["inspected"].pop()
    finding = data["observations"][0]
    finding["range_ms"] = [1000, 1100]
    review.save(payload, data)
    assert review.main(["record", run, "--window", "0", "--json-file", str(payload)]) == 1
    assert "overlap" in capsys.readouterr().err
    finding["range_ms"] = [0, 100]
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(data)))
    assert invoke(capsys, "record", run, "--window", 0) == {"recorded": 0}
    status = invoke(capsys, "status", run)
    assert status["next_window"] == 1
    assert status["gaps"] == [["picture", 1000, 60000], ["audio", 0, 60000]]
    data["reviewed"]["audio"] = [[0, 61000]]
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(data)))
    assert review.main(["record", run, "--window", "0"]) == 1
    assert "Invalid audio coverage" in capsys.readouterr().err
    for index in range(1, 5):
        assert invoke(capsys, "status", run)["next_window"] == index
        result = invoke(capsys, "extract", run, "--window", index)
        assert result["range_ms"] == manifest["windows"][index]
        data = {
            "reviewed": {"picture": [result["range_ms"]], "audio": [], "captions": []},
            "packet": result["packet"],
            "inspected": list(result["evidence"]),
            "observations": [],
            "rechecks": [],
        }
        monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(data)))
        invoke(capsys, "record", run, "--window", index)
    assert invoke(capsys, "status", run)["next_window"] is None
    assert review.main(["extract", run, "--window", "5"]) == 1
    assert review.main(["report", run]) == 0
    assert "| Violence | low | Fixture |" in capsys.readouterr().out
    for index, bounds, key in ((0, [59000, 60000], "frame-000059"), (1, [60000, 61000], "frame-000000")):
        packet = invoke(capsys, "extract", run, "--window", index)
        payload = Path(run) / "input.json"
        review.save(
            payload,
            {
                "packet": packet["packet"],
                "inspected": [key],
                "reviewed": {"picture": [bounds], "audio": [], "captions": []},
                "observations": [
                    {
                        "range_ms": bounds,
                        "category": "Violence",
                        "level": "low",
                        "reason": "Same event",
                        "evidence": [key],
                    }
                ],
                "rechecks": [],
            },
        )
        invoke(capsys, "record", run, "--window", index, "--json-file", payload)
    assert review.main(["report", run]) == 0
    assert "| 00:00:59.000–00:01:01.000 | Violence | low | Same event |" in capsys.readouterr().out
    media.touch()
    assert review.main(["status", run]) == 1
    assert "Source file changed" in capsys.readouterr().err


def test_probe_error(tmp_path, capsys):
    assert review.main(["start", str(tmp_path / "missing")]) == 1
    assert "missing" in capsys.readouterr().err
    with pytest.raises(ValueError):
        review.command("false")


def test_selection():
    tracks = [
        {"index": 0, "codec_type": "audio", "tags": {"title": "Commentary"}},
        {"index": 1, "codec_type": "audio", "tags": {"title": "Filtered", "language": "eng"}},
        {"index": 2, "codec_type": "audio", "tags": {"title": "Original", "language": "eng"}},
        {"index": 3, "codec_type": "audio", "tags": {"language": "spa"}},
        {"index": 4, "codec_type": "subtitle", "disposition": {"forced": 1}},
    ]
    assert review.select(tracks, "audio", "eng")["index"] == 2
    assert review.select(tracks, "audio", "spa")["index"] == 3
    assert review.select(tracks, "subtitle") is None


def test_optional_tracks_and_bad_frame_index(media, capsys, monkeypatch):
    manifest = invoke(capsys, "start", media)
    root = Path(manifest.pop("run"))
    manifest["tracks"]["audio"] = None
    manifest["tracks"]["subtitle"]["codec_name"] = "dvd_subtitle"
    review.save(root / "manifest.json", manifest)
    result = invoke(capsys, "extract", root, "--window", 1)
    assert result["audio"] is None
    assert result["captions"] is None
    assert "Bitmap captions" in result["captions_error"]
    monkeypatch.setattr(review, "command", lambda *args: ("", ""))
    assert review.main(["extract", str(root), "--preview"]) == 1
    assert "timestamp entries do not match" in capsys.readouterr().err
