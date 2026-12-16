import hashlib
import json

import pytest

from mlx_audio.locked_server import LockedVoice, build_app, clean_text


def write_preset(tmp_path, **changes):
    ref = tmp_path / "ref.wav"
    ref.write_bytes(b"not really audio")
    (tmp_path / "ref.txt").write_text("the transcript")
    preset = {
        "model_path": str(tmp_path / "model"),
        "ref_audio": str(ref),
        "ref_sha256": hashlib.sha256(ref.read_bytes()).hexdigest(),
        "ref_text": str(tmp_path / "ref.txt"),
        "temperature": 0.7,
        "top_p": 0.9,
        "top_k": None,
        "max_tokens": 1024,
        "seed": 1234,
        "speed": 1.1,
        "log_dir": str(tmp_path / "logs"),
    }
    preset.update(changes)
    for key in [k for k, v in changes.items() if v is ...]:
        del preset[key]
    path = tmp_path / "preset.json"
    path.write_text(json.dumps(preset))
    return path


def test_clean_text_removes_cues_and_line_breaks():
    assert clean_text("Tests are [failing]\n\nand <b>it</b> | waits") == (
        "Tests are failing and b it /b waits"
    )
    assert clean_text(" [] <> ") == ""


def test_preset_must_be_complete(tmp_path):
    with pytest.raises(SystemExit, match="missing keys \\['seed'\\]"):
        LockedVoice(write_preset(tmp_path, seed=...))
    with pytest.raises(SystemExit, match="unknown keys \\['voice'\\]"):
        LockedVoice(write_preset(tmp_path, voice="other"))


def test_changed_reference_clip_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="refusing to start"):
        LockedVoice(write_preset(tmp_path, ref_sha256="0" * 64))


def test_requests_cannot_override_the_preset(tmp_path):
    from fastapi.testclient import TestClient

    voice = LockedVoice(write_preset(tmp_path))
    spoken = []

    async def speak(text):
        spoken.append(text)
        return b"RIFF"

    voice.speak = speak
    client = TestClient(build_app(voice))  # no context manager: the model is not loaded

    for field, value in (("temperature", 1.2), ("seed", 7), ("speed", 2.0),
                         ("ref_audio", "/tmp/x.wav"), ("instruct", "angry")):
        response = client.post("/v1/audio/speech", json={"input": "hi", field: value})
        assert response.status_code == 400 and field in response.text
    assert client.post("/v1/audio/speech", json={"input": "hi", "response_format": "mp3"}).status_code == 400
    assert client.post("/v1/audio/speech", json={"input": " [] "}).status_code == 400
    assert spoken == []

    ok = client.post("/v1/audio/speech", json={"input": "Hi\nthere", "model": "x", "voice": "y"})
    assert ok.status_code == 200 and ok.content == b"RIFF"
    assert spoken == ["Hi there"]
