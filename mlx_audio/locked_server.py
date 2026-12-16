"""A speech server that can only ever speak in one frozen voice.

The general server (mlx_audio.server) takes the model, the voice and every sampling
setting from each request and fills gaps from several layers of defaults. This one
takes them from a single preset file, read once at startup, and a request supplies
nothing but the text. That is the whole point: the same voice on every call.

    python -m mlx_audio.locked_server --preset /path/to/preset.json

The preset is a JSON object. Every key is required; nothing has a default:

    model_path      folder holding the model weights
    ref_audio       reference clip the voice is cloned from
    ref_sha256      sha256 of that clip; the server refuses to start on a mismatch
    ref_text        file holding the exact transcript of the clip
    temperature, top_p, top_k, max_tokens, seed
    speed           pitch-preserving speed change applied to the finished audio (1.0 = none)
    log_dir         folder for the JSON-lines generation log

All model work runs on one thread, one request at a time, with the model loaded
and warmed before the server accepts anything.
"""

import argparse
import asyncio
import hashlib
import io
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import soundfile as sf
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response

PRESET_KEYS = (
    "model_path", "ref_audio", "ref_sha256", "ref_text", "temperature", "top_p",
    "top_k", "max_tokens", "seed", "speed", "log_dir",
)
# Request fields a client may send that change nothing here. Anything else is refused,
# so no caller can believe it overrode the preset.
IGNORED_FIELDS = {"model", "voice"}
MAX_INPUT_CHARS = 4000
# Brackets and angle tags are delivery cues or structure to the model; text arriving
# from other programs must not be able to steer the voice with them.
CUE_CHARS = re.compile(r"[\[\]<>|{}]")
WHITESPACE = re.compile(r"\s+")


class LockedVoice:
    """Owns the model. Every method except submit() runs on the single worker thread."""

    def __init__(self, preset_path: Path):
        self.preset_path = preset_path
        raw = json.loads(preset_path.read_text())
        missing = [k for k in PRESET_KEYS if k not in raw]
        extra = [k for k in raw if k not in PRESET_KEYS]
        if missing or extra:
            raise SystemExit(f"preset: missing keys {missing}, unknown keys {extra}")
        self.preset = raw
        ref = Path(raw["ref_audio"])
        digest = hashlib.sha256(ref.read_bytes()).hexdigest()
        if digest != raw["ref_sha256"]:
            raise SystemExit(
                f"reference clip {ref} does not match the preset "
                f"(sha256 {digest}, expected {raw['ref_sha256']}); refusing to start"
            )
        self.ref_text = Path(raw["ref_text"]).read_text().strip()
        if not self.ref_text:
            raise SystemExit("preset: the reference transcript is empty")
        self.fingerprint = hashlib.sha256(
            json.dumps(raw, sort_keys=True).encode() + self.ref_text.encode()
        ).hexdigest()[:12]
        self.log_path = Path(raw["log_dir"]) / "generations.jsonl"
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx")
        self.model = None
        self.ref_samples = None
        self.served = 0
        self.last_error = None
        self.ready = False

    # ---- worker thread ---------------------------------------------------------

    def _load(self):
        from mlx_audio.tts import load

        started = time.perf_counter()
        self.model = load(self.preset["model_path"])
        if not hasattr(self.model, "_samples"):
            raise SystemExit("this server supports models that clone from a reference clip")
        # Decoded once; later calls reuse these samples, so a change to the file on
        # disk after startup cannot change the voice.
        self.ref_samples = self.model._samples(self.preset["ref_audio"])
        self._generate("Warm up.", log=False)
        self.ready = True
        self._log(event="ready", load_seconds=round(time.perf_counter() - started, 2))

    def _generate(self, text: str, log: bool = True) -> bytes:
        import mlx.core as mx

        p = self.preset
        started = time.perf_counter()
        mx.random.seed(p["seed"])
        parts = [
            np.asarray(r.audio, dtype=np.float32).reshape(-1)
            for r in self.model.generate(
                text=text,
                ref_audio=self.ref_samples,
                ref_text=self.ref_text,
                temperature=p["temperature"],
                top_p=p["top_p"],
                top_k=p["top_k"],
                max_tokens=p["max_tokens"],
                stream=False,
            )
        ]
        audio = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
        rate = self.model.sample_rate
        generated = time.perf_counter() - started
        if not len(audio) or not np.isfinite(audio).all() or np.abs(audio).max() < 0.01:
            raise RuntimeError("the model produced no usable audio")
        raw_seconds = len(audio) / rate
        # A runaway shows up as far more audio than the text can account for.
        if raw_seconds > 2.0 + 1.2 * len(text.split()):
            raise RuntimeError(
                f"runaway generation: {raw_seconds:.1f}s of audio for {len(text.split())} words"
            )
        if p["speed"] != 1.0:
            # The stretch picks its splice points from the samples, so rounding
            # differences too small to hear move them. Stretching the 16-bit audio,
            # the same samples a saved clip holds, keeps the result reproducible.
            audio = _stretch(_as_16_bit(audio, rate), rate, p["speed"])
        buffer = io.BytesIO()
        sf.write(buffer, np.clip(audio, -1.0, 1.0), rate, format="WAV", subtype="PCM_16")
        if log:
            self.served += 1
            self._log(
                event="speech", chars=len(text), words=len(text.split()),
                audio_seconds=round(len(audio) / rate, 2),
                generate_seconds=round(generated, 2),
                total_seconds=round(time.perf_counter() - started, 2),
                used={k: p[k] for k in ("temperature", "top_p", "top_k", "max_tokens", "seed", "speed")},
            )
        return buffer.getvalue()

    def _log(self, **fields):
        fields = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "preset": self.fingerprint, **fields}
        with self.log_path.open("a") as f:
            f.write(json.dumps(fields) + "\n")

    # ---- event loop side -------------------------------------------------------

    async def start(self):
        await asyncio.get_running_loop().run_in_executor(self.pool, self._load)

    async def speak(self, text: str) -> bytes:
        try:
            return await asyncio.get_running_loop().run_in_executor(
                self.pool, self._generate, text
            )
        except Exception as error:
            self.last_error = f"{type(error).__name__}: {error}"
            self._log(event="error", error=self.last_error, chars=len(text))
            raise


def _as_16_bit(audio: np.ndarray, rate: int) -> np.ndarray:
    """The samples as a 16-bit WAV file would hold them."""
    buffer = io.BytesIO()
    sf.write(buffer, np.clip(audio, -1.0, 1.0), rate, format="WAV", subtype="PCM_16")
    buffer.seek(0)
    return sf.read(buffer, dtype="float32")[0]


def _stretch(audio: np.ndarray, rate: int, speed: float) -> np.ndarray:
    """Changes speed without changing pitch (WSOLA)."""
    from audiotsm import wsola
    from audiotsm.io.array import ArrayReader, ArrayWriter

    writer = ArrayWriter(channels=1)
    wsola(1, speed=speed, frame_length=int(rate * 0.04)).run(
        ArrayReader(audio.reshape(1, -1)), writer
    )
    return writer.data.reshape(-1).astype(np.float32)


def clean_text(text: str) -> str:
    return WHITESPACE.sub(" ", CUE_CHARS.sub(" ", text)).strip()


def build_app(voice: LockedVoice) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await voice.start()
        yield
        voice.pool.shutdown(wait=False, cancel_futures=True)

    app = FastAPI(lifespan=lifespan)

    @app.get("/healthz")
    async def healthz():
        return {
            "ready": voice.ready,
            "preset": voice.fingerprint,
            "served": voice.served,
            "last_error": voice.last_error,
        }

    @app.post("/v1/audio/speech")
    async def speech(request: Request):
        try:
            body = await request.json()
        except Exception:
            raise HTTPException(400, "the body must be JSON")
        if not isinstance(body, dict) or not isinstance(body.get("input"), str):
            raise HTTPException(400, "send {\"input\": \"text to speak\"}")
        refused = sorted(set(body) - IGNORED_FIELDS - {"input", "response_format"})
        if refused:
            raise HTTPException(
                400, f"this voice is locked; these fields cannot be set per request: {refused}"
            )
        if body.get("response_format", "wav") != "wav":
            raise HTTPException(400, "only response_format \"wav\" is available")
        text = clean_text(body["input"])
        if not text:
            raise HTTPException(400, "input has no speakable text")
        if len(text) > MAX_INPUT_CHARS:
            raise HTTPException(400, f"input is longer than {MAX_INPUT_CHARS} characters")
        try:
            wav = await voice.speak(text)
        except Exception as error:
            return JSONResponse({"error": f"{type(error).__name__}: {error}"}, status_code=500)
        return Response(wav, media_type="audio/wav")

    return app


def main():
    parser = argparse.ArgumentParser(description="One-voice speech server")
    parser.add_argument("--preset", required=True, type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    uvicorn.run(build_app(LockedVoice(args.preset)), host=args.host, port=args.port,
                log_level="warning")


if __name__ == "__main__":
    main()
