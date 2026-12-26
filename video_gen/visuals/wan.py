"""Wan text-to-video, run locally through stable-diffusion.cpp.

`diffusion.py` needs PyTorch, and PyTorch only accelerates NVIDIA cards on
Windows. stable-diffusion.cpp is a self-contained native binary with a Vulkan
build, so the same open model runs on AMD, Intel and NVIDIA GPUs alike,
integrated ones included, with no Python wheel involved. That is also why this
module imports nothing beyond the core requirements: the binary is a
subprocess, and the weights are quantised GGUF files.

**Opt-in, never automatic.** A shot takes minutes rather than milliseconds, so
this backend sits below the procedural one in priority and runs only when asked
for by name: ``--backend wan``. ``--setup-wan`` fetches what it needs.

Clips are cached on disk by content. They are far too expensive to make twice,
and an interrupted film resumes from the shot it was on.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

from PIL import Image

from .base import MOTION, ShotRequest, ShotVisual

LOGGER = logging.getLogger("video_gen.visuals.wan")

#: Point these at an existing install instead of using `--setup-wan`.
ENV_BINARY = "VIDEO_GEN_SDCPP"
ENV_MODELS = "VIDEO_GEN_MODELS"

#: Wan 2.1 was trained at 16 fps; its VAE packs 4 frames into each latent, so
#: every clip is 4n + 1 frames long. 81 is the longest it was trained on.
FRAME_RATE = 16
MIN_FRAMES = 17

#: Denoising steps. The base model wants 20 or more, each run twice for guidance;
#: the self-forcing LoRA distils that to 4 single passes. On the integrated GPU
#: this was built on, that is minutes per shot instead of the better part of an hour.
STEPS = 4

#: Picture area and frame ceiling per preset. `quality` only raises the output
#: resolution, because MAX_TOKENS leaves no room for a bigger clip.
BUDGETS: Dict[str, Dict[str, int]] = {
    "draft": {"pixels": 480 * 272, "max_frames": 57},
    "standard": {"pixels": 640 * 352, "max_frames": 57},
    "quality": {"pixels": 640 * 352, "max_frames": 57},
}

# Why there is a size limit, and why it is measured per machine:
#
# Attention runs as one uninterruptible GPU dispatch whose cost grows with the
# square of the clip's token count. Windows resets the graphics driver when a
# dispatch overruns its watchdog (2 s by default). On a Radeon 780M, step times
# fitted at three sizes put that dispatch at about 1 s for 14040 tokens
# (832x480, 33 frames; runs fine) and 5 s for 32760 (81 frames), which reset the
# driver repeatedly and then blue-screened the machine.
#
# So the ceiling is the size with a twofold margin on that GPU, and a slower GPU
# gets a smaller one, from a quick probe that is tiny enough to be safe anywhere.
MAX_TOKENS = 14040

#: 480x272 at 17 frames: 2550 tokens, a dispatch of about 0.03 s on the 780M.
PROBE_SIZE, PROBE_FRAMES = (480, 272), 17
#: Seconds per step for that clip on the 780M, which MAX_TOKENS was measured on.
PROBE_REFERENCE = 4.5

#: Below this there is not enough picture left to be worth the wait.
MIN_PIXELS = 320 * 176

#: One stuck GPU driver must not hang a render for ever.
TIMEOUT_SECONDS = 2 * 60 * 60


@dataclass(frozen=True)
class Asset:
    """One file to download, pinned by revision and checksum."""

    filename: str
    url: str
    size: int
    sha256: str


_HF = "https://huggingface.co"

DIFFUSION = Asset(
    "Wan2.1-T2V-1.3B-Q8_0.gguf",
    f"{_HF}/samuelchristlie/Wan2.1-T2V-1.3B-GGUF/resolve/"
    "5a512b15fc35d1b67a074cfe55a591be9e9ef9b5/Wan2.1-T2V-1.3B-Q8_0.gguf",
    1535768800,
    "30a44f695b4275a915810120360d6fd26152ec303c2226b5152ec33a93c380e4",
)
TEXT_ENCODER = Asset(
    "umt5-xxl-encoder-Q4_K_M.gguf",
    f"{_HF}/city96/umt5-xxl-encoder-gguf/resolve/"
    "b535255bee98c2b0a59ea7c0ae2dcd0c6657b3b7/umt5-xxl-encoder-Q4_K_M.gguf",
    3655145312,
    "17cf97a5bbbc60a646d6105b832b6f657ce904a8a1ad970e4b59df0c67584a40",
)
_KIJAI = f"{_HF}/Kijai/WanVideo_comfy/resolve/8260d429d19fd7a72304cad059160b95d843913f"
#: A tiny decoder: 9 s where the full VAE needs minutes and tiles to fit in memory.
DECODER = Asset(
    "taew2_1.safetensors",
    f"{_KIJAI}/taew2_1.safetensors",
    22642926,
    "a870ebc6a8bc36bb4124c304341e7b258ab4010e365743fbac2dc43af98cf9b2",
)
LORA = Asset(
    "wan2.1-1.3b-self-forcing-dmd.safetensors",
    f"{_KIJAI}/LoRAs/Wan2_1_self_forcing_1_3B/"
    "Wan2_1_self_forcing_dmd_1_3B_lora_rank_32_fp16.safetensors",
    91233416,
    "c873cfe2f60d77d6e7fb787ce3ba728e19fbb958f21bf5d5da0ddfe7c37649db",
)
MODELS = (DECODER, LORA, DIFFUSION, TEXT_ENCODER)

#: The Vulkan build, which covers every GPU vendor. Other platforms have builds
#: too, but none has been run with this project, so they are not auto-installed.
RUNTIME = Asset(
    "sd-win-vulkan-x64.zip",
    "https://github.com/leejet/stable-diffusion.cpp/releases/download/"
    "master-1307-0a45f1e/sd-master-0a45f1e-bin-win-vulkan-x64.zip",
    32977078,
    "c5243240d92027d2b59e835e8e863d83bfad5494b2ba551707189767ef56b8f8",
)


def data_dir() -> Path:
    """Where the runtime and weights live: per user, outside any project.

    Deliberately not beside the code. Gigabytes of weights inside a project
    folder end up in OneDrive, in backups, or in a commit.
    """
    if sys.platform == "win32":
        root = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    else:
        root = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(root) / "video_gen"


def models_dir() -> Path:
    override = os.environ.get(ENV_MODELS)
    return Path(override) if override else data_dir() / "models"


def find_binary() -> Optional[Path]:
    """The `sd-cli` executable: named explicitly, installed by us, or on PATH."""
    override = os.environ.get(ENV_BINARY)
    if override:
        return Path(override) if Path(override).is_file() else None
    name = "sd-cli.exe" if sys.platform == "win32" else "sd-cli"
    installed = data_dir() / "sdcpp" / "bin" / name
    if installed.is_file():
        return installed
    found = shutil.which("sd-cli")
    return Path(found) if found else None


def clip_size(frame_size: Tuple[int, int], pixels: int) -> Tuple[int, int]:
    """Generation size for an output frame: same aspect, multiples of 16."""
    width, height = frame_size
    scale = math.sqrt(pixels / (width * height))
    return (
        max(16, int(round(width * scale / 16)) * 16),
        max(16, int(round(height * scale / 16)) * 16),
    )


def clip_tokens(size: Tuple[int, int], frames: int) -> int:
    """Sequence length: one token per 16x16 pixels per 4 frames."""
    return (size[0] // 16) * (size[1] // 16) * ((frames - 1) // 4 + 1)


def clip_frames(duration: float, ceiling: int) -> int:
    """Frames covering ``duration``, as 4n + 1, within the preset's ceiling."""
    wanted = math.ceil(max(0.0, duration) * FRAME_RATE)
    return min(ceiling, max(MIN_FRAMES, 4 * math.ceil((wanted - 1) / 4) + 1))


def fit_size(frame_size: Tuple[int, int], pixels: int, frames: int, limit: int) -> Tuple[int, int]:
    """The largest size within both the preset's area and the token limit."""
    while pixels >= MIN_PIXELS:
        size = clip_size(frame_size, pixels)
        if clip_tokens(size, frames) <= limit:
            return size
        pixels = int(pixels * 0.95)
    raise RuntimeError(f"no clip size is safe on this GPU (limit {limit} tokens)")


def _rename(source: Path, target: Path) -> None:
    """Rename, waiting out a virus scanner or sync client holding the folder.

    Windows refuses to rename a directory while anything has a file in it open,
    and new files are exactly what those programs open. Minutes of GPU time
    should not be thrown away over that.
    """
    for wait in (0.2, 0.5, 1, 2, 4, 8):
        try:
            source.replace(target)
            return
        except PermissionError:
            time.sleep(wait)
    source.replace(target)


class GpuGuard:
    """What this machine's GPU can take, remembered between runs.

    A blue screen leaves no exception to catch, so the size being attempted is
    written down first. If the machine has restarted since, that size is what it
    was doing when it went down, and the limit is halved before anything else.
    """

    def __init__(self, path: Path) -> None:
        self.path = path

    def _read(self) -> Dict[str, int]:
        try:
            return dict(json.loads(self.path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            return {}

    def _write(self, state: Dict[str, int]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as handle:
            json.dump(state, handle)
            handle.flush()
            os.fsync(handle.fileno())  # it has to survive the machine going down

    def limit(self) -> Optional[int]:
        """The token limit, or None if this machine has not been probed."""
        state = self._read()
        booted = time.time() - time.monotonic()
        if state.get("running") and state.get("since", 0) < booted:
            LOGGER.warning("the computer went down during the last clip; using smaller ones")
            self.lower(state["running"])
            state = self._read()
        return state.get("limit")

    def lower(self, tokens: int) -> None:
        self._write({"limit": min(tokens // 2, self._read().get("limit", MAX_TOKENS))})

    def calibrate(self, seconds_per_step: float) -> int:
        """Set the limit from the probe. Never above the size known to work."""
        slowdown = max(1.0, seconds_per_step / PROBE_REFERENCE)
        limit = int(MAX_TOKENS / math.sqrt(slowdown))
        self._write({"limit": limit})
        return limit

    def begin(self, tokens: int) -> None:
        self._write({**self._read(), "running": tokens, "since": int(time.time())})

    def end(self) -> None:
        state = self._read()
        state.pop("running", None)
        state.pop("since", None)
        self._write(state)


class WanBackend:
    """Moving shots from Wan 2.1 T2V 1.3B."""

    name = "wan"
    #: Below procedural (10) on purpose: see the module docstring.
    priority = 1
    #: Every call loads the model onto the one GPU.
    parallel_safe = False

    def __init__(self, config=None) -> None:
        self.config = config
        self._gpu_lost = False
        self.guard = GpuGuard(data_dir() / "gpu.json")

    # -- capability -------------------------------------------------------- #

    def missing(self) -> List[str]:
        gaps = [] if find_binary() else ["sd-cli"]
        folder = models_dir()
        return gaps + [a.filename for a in MODELS if not (folder / a.filename).is_file()]

    def available(self) -> bool:
        return not self.missing()

    def capabilities(self) -> Set[str]:
        return {MOTION} if self.available() else set()

    def describe(self) -> str:
        gaps = self.missing()
        if gaps:
            return f"not installed (missing {', '.join(gaps)}) — run --setup-wan (5.3 GB)"
        return (
            "Wan 2.1 T2V 1.3B via stable-diffusion.cpp; minutes per shot, "
            "so only used with --backend wan"
        )

    # -- rendering --------------------------------------------------------- #

    def _budget(self) -> Dict[str, int]:
        return BUDGETS[getattr(self.config, "preset", "draft")]

    @staticmethod
    def arguments(
        prompt: str, size: Tuple[int, int], frames: int, seed: int, steps: int = STEPS
    ) -> List[str]:
        """Everything that decides the picture, and so also the cache key."""
        width, height = size
        return [
            "--mode", "vid_gen",
            "--prompt", f"{prompt}<lora:{Path(LORA.filename).stem}:1>",
            "--width", str(width),
            "--height", str(height),
            "--video-frames", str(frames),
            "--fps", str(FRAME_RATE),
            "--steps", str(steps),
            # No guidance pass, which is half the speed-up. It also means a
            # negative prompt would be ignored, so none is sent.
            "--cfg-scale", "1.0",
            "--flow-shift", "5.0",
            "--sampling-method", "lcm",
            "--seed", str(int(seed)),
        ]

    def _clip_dir(self, arguments: Sequence[str]) -> Path:
        blob = "\0".join([*(asset.sha256 for asset in MODELS), *arguments])
        # Beside the weights rather than in the project's own cache: a synced
        # folder locks files as they are written, and clips are large.
        return data_dir() / "clips" / hashlib.sha256(blob.encode("utf-8")).hexdigest()[:20]

    def render(self, request: ShotRequest) -> ShotVisual:
        budget = self._budget()
        frame_count = clip_frames(request.duration, budget["max_frames"])
        size = fit_size(request.frame_size, budget["pixels"], frame_count, self._limit())
        arguments = self.arguments(request.prompt, size, frame_count, request.seed)
        clip = self._clip_dir(arguments)
        if not clip.is_dir():
            self._generate(arguments, clip, clip_tokens(size, frame_count))
        frames = []
        for path in sorted(clip.glob("*.jpg")):
            with Image.open(path) as handle:
                frames.append(handle.convert("RGB"))
        return ShotVisual(
            backend=self.name, frames=frames, frame_rate=float(FRAME_RATE), used={MOTION}
        )

    def _limit(self) -> int:
        """This machine's token limit, probing for it the first time."""
        known = self.guard.limit()
        if known is not None:
            return min(known, MAX_TOKENS)
        LOGGER.info("first use: timing this GPU with a tiny clip to pick a safe size")
        arguments = self.arguments("green grass", PROBE_SIZE, PROBE_FRAMES, 1, steps=2)
        clip = self._clip_dir(arguments)
        shutil.rmtree(clip, ignore_errors=True)  # a cached clip would time nothing
        output = self._generate(arguments, clip, clip_tokens(PROBE_SIZE, PROBE_FRAMES))
        # The last step: the first one also pays for compiling shaders.
        steps = re.findall(r"2/2 -\s*([\d.]+)(s/it|it/s)", output)
        if not steps:
            raise RuntimeError("could not time this GPU, so no clip size is known to be safe")
        value, unit = float(steps[0][0]), steps[0][1]
        limit = self.guard.calibrate(value if unit == "s/it" else 1.0 / max(value, 0.01))
        LOGGER.info("this GPU's safe clip size is %d tokens (ceiling %d)", limit, MAX_TOKENS)
        return limit

    def _generate(self, arguments: Sequence[str], clip: Path, tokens: int) -> str:
        """Run sd-cli into ``clip`` and return its log."""
        if tokens > MAX_TOKENS:
            raise RuntimeError(f"a clip of {tokens} tokens could reset the GPU")
        if self._gpu_lost:
            raise RuntimeError("the GPU driver was reset earlier in this film; not trying again")
        binary = find_binary()
        if binary is None:
            raise RuntimeError("sd-cli is not installed; run --setup-wan")
        folder = models_dir()
        clip.parent.mkdir(parents=True, exist_ok=True)
        # Generated beside and renamed, so a cancelled run never leaves half a
        # clip that a later render would mistake for a finished one.
        scratch = Path(tempfile.mkdtemp(prefix="part-", dir=clip.parent))
        log = clip.parent / f"{clip.name}.log"
        command = [
            str(binary.resolve()),
            *arguments,
            "--diffusion-model", str((folder / DIFFUSION.filename).resolve()),
            "--t5xxl", str((folder / TEXT_ENCODER.filename).resolve()),
            "--tae", str((folder / DECODER.filename).resolve()),
            "--lora-model-dir", str(folder.resolve()),
            # Without flash attention a 480p clip does not fit in 8 GB.
            "--attn-type", "off,diffusion=flash",
            "--output", str(scratch.resolve() / "%04d.png"),
        ]
        started = time.time()
        self.guard.begin(tokens)
        LOGGER.info("generating a clip; this takes minutes. Progress: %s", log)
        try:
            with open(log, "wb") as handle:
                done = subprocess.run(
                    command,
                    stdin=subprocess.DEVNULL,
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                    timeout=TIMEOUT_SECONDS,
                    # Flash attention plus cooperative matrices crashes sd-cli
                    # (access violation) on AMD's Windows driver, Radeon 780M.
                    # Either alone works, and flash is the one that is needed.
                    env={**os.environ, "GGML_VK_DISABLE_COOPMAT": "1"},
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            output = log.read_text(encoding="utf-8", errors="replace").strip()
            produced = len(list(scratch.glob("*.png")))
            if done.returncode != 0 or produced < 2:
                # Carrying on after a driver reset is how a failed shot becomes
                # a crashed computer, so the rest of the film is not attempted.
                if "ErrorDeviceLost" in output:
                    self._gpu_lost = True
                    self.guard.lower(tokens)
                tail = output[-400:]
                raise RuntimeError(
                    f"sd-cli exited {done.returncode} with {produced} frame(s): {tail}"
                )
            for path in scratch.glob("*.png"):
                # About a tenth of the size, with no visible difference: a film's
                # worth of PNGs is hundreds of megabytes in the project folder.
                with Image.open(path) as frame:
                    frame.convert("RGB").save(path.with_suffix(".jpg"), quality=95, subsampling=0)
                path.unlink()
            _rename(scratch, clip)
        finally:
            self.guard.end()
            shutil.rmtree(scratch, ignore_errors=True)
        LOGGER.info("clip ready in %.0fs", time.time() - started)
        return output


# --------------------------------------------------------------------------- #
# Setup
# --------------------------------------------------------------------------- #


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download(asset: Asset, folder: Path, say: Callable[[str], None] = print) -> Path:
    """Fetch one pinned file, resuming a partial one, and verify its checksum."""
    target = folder / asset.filename
    if target.is_file() and target.stat().st_size == asset.size:
        say(f"  have {asset.filename}")
        return target
    folder.mkdir(parents=True, exist_ok=True)
    partial = folder / f"{asset.filename}.part"
    offset = partial.stat().st_size if partial.is_file() else 0
    if offset > asset.size:
        partial.unlink()
        offset = 0
    if offset < asset.size:
        headers = {"User-Agent": "video-gen"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        request = urllib.request.Request(asset.url, headers=headers)
        with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310 - pinned https
            if offset and response.status != 206:
                offset = 0  # the server ignored the range, so start again
            with open(partial, "ab" if offset else "wb") as handle:
                received, step = offset, -1
                while True:
                    block = response.read(1 << 20)
                    if not block:
                        break
                    handle.write(block)
                    received += len(block)
                    if received * 20 // asset.size > step:
                        step = received * 20 // asset.size
                        say(f"  {asset.filename}: {received / 1e9:.2f} / {asset.size / 1e9:.2f} GB")
    if partial.stat().st_size < asset.size:
        # Kept, unlike a corrupt file: running again resumes from here.
        raise RuntimeError(f"{asset.filename}: connection dropped; run --setup-wan again to resume")
    if _sha256(partial) != asset.sha256:
        partial.unlink()
        raise RuntimeError(f"{asset.filename} failed its checksum and was discarded")
    partial.replace(target)
    return target


def setup(say: Callable[[str], None] = print) -> None:
    """Install everything `--backend wan` needs. Safe to run again."""
    if find_binary() is None:
        if sys.platform != "win32":
            raise RuntimeError(
                "install sd-cli from https://github.com/leejet/stable-diffusion.cpp/releases "
                f"and put it on PATH, or set {ENV_BINARY}; then run --setup-wan again"
            )
        home = data_dir() / "sdcpp"
        archive = download(RUNTIME, home, say)
        with zipfile.ZipFile(archive) as bundle:
            bundle.extractall(home / "bin")
        archive.unlink()
    for asset in MODELS:
        download(asset, models_dir(), say)
