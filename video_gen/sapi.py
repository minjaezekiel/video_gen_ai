"""Windows speech, through the SAPI voices every Windows install already has.

Driven over COM from the PowerShell that ships with Windows, so there is
nothing to install and no dependency to add. COM rather than .NET's
``System.Speech`` for one reason: ``System.Speech`` only lists the legacy
"Desktop" voices, while a SAPI token category can also be pointed at the
OneCore registry key, which is where every voice added from Windows Settings
(and "Microsoft Mark", present by default) lives.

Text and paths travel as environment variables, never spliced into the script:
a line of dialogue is user input, and quotes or ``$(...)`` in it must stay text.
"""

from __future__ import annotations

import base64
import functools
import locale
import logging
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Sequence

LOGGER = logging.getLogger("video_gen.sapi")

#: What `system_tts_command()` returns for this engine. Not an executable name.
COMMAND = "sapi"

_CATEGORIES = r"""
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding $false
$tokens = @()
foreach ($id in 'HKEY_LOCAL_MACHINE\SOFTWARE\Microsoft\Speech_OneCore\Voices',
                'HKEY_LOCAL_MACHINE\SOFTWARE\Microsoft\Speech\Voices') {
  try {
    $category = New-Object -ComObject SAPI.SpObjectTokenCategory
    $category.SetId($id, $false)
    foreach ($token in $category.EnumerateTokens()) { $tokens += $token }
  } catch { }
}
"""

_LIST = _CATEGORIES + r"""
foreach ($t in $tokens) {
  '{0}|{1}|{2}|{3}' -f $t.GetAttribute('Name'), $t.GetAttribute('Gender'),
                       $t.GetAttribute('Age'), $t.GetAttribute('Language')
}
"""

# Format 22 is SAFT22kHz16BitMono; stream mode 3 is create-for-write; speak
# flag 16 is SVSFIsNotXML, without which a line containing "<" is parsed as markup.
_SPEAK = _CATEGORIES + r"""
$voice = New-Object -ComObject SAPI.SpVoice
foreach ($t in $tokens) {
  if ($t.GetAttribute('Name') -eq $env:VIDEO_GEN_TTS_VOICE) { $voice.Voice = $t; break }
}
$stream = New-Object -ComObject SAPI.SpFileStream
$stream.Format.Type = 22
$stream.Open($env:VIDEO_GEN_TTS_OUT, 3, $false)
try {
  $voice.AudioOutputStream = $stream
  $voice.Rate = [int]$env:VIDEO_GEN_TTS_RATE
  [void]$voice.Speak($env:VIDEO_GEN_TTS_TEXT, 16)
} finally { $stream.Close() }
"""


def available() -> bool:
    return sys.platform == "win32" and shutil.which("powershell") is not None


def _run(script: str, timeout: float, **variables: str) -> str:
    encoded = base64.b64encode(script.encode("utf-16-le")).decode("ascii")
    done = subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded],
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        env={**os.environ, **variables},
        stdin=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if done.returncode != 0:
        raise RuntimeError(f"SAPI failed: {done.stderr.strip()[-300:] or done.returncode}")
    return done.stdout


def parse_voices(listing: str) -> List[Dict[str, str]]:
    """`Name|Gender|Age|LCID` rows -> dicts, one per distinct voice.

    The same performer is usually registered twice, as "Microsoft Zira" and
    "Microsoft Zira Desktop". Offering both would cast two characters who sound
    identical while appearing distinct, so the pair collapses to one.
    """
    rows: List[Dict[str, str]] = []
    seen = set()
    for line in listing.splitlines():
        parts = [part.strip() for part in line.split("|")]
        if len(parts) != 4 or not parts[0]:
            continue
        name, gender, age, language = parts
        identity = name.lower().replace(" desktop", "")
        if identity in seen:
            continue
        seen.add(identity)
        try:
            # Language is a hex LCID list such as "409" or "809;9".
            tag = locale.windows_locale.get(int(language.split(";")[0], 16), "")
        except ValueError:
            tag = ""
        rows.append(
            {
                "name": name,
                "gender": gender.lower() if gender.lower() in ("male", "female") else "unknown",
                "age": {"child": "child", "teen": "child", "senior": "elder"}.get(
                    age.lower(), "adult"
                ),
                "locale": tag or "en_US",
            }
        )
    return rows


@functools.lru_cache(maxsize=1)
def _listing() -> str:
    # Voices do not change mid-run, and each PowerShell start costs about half
    # a second. A failure raises, so it is never cached.
    return _run(_LIST, timeout=30)


def list_voices() -> List[Dict[str, str]]:
    try:
        return parse_voices(_listing())
    except Exception as exc:  # noqa: BLE001 - no listing just means no voices
        LOGGER.warning("could not enumerate Windows voices: %s", exc)
        return []


def resolve_voice(name: str, gender: str, voices: Sequence[Dict[str, str]]) -> str:
    """The installed voice to use for a stored profile.

    Screenplays and character files are shared between machines, so a profile
    may name a macOS or espeak voice. SAPI would silently use the default for
    all of them, giving every character one voice and often the wrong gender.
    """
    from .model import stable_seed

    if any(v["name"] == name for v in voices):
        return name
    fitting = [v for v in voices if v["gender"] == gender] or list(voices)
    if not fitting:
        return ""
    return fitting[stable_seed(name) % len(fitting)]["name"]


def sapi_rate(multiplier: float) -> int:
    """SAPI's -10..10 scale, where +10 is documented as three times the speed."""
    return max(-10, min(10, round(10 * math.log(max(0.1, multiplier), 3))))


def speak(text: str, voice: str, rate: float, out_path: Path, gender: str = "") -> None:
    """Write one line as a 22 kHz mono wav. Pitch is applied by the caller."""
    _run(
        _SPEAK,
        timeout=180,
        VIDEO_GEN_TTS_TEXT=text,
        VIDEO_GEN_TTS_VOICE=resolve_voice(voice, gender, list_voices()),
        VIDEO_GEN_TTS_RATE=str(sapi_rate(rate)),
        VIDEO_GEN_TTS_OUT=str(Path(out_path).resolve()),
    )
