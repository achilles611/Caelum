from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable
import re
import shutil
import subprocess
import time
import unicodedata


@dataclass
class PiperResult:
    ok: bool
    output_path: Path | None
    detail: str = ""


class PiperService:
    """Small wrapper around a local Piper executable."""

    def __init__(
        self,
        executable_path: str,
        model_path: str,
        config_path: str,
        output_dir: str,
        speaker: int | None = None,
        length_scale: float | None = None,
        noise_scale: float | None = None,
        noise_w_scale: float | None = None,
        sentence_silence: float | None = None,
    ) -> None:
        self.executable_path = Path(executable_path) if executable_path else None
        self.model_path = Path(model_path) if model_path else None
        self.config_path = Path(config_path) if config_path else None
        self.output_dir = Path(output_dir) if output_dir else Path("data/audio")
        self.speaker = speaker
        self.length_scale = length_scale
        self.noise_scale = noise_scale
        self.noise_w_scale = noise_w_scale
        self.sentence_silence = sentence_silence
        self.python_path = None
        if self.executable_path is not None:
            sibling_python = self.executable_path.parent / "python.exe"
            if sibling_python.exists():
                self.python_path = sibling_python

    def is_available(self) -> bool:
        return (
            self.executable_path is not None
            and self.model_path is not None
            and self.config_path is not None
            and self.executable_path.exists()
            and self.model_path.exists()
            and self.config_path.exists()
        )

    def _build_command(self, output_path: Path) -> list[str]:
        if self.python_path is not None:
            command = [
                str(self.python_path),
                "-m",
                "piper",
                "--model",
                str(self.model_path),
                "--config",
                str(self.config_path),
                "--output_file",
                str(output_path),
            ]
        else:
            command = [
                str(self.executable_path),
                "--model",
                str(self.model_path),
                "--config",
                str(self.config_path),
                "--output_file",
                str(output_path),
            ]

        if self.speaker is not None:
            command.extend(["--speaker", str(self.speaker)])
        if self.length_scale is not None:
            command.extend(["--length-scale", str(self.length_scale)])
        if self.noise_scale is not None:
            command.extend(["--noise-scale", str(self.noise_scale)])
        if self.noise_w_scale is not None:
            command.extend(["--noise-w-scale", str(self.noise_w_scale)])
        if self.sentence_silence is not None:
            command.extend(["--sentence-silence", str(self.sentence_silence)])

        return command

    @staticmethod
    def _normalize_for_tts(text: str, preserve_line_breaks: bool = False) -> str:
        normalized = unicodedata.normalize("NFKC", text)
        replacements = {
            "\u2022": "- ",
            "*": "- ",
            "\u2014": ", ",
            "\u2013": ", ",
            "\u2026": "...",
            "â€¢": "- ",
            "â€”": ", ",
            "â€“": ", ",
            "â€¦": "...",
            "â€™": "'",
            "â€œ": "\"",
            "â€\x9d": "\"",
        }
        for source, target in replacements.items():
            normalized = normalized.replace(source, target)

        normalized = re.sub(r"[^\w\s.,!?':-]", "", normalized)
        if preserve_line_breaks:
            normalized = re.sub(r"[ \t]+", " ", normalized)
            normalized = re.sub(r"\n{3,}", "\n\n", normalized).strip()
        else:
            normalized = re.sub(r"\s+", " ", normalized).strip()
        return normalized

    @staticmethod
    def _prepare_text(text: str) -> str:
        normalized = PiperService._normalize_for_tts(text, preserve_line_breaks=True)
        lines = [line.strip(" -") for line in normalized.splitlines() if line.strip()]
        if len(lines) > 1:
            spoken_lines = [PiperService._prepare_line_for_speech(line) for line in lines]
            spoken_body = ". ".join(line for line in spoken_lines if line)
            if spoken_body:
                return f"Here are the key points. {spoken_body}"

        return PiperService._normalize_for_tts(normalized)

    @staticmethod
    def _prepare_line_for_speech(text: str) -> str:
        return PiperService._normalize_for_tts(text).strip(" -")

    def speak(self, text: str) -> PiperResult:
        if not self.is_available():
            return PiperResult(
                ok=False,
                output_path=None,
                detail="Piper executable or model files are missing from the configured paths.",
            )

        self.output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = self.output_dir / f"speech_{timestamp}.wav"

        command = self._build_command(output_path)
        safe_text = self._prepare_text(text)

        try:
            completed = subprocess.run(
                command,
                input=safe_text,
                text=True,
                encoding="utf-8",
                errors="replace",
                capture_output=True,
                check=True,
            )
        except FileNotFoundError:
            return PiperResult(
                ok=False,
                output_path=None,
                detail="The configured Piper executable could not be started.",
            )
        except PermissionError as exc:
            return PiperResult(
                ok=False,
                output_path=None,
                detail=f"Failed to launch Piper: {exc}",
            )
        except subprocess.CalledProcessError as exc:
            detail = exc.stderr.strip() or exc.stdout.strip() or "Piper synthesis failed."
            return PiperResult(
                ok=False,
                output_path=None,
                detail=detail,
            )

        if not output_path.exists() or output_path.stat().st_size == 0:
            detail = completed.stderr.strip() or completed.stdout.strip() or "Piper did not produce an audio file."
            return PiperResult(ok=False, output_path=None, detail=detail)

        return PiperResult(ok=True, output_path=output_path)

    def play(
        self,
        output_path: Path,
        should_stop: Callable[[], bool] | None = None,
    ) -> PiperResult:
        if not output_path.exists():
            return PiperResult(ok=False, output_path=None, detail="Audio file was not created.")

        powershell = shutil.which("powershell")
        if not powershell:
            return PiperResult(
                ok=False,
                output_path=output_path,
                detail="PowerShell is unavailable for audio playback.",
            )

        escaped_path = str(output_path).replace("'", "''")
        command = [
            powershell,
            "-NoProfile",
            "-Command",
            (
                "Add-Type -AssemblyName presentationCore; "
                f"$player = New-Object System.Media.SoundPlayer '{escaped_path}'; "
                "$player.PlaySync()"
            ),
        ]

        if should_stop is not None:
            return self._play_interruptible(command, output_path, should_stop)

        try:
            subprocess.run(
                command,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=True,
            )
        except subprocess.CalledProcessError as exc:
            return PiperResult(
                ok=False,
                output_path=output_path,
                detail=exc.stderr.strip() or "Audio playback failed.",
            )

        return PiperResult(ok=True, output_path=output_path)

    def _play_interruptible(
        self,
        command: list[str],
        output_path: Path,
        should_stop: Callable[[], bool],
    ) -> PiperResult:
        try:
            process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
        except OSError as exc:
            return PiperResult(
                ok=False,
                output_path=output_path,
                detail=f"Audio playback failed to start: {exc}",
            )

        while process.poll() is None:
            try:
                stop_requested = should_stop()
            except Exception:
                stop_requested = False
            if stop_requested:
                process.terminate()
                try:
                    process.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=1.0)
                return PiperResult(
                    ok=False,
                    output_path=output_path,
                    detail="Audio playback interrupted.",
                )
            time.sleep(0.05)

        stdout, stderr = process.communicate()
        if process.returncode != 0:
            return PiperResult(
                ok=False,
                output_path=output_path,
                detail=(stderr or stdout or "Audio playback failed.").strip(),
            )

        return PiperResult(ok=True, output_path=output_path)
