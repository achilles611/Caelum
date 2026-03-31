from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import shutil
import subprocess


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
    ) -> None:
        self.executable_path = Path(executable_path) if executable_path else None
        self.model_path = Path(model_path) if model_path else None
        self.config_path = Path(config_path) if config_path else None
        self.output_dir = Path(output_dir) if output_dir else Path("data/audio")

    def is_available(self) -> bool:
        return (
            self.executable_path is not None
            and self.model_path is not None
            and self.config_path is not None
            and self.executable_path.exists()
            and self.model_path.exists()
            and self.config_path.exists()
        )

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

        command = [
            str(self.executable_path),
            "--model",
            str(self.model_path),
            "--config",
            str(self.config_path),
            "--output_file",
            str(output_path),
        ]

        try:
            subprocess.run(
                command,
                input=text,
                text=True,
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
            return PiperResult(
                ok=False,
                output_path=None,
                detail=exc.stderr.strip() or exc.stdout.strip() or "Piper synthesis failed.",
            )

        return PiperResult(ok=True, output_path=output_path)

    def play(self, output_path: Path) -> PiperResult:
        if not output_path.exists():
            return PiperResult(ok=False, output_path=None, detail="Audio file was not created.")

        powershell = shutil.which("powershell")
        if not powershell:
            return PiperResult(
                ok=False,
                output_path=output_path,
                detail="PowerShell is unavailable for audio playback.",
            )

        command = [
            powershell,
            "-NoProfile",
            "-Command",
            (
                "Add-Type -AssemblyName presentationCore; "
                f"$player = New-Object System.Media.SoundPlayer '{output_path}'; "
                "$player.PlaySync()"
            ),
        ]

        try:
            subprocess.run(command, capture_output=True, text=True, check=True)
        except subprocess.CalledProcessError as exc:
            return PiperResult(
                ok=False,
                output_path=output_path,
                detail=exc.stderr.strip() or "Audio playback failed.",
            )

        return PiperResult(ok=True, output_path=output_path)
