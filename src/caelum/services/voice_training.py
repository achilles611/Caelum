from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
import json
import re
from typing import Any

import yaml

from .stt import WhisperCppSpeechService


STOPWORD_TOKENS = {"and", "goodbye", "help", "hey", "me"}


@dataclass(frozen=True)
class VoiceTrainingCaptureSummary:
    sample_count: int
    takes_per_phrase: int
    samples_dir: Path
    manifest_path: Path


@dataclass(frozen=True)
class VoiceTrainingAnalysisSummary:
    sample_count: int
    match_count: int
    mismatch_count: int
    report_path: Path
    generated_corrections_path: Path
    corrections: dict[str, str]


class VoiceTrainingService:
    def __init__(self, base_dir: Path, generated_corrections_path: Path) -> None:
        self.base_dir = base_dir
        self.samples_dir = self.base_dir / "samples"
        self.manifest_path = self.base_dir / "manifest.json"
        self.report_path = self.base_dir / "analysis_report.json"
        self.generated_corrections_path = generated_corrections_path

    @staticmethod
    def default_phrases(assistant_name: str, primary_user_name: str) -> list[str]:
        return [
            assistant_name,
            f"Hey {assistant_name}",
            f"{assistant_name} help me",
            f"goodbye {assistant_name}",
            primary_user_name,
            "Shy",
            "Oryon",
            f"{primary_user_name} and Shy",
            f"{primary_user_name} and Oryon",
        ]

    def record_samples(
        self,
        stt: WhisperCppSpeechService,
        phrases: list[str],
        takes_per_phrase: int = 3,
    ) -> VoiceTrainingCaptureSummary:
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.samples_dir.mkdir(parents=True, exist_ok=True)

        samples: list[dict[str, Any]] = []
        sample_number = 0

        print("\nVoice training capture")
        print("Record each phrase in your normal speaking voice.")
        print("Try to say it the same way you would during a real conversation.")

        for phrase in phrases:
            for take in range(1, takes_per_phrase + 1):
                sample_number += 1
                slug = self._slugify(phrase)
                wav_path = self.samples_dir / f"{sample_number:03d}_{slug}_take{take}.wav"

                print(f"\nSample {sample_number}: '{phrase}' (take {take}/{takes_per_phrase})")
                stt.record_push_to_talk(wav_path)

                samples.append(
                    {
                        "phrase": phrase,
                        "take": take,
                        "wav_path": str(wav_path),
                    }
                )
                self._write_manifest(samples)

        return VoiceTrainingCaptureSummary(
            sample_count=len(samples),
            takes_per_phrase=takes_per_phrase,
            samples_dir=self.samples_dir,
            manifest_path=self.manifest_path,
        )

    def analyze_samples(self, stt: WhisperCppSpeechService) -> VoiceTrainingAnalysisSummary:
        manifest = self._load_manifest()
        if not manifest:
            raise RuntimeError(
                f"No voice training manifest was found at {self.manifest_path}. Record samples first."
            )

        results: list[dict[str, Any]] = []
        suggestion_counts: dict[tuple[str, str], int] = {}
        match_count = 0

        for item in manifest:
            phrase = str(item["phrase"])
            wav_path = Path(str(item["wav_path"]))
            transcript_result = stt.transcribe_audio_file(wav_path, apply_corrections=False)
            if not transcript_result.ok:
                results.append(
                    {
                        "phrase": phrase,
                        "wav_path": str(wav_path),
                        "ok": False,
                        "detail": transcript_result.detail,
                    }
                )
                continue

            transcript = transcript_result.text
            expected_normalized = self._normalize_text(phrase)
            heard_normalized = self._normalize_text(transcript)
            matched = expected_normalized == heard_normalized
            if matched:
                match_count += 1

            for raw_token, expected_token in self._collect_token_suggestions(transcript, phrase):
                suggestion_counts[(raw_token, expected_token)] = (
                    suggestion_counts.get((raw_token, expected_token), 0) + 1
                )

            results.append(
                {
                    "phrase": phrase,
                    "wav_path": str(wav_path),
                    "ok": True,
                    "matched": matched,
                    "heard": transcript,
                    "expected_normalized": expected_normalized,
                    "heard_normalized": heard_normalized,
                }
            )

        corrections = {
            raw: expected
            for (raw, expected), _count in sorted(
                suggestion_counts.items(),
                key=lambda item: (-item[1], item[0][0], item[0][1]),
            )
        }

        report = {
            "sample_count": len(manifest),
            "match_count": match_count,
            "mismatch_count": len(manifest) - match_count,
            "suggestions": [
                {"heard": raw, "expected": expected, "count": count}
                for (raw, expected), count in sorted(
                    suggestion_counts.items(),
                    key=lambda item: (-item[1], item[0][0], item[0][1]),
                )
            ],
            "results": results,
        }

        self.report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        self.generated_corrections_path.parent.mkdir(parents=True, exist_ok=True)
        self.generated_corrections_path.write_text(
            yaml.safe_dump(corrections, sort_keys=True) if corrections else "{}\n",
            encoding="utf-8",
        )

        return VoiceTrainingAnalysisSummary(
            sample_count=len(manifest),
            match_count=match_count,
            mismatch_count=len(manifest) - match_count,
            report_path=self.report_path,
            generated_corrections_path=self.generated_corrections_path,
            corrections=corrections,
        )

    def _write_manifest(self, samples: list[dict[str, Any]]) -> None:
        payload = {"samples": samples}
        self.manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _load_manifest(self) -> list[dict[str, Any]]:
        if not self.manifest_path.exists():
            return []

        payload = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        samples = payload.get("samples", [])
        return [item for item in samples if isinstance(item, dict)]

    @staticmethod
    def _normalize_text(text: str) -> str:
        lowered = text.lower()
        lowered = re.sub(r"[^a-z0-9'\s]+", " ", lowered)
        lowered = re.sub(r"\s+", " ", lowered)
        return lowered.strip()

    @staticmethod
    def _tokenize_with_case(text: str) -> list[tuple[str, str]]:
        return [(token.lower(), token) for token in re.findall(r"[A-Za-z0-9']+", text)]

    def _collect_token_suggestions(self, heard: str, expected: str) -> list[tuple[str, str]]:
        heard_tokens = self._tokenize_with_case(heard)
        expected_tokens = self._tokenize_with_case(expected)
        matcher = SequenceMatcher(
            a=[token for token, _display in heard_tokens],
            b=[token for token, _display in expected_tokens],
        )

        suggestions: list[tuple[str, str]] = []
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag != "replace":
                continue
            if (i2 - i1) != 1 or (j2 - j1) != 1:
                continue

            raw_lower, _raw_display = heard_tokens[i1]
            expected_lower, expected_display = expected_tokens[j1]
            if raw_lower == expected_lower:
                continue
            if raw_lower in STOPWORD_TOKENS or expected_lower in STOPWORD_TOKENS:
                continue
            if len(raw_lower) < 3 or len(expected_lower) < 3:
                continue

            suggestions.append((raw_lower, expected_display))

        return suggestions

    @staticmethod
    def _slugify(text: str) -> str:
        slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
        return slug or "sample"
