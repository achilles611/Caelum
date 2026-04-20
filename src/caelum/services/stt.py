from __future__ import annotations

from array import array
from dataclasses import dataclass, field
from pathlib import Path
from queue import Empty, Queue
import contextlib
import re
import subprocess
import threading
import time
import wave
from typing import Callable

import sounddevice as sd


@dataclass
class SpeechResult:
    ok: bool
    text: str
    detail: str = ""
    raw_text: str = ""
    rewrite_log: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class VadSettings:
    speech_threshold: float = 0.018
    silence_duration_sec: float = 0.8
    min_speech_sec: float = 0.45
    max_segment_sec: float = 12.0
    blocksize: int = 4000


@dataclass(frozen=True)
class ContextualConfusionCandidate:
    canonical: str
    forms: tuple[str, ...]
    context: tuple[str, ...]
    exact_match_bonus: int = 2
    form_match_bonus: int = 1


@dataclass(frozen=True)
class ContextualConfusionRule:
    name: str
    candidates: tuple[ContextualConfusionCandidate, ...]
    window: int = 4
    min_score: int = 2
    min_margin: int = 1


class WhisperCppSpeechService:
    """Offline push-to-talk speech recognition using whisper.cpp."""

    def __init__(
        self,
        executable_path: str,
        model_path: str,
        language: str = "en",
        threads: int = 4,
        device_index: int | None = None,
        sample_rate: int | None = None,
        recordings_dir: str = "data/stt",
        keep_recordings: bool = False,
        initial_prompt: str = "",
        corrections: dict[str, str] | None = None,
        contextual_confusions: list[dict[str, object]] | None = None,
    ) -> None:
        self.executable_path = Path(executable_path) if executable_path else None
        self.model_path = Path(model_path) if model_path else None
        self.language = language or "en"
        self.threads = max(1, int(threads))
        self.device_index = device_index
        self.sample_rate = sample_rate
        self.recordings_dir = Path(recordings_dir) if recordings_dir else Path("data/stt")
        self.keep_recordings = keep_recordings
        self.initial_prompt = initial_prompt.strip()
        self.corrections = {
            source.strip(): target.strip()
            for source, target in (corrections or {}).items()
            if source and target
        }
        self.contextual_confusions = self._build_contextual_confusions(contextual_confusions or [])

    def is_available(self) -> bool:
        return (
            self.executable_path is not None
            and self.model_path is not None
            and self.executable_path.exists()
            and self.model_path.exists()
        )

    def list_input_devices(self) -> list[str]:
        devices = sd.query_devices()
        lines: list[str] = []
        for index, device in enumerate(devices):
            if int(device["max_input_channels"]) <= 0:
                continue
            marker = "*" if index == sd.default.device[0] else " "
            lines.append(
                f"{marker} {index}: {device['name']} (default_samplerate={int(device['default_samplerate'])})"
            )
        return lines

    def transcribe_push_to_talk(
        self,
        recording_state_callback: Callable[[bool], None] | None = None,
        audio_chunk_callback: Callable[[bytes], None] | None = None,
        transcribing_state_callback: Callable[[bool], None] | None = None,
    ) -> SpeechResult:
        if not self.is_available():
            return SpeechResult(
                ok=False,
                text="",
                detail="whisper.cpp executable or model path is missing.",
            )

        self.recordings_dir.mkdir(parents=True, exist_ok=True)
        wav_path = self.recordings_dir / "whisper_input.wav"

        try:
            self.record_push_to_talk(
                wav_path,
                recording_state_callback=recording_state_callback,
                audio_chunk_callback=audio_chunk_callback,
            )
            self._notify_recording_state(transcribing_state_callback, True)
            speech = self.transcribe_audio_file(wav_path)
        except Exception as exc:
            if not self.keep_recordings:
                self._cleanup_paths(wav_path)
            return SpeechResult(ok=False, text="", detail=str(exc))
        finally:
            self._notify_recording_state(transcribing_state_callback, False)

        if not self.keep_recordings:
            self._cleanup_paths(wav_path)

        return speech

    def iter_transcribe_vad(
        self,
        *,
        settings: VadSettings | None = None,
        wake_word: str | None = None,
        recording_state_callback: Callable[[bool], None] | None = None,
        audio_chunk_callback: Callable[[bytes], None] | None = None,
        transcribing_state_callback: Callable[[bool], None] | None = None,
        vad_event_callback: Callable[[str], None] | None = None,
        stop_event: threading.Event | None = None,
    ):
        if not self.is_available():
            yield SpeechResult(
                ok=False,
                text="",
                detail="whisper.cpp executable or model path is missing.",
            )
            return

        active_settings = settings or VadSettings()
        self.recordings_dir.mkdir(parents=True, exist_ok=True)
        stop = stop_event or threading.Event()

        try:
            sample_rate = self.sample_rate or int(
                sd.query_devices(self.device_index, "input")["default_samplerate"]
            )
        except Exception as exc:  # pragma: no cover - device-specific branch
            yield SpeechResult(ok=False, text="", detail=f"Could not read input device settings: {exc}")
            return

        audio_queue: Queue[bytes] = Queue()

        def callback(indata: bytes, frames: int, time_info: object, status: object) -> None:
            del frames, time_info
            if status:
                self._notify_vad_event(vad_event_callback, f"audio status: {status}")
            chunk = bytes(indata)
            audio_queue.put(chunk)
            self._notify_audio_chunk(audio_chunk_callback, chunk)

        segment_chunks: list[bytes] = []
        segment_index = 0
        speech_active = False
        speech_started_at = 0.0
        last_voice_at = 0.0
        wake = (wake_word or "").strip().lower()

        self._notify_vad_event(vad_event_callback, "vad stream start")
        self._notify_vad_event(
            vad_event_callback,
            f"mic capture start sample_rate={sample_rate} blocksize={active_settings.blocksize}",
        )
        try:
            with sd.RawInputStream(
                samplerate=sample_rate,
                blocksize=active_settings.blocksize,
                device=self.device_index,
                dtype="int16",
                channels=1,
                callback=callback,
            ):
                while not stop.is_set():
                    try:
                        chunk = audio_queue.get(timeout=0.1)
                    except Empty:
                        continue

                    now = time.monotonic()
                    rms = self._calculate_rms(chunk)
                    voiced = rms >= active_settings.speech_threshold

                    if voiced and not speech_active:
                        speech_active = True
                        speech_started_at = now
                        last_voice_at = now
                        segment_chunks = []
                        self._notify_recording_state(recording_state_callback, True)
                        self._notify_vad_event(vad_event_callback, f"vad speech start rms={rms:.3f}")

                    if not speech_active:
                        continue

                    segment_chunks.append(chunk)
                    if voiced:
                        last_voice_at = now

                    segment_age = now - speech_started_at
                    silence_age = now - last_voice_at
                    should_close = (
                        silence_age >= active_settings.silence_duration_sec
                        or segment_age >= active_settings.max_segment_sec
                    )
                    if not should_close:
                        continue

                    self._notify_recording_state(recording_state_callback, False)
                    self._notify_vad_event(vad_event_callback, f"vad speech end duration={segment_age:.2f}s")
                    speech_active = False

                    if segment_age < active_settings.min_speech_sec:
                        self._notify_vad_event(vad_event_callback, "vad segment discarded: too short")
                        segment_chunks = []
                        continue

                    segment_index += 1
                    wav_path = self.recordings_dir / f"vad_input_{segment_index}.wav"
                    try:
                        self._write_wav(wav_path, segment_chunks, sample_rate)
                        self._notify_recording_state(transcribing_state_callback, True)
                        self._notify_vad_event(vad_event_callback, "transcription start")
                        speech = self.transcribe_audio_file(wav_path)
                    finally:
                        self._notify_recording_state(transcribing_state_callback, False)
                        self._notify_vad_event(vad_event_callback, "transcription end")
                        if not self.keep_recordings:
                            self._cleanup_paths(wav_path)
                    segment_chunks = []

                    if not speech.ok:
                        yield speech
                        continue

                    if wake:
                        normalized = speech.text.lower()
                        if wake not in normalized:
                            self._notify_vad_event(vad_event_callback, "wake word not detected")
                            continue
                        self._notify_vad_event(vad_event_callback, f"wake word detected: {wake_word}")
                        speech.text = self._strip_wake_word(speech.text, wake_word or "")
                        if not speech.text:
                            continue

                    yield speech
        except Exception as exc:  # pragma: no cover - device-specific branch
            yield SpeechResult(ok=False, text="", detail=f"VAD microphone capture failed: {exc}")
        finally:
            if speech_active:
                self._notify_recording_state(recording_state_callback, False)
            self._notify_vad_event(vad_event_callback, "mic capture stop")
            self._notify_vad_event(vad_event_callback, "vad stream stop")

    def record_push_to_talk(
        self,
        wav_path: Path,
        recording_state_callback: Callable[[bool], None] | None = None,
        audio_chunk_callback: Callable[[bytes], None] | None = None,
    ) -> Path:
        sample_rate, recorded_chunks = self._capture_push_to_talk_audio(
            recording_state_callback=recording_state_callback,
            audio_chunk_callback=audio_chunk_callback,
        )
        wav_path.parent.mkdir(parents=True, exist_ok=True)
        self._write_wav(wav_path, recorded_chunks, sample_rate)
        return wav_path

    def transcribe_audio_file(self, wav_path: Path, apply_corrections: bool = True) -> SpeechResult:
        if not self.is_available():
            return SpeechResult(
                ok=False,
                text="",
                detail="whisper.cpp executable or model path is missing.",
            )

        output_base = wav_path.with_suffix("")
        transcript_path = output_base.with_suffix(".txt")

        try:
            transcript = self._transcribe_file(wav_path, output_base, transcript_path)
        except Exception as exc:
            with contextlib.suppress(FileNotFoundError):
                transcript_path.unlink()
            return SpeechResult(ok=False, text="", detail=str(exc))

        with contextlib.suppress(FileNotFoundError):
            transcript_path.unlink()

        if not transcript:
            return SpeechResult(
                ok=False,
                text="",
                detail=f"whisper.cpp did not recognize any speech from {wav_path.name}.",
            )

        if not apply_corrections:
            return SpeechResult(ok=True, text=transcript)

        normalized_transcript, rewrite_log = self._normalize_transcript(transcript)
        return SpeechResult(
            ok=True,
            text=normalized_transcript,
            raw_text=transcript if normalized_transcript != transcript else "",
            rewrite_log=rewrite_log,
        )

    def _capture_push_to_talk_audio(
        self,
        recording_state_callback: Callable[[bool], None] | None = None,
        audio_chunk_callback: Callable[[bytes], None] | None = None,
    ) -> tuple[int, list[bytes]]:
        try:
            sample_rate = self.sample_rate or int(
                sd.query_devices(self.device_index, "input")["default_samplerate"]
            )
        except Exception as exc:  # pragma: no cover - device-specific branch
            raise RuntimeError(f"Could not read input device settings: {exc}") from exc

        audio_queue: Queue[bytes] = Queue()
        stop_event = threading.Event()

        def callback(indata: bytes, frames: int, time_info: object, status: object) -> None:
            del frames, time_info
            if status:
                print(f"Audio status: {status}")
            chunk = bytes(indata)
            audio_queue.put(chunk)
            self._notify_audio_chunk(audio_chunk_callback, chunk)

        print("\nPress Enter to start recording.")
        input()
        print("Listening on the microphone. Press Enter again to stop.")

        def wait_for_stop() -> None:
            input()
            stop_event.set()

        stopper = threading.Thread(target=wait_for_stop, daemon=True)
        stopper.start()

        recorded_chunks: list[bytes] = []

        try:
            self._notify_recording_state(recording_state_callback, True)
            with sd.RawInputStream(
                samplerate=sample_rate,
                blocksize=8000,
                device=self.device_index,
                dtype="int16",
                channels=1,
                callback=callback,
            ):
                while not stop_event.is_set():
                    self._consume_audio_queue(audio_queue, recorded_chunks)
                    time.sleep(0.05)

                while not audio_queue.empty():
                    self._consume_audio_queue(audio_queue, recorded_chunks)
        except Exception as exc:  # pragma: no cover - device-specific branch
            raise RuntimeError(f"Microphone capture failed: {exc}") from exc
        finally:
            self._notify_recording_state(recording_state_callback, False)

        if not recorded_chunks:
            raise RuntimeError("No microphone audio was captured.")

        return sample_rate, recorded_chunks

    @staticmethod
    def _notify_recording_state(
        callback: Callable[[bool], None] | None,
        active: bool,
    ) -> None:
        if callback is None:
            return
        with contextlib.suppress(Exception):
            callback(active)

    @staticmethod
    def _notify_audio_chunk(
        callback: Callable[[bytes], None] | None,
        data: bytes,
    ) -> None:
        if callback is None:
            return
        with contextlib.suppress(Exception):
            callback(data)

    @staticmethod
    def _notify_vad_event(
        callback: Callable[[str], None] | None,
        event: str,
    ) -> None:
        if callback is None:
            return
        with contextlib.suppress(Exception):
            callback(event)

    def _transcribe_file(self, wav_path: Path, output_base: Path, transcript_path: Path) -> str:
        command = [
            str(self.executable_path),
            "-m",
            str(self.model_path),
            "-f",
            str(wav_path),
            "-l",
            self.language,
            "-t",
            str(self.threads),
            "-nt",
            "-np",
            "-otxt",
            "-of",
            str(output_base),
        ]

        if self.initial_prompt:
            command.extend(["--prompt", self.initial_prompt, "--carry-initial-prompt"])

        try:
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                check=True,
            )
        except FileNotFoundError as exc:
            raise RuntimeError(f"Could not start whisper.cpp: {exc}") from exc
        except subprocess.CalledProcessError as exc:
            detail = exc.stderr.strip() or exc.stdout.strip() or "whisper.cpp transcription failed."
            raise RuntimeError(detail) from exc

        if transcript_path.exists():
            transcript = transcript_path.read_text(encoding="utf-8", errors="replace")
        else:
            transcript = completed.stdout

        return " ".join(transcript.split()).strip()

    def _normalize_transcript(self, transcript: str) -> tuple[str, list[str]]:
        normalized = transcript
        rewrite_log: list[str] = []

        normalized, exact_log = self._apply_exact_corrections(normalized)
        rewrite_log.extend(exact_log)

        normalized, contextual_log = self._apply_contextual_confusions(normalized)
        rewrite_log.extend(contextual_log)

        return " ".join(normalized.split()).strip(), rewrite_log

    def _apply_exact_corrections(self, transcript: str) -> tuple[str, list[str]]:
        rewritten = transcript
        rewrite_log: list[str] = []

        for source, target in sorted(self.corrections.items(), key=lambda item: len(item[0]), reverse=True):
            pattern = re.compile(rf"\b{re.escape(source)}\b", re.IGNORECASE)

            def replace(match: re.Match[str]) -> str:
                original = match.group(0)
                replacement = self._apply_case(target, original)
                if replacement != original:
                    rewrite_log.append(f"exact: {original} -> {replacement}")
                return replacement

            rewritten = pattern.sub(replace, rewritten)

        return rewritten, rewrite_log

    def _apply_contextual_confusions(self, transcript: str) -> tuple[str, list[str]]:
        if not self.contextual_confusions:
            return transcript, []

        parts = re.findall(r"[A-Za-z0-9']+|[^A-Za-z0-9']+", transcript)
        word_indexes = [index for index, part in enumerate(parts) if re.fullmatch(r"[A-Za-z0-9']+", part)]
        words_lower = [parts[index].lower() for index in word_indexes]
        rewrite_log: list[str] = []

        for logical_index, part_index in enumerate(word_indexes):
            observed = parts[part_index]
            observed_lower = observed.lower()

            for rule in self.contextual_confusions:
                best_candidate, best_score, second_score = self._score_confusion_rule(
                    rule=rule,
                    observed_lower=observed_lower,
                    words_lower=words_lower,
                    logical_index=logical_index,
                )
                if best_candidate is None:
                    continue
                if best_score < rule.min_score:
                    continue
                if (best_score - second_score) < rule.min_margin:
                    continue
                if best_candidate.canonical.lower() == observed_lower:
                    continue

                replacement = self._apply_case(best_candidate.canonical, observed)
                parts[part_index] = replacement
                rewrite_log.append(
                    f"contextual[{rule.name}]: {observed} -> {replacement} "
                    f"(score={best_score}, margin={best_score - second_score})"
                )
                break

        return "".join(parts), rewrite_log

    def _score_confusion_rule(
        self,
        rule: ContextualConfusionRule,
        observed_lower: str,
        words_lower: list[str],
        logical_index: int,
    ) -> tuple[ContextualConfusionCandidate | None, int, int]:
        candidates: list[tuple[ContextualConfusionCandidate, int]] = []
        window_start = max(0, logical_index - rule.window)
        window_end = min(len(words_lower), logical_index + rule.window + 1)
        local_context = [
            words_lower[index]
            for index in range(window_start, window_end)
            if index != logical_index
        ]

        if not any(observed_lower in candidate.forms for candidate in rule.candidates):
            return None, 0, 0

        for candidate in rule.candidates:
            score = 0
            if observed_lower == candidate.canonical.lower():
                score += candidate.exact_match_bonus
            elif observed_lower in candidate.forms:
                score += candidate.form_match_bonus
            else:
                continue

            score += sum(token in candidate.context for token in local_context)
            candidates.append((candidate, score))

        if not candidates:
            return None, 0, 0

        candidates.sort(key=lambda item: item[1], reverse=True)
        best_candidate, best_score = candidates[0]
        second_score = candidates[1][1] if len(candidates) > 1 else 0
        return best_candidate, best_score, second_score

    @staticmethod
    def _apply_case(replacement: str, original: str) -> str:
        if original.isupper():
            return replacement.upper()
        if len(original) > 1 and original[0].isupper() and original[1:].islower():
            return replacement.capitalize()
        return replacement

    @staticmethod
    def _build_contextual_confusions(
        payload: list[dict[str, object]],
    ) -> list[ContextualConfusionRule]:
        rules: list[ContextualConfusionRule] = []

        for index, item in enumerate(payload, start=1):
            candidates_payload = item.get("candidates")
            if not isinstance(candidates_payload, list):
                continue

            candidates: list[ContextualConfusionCandidate] = []
            for candidate_item in candidates_payload:
                if not isinstance(candidate_item, dict):
                    continue

                canonical = str(candidate_item.get("canonical", "")).strip()
                if not canonical:
                    continue

                forms_payload = candidate_item.get("forms", [])
                context_payload = candidate_item.get("context", [])
                if not isinstance(forms_payload, list):
                    forms_payload = []
                if not isinstance(context_payload, list):
                    context_payload = []

                forms = {
                    str(form).strip().lower()
                    for form in forms_payload
                    if str(form).strip()
                }
                forms.add(canonical.lower())

                context = tuple(
                    str(term).strip().lower()
                    for term in context_payload
                    if str(term).strip()
                )

                candidates.append(
                    ContextualConfusionCandidate(
                        canonical=canonical,
                        forms=tuple(sorted(forms)),
                        context=context,
                        exact_match_bonus=max(1, int(candidate_item.get("exact_match_bonus", 2))),
                        form_match_bonus=max(1, int(candidate_item.get("form_match_bonus", 1))),
                    )
                )

            if len(candidates) < 2:
                continue

            rule_name = str(item.get("name", f"rule_{index}")).strip() or f"rule_{index}"
            rules.append(
                ContextualConfusionRule(
                    name=rule_name,
                    candidates=tuple(candidates),
                    window=max(1, int(item.get("window", 4))),
                    min_score=max(1, int(item.get("min_score", 2))),
                    min_margin=max(1, int(item.get("min_margin", 1))),
                )
            )

        return rules

    @staticmethod
    def _write_wav(path: Path, chunks: list[bytes], sample_rate: int) -> None:
        with contextlib.closing(wave.open(str(path), "wb")) as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(sample_rate)
            wav_file.writeframes(b"".join(chunks))

    @staticmethod
    def _cleanup_paths(*paths: Path) -> None:
        for path in paths:
            with contextlib.suppress(FileNotFoundError):
                path.unlink()

    @staticmethod
    def _calculate_rms(data: bytes) -> float:
        if not data:
            return 0.0
        samples = array("h")
        try:
            samples.frombytes(data)
        except ValueError:
            return 0.0
        if not samples:
            return 0.0
        square_sum = sum(float(sample) * float(sample) for sample in samples)
        return (square_sum / len(samples)) ** 0.5 / 32768.0

    @staticmethod
    def _strip_wake_word(text: str, wake_word: str) -> str:
        wake = wake_word.strip()
        if not wake:
            return text.strip()
        stripped = re.sub(rf"\b{re.escape(wake)}\b[:,]?\s*", "", text, count=1, flags=re.IGNORECASE)
        return " ".join(stripped.split()).strip()

    @staticmethod
    def _consume_audio_queue(audio_queue: Queue[bytes], recorded_chunks: list[bytes]) -> None:
        try:
            data = audio_queue.get_nowait()
        except Empty:
            return

        recorded_chunks.append(data)
