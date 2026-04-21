from __future__ import annotations

from array import array
from collections import deque
from dataclasses import dataclass, field
import base64
import contextlib
import re
import threading
import time
from typing import Any, Callable

from ..config import PerceptionSettings
from .ollama import OllamaService


VISION_PROMPT = """
Analyze this webcam frame for a local assistant perception loop.
Infer state, not just objects. Answer in short plain lines:
summary: one short sentence about what is happening
person_present: true, false, or uncertain
looking_at_camera: true, false, or uncertain
engagement: engaged, distracted, idle, waiting, thinking, interacting, or uncertain
activity: one short phrase
mood: calm, focused, tired, tense, neutral, or uncertain
Do not invent details that are not visible.
""".strip()


@dataclass(frozen=True)
class RuntimeSnapshot:
    mic_recording: bool
    user_speaking: bool
    transcribing: bool
    tts_playing: bool
    tts_cancel_requested: bool
    assistant_state: str
    assistant_generating: bool
    assistant_speaking: bool
    last_user_speech_at: float
    last_tts_at: float


class RuntimeActivityState:
    """Shared arbitration state for listening, assistant work, and optional TTS."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._tts_available = threading.Condition(self._lock)
        self._mic_recording = False
        self._user_speaking = False
        self._transcribing = False
        self._tts_playing = False
        self._tts_cancel_requested = False
        self._tts_cancel_reason = ""
        self._assistant_state = "assistant_idle"
        self._last_user_speech_at = 0.0
        self._last_tts_at = 0.0

    def set_mic_recording(self, active: bool) -> None:
        with self._lock:
            self._mic_recording = active
            if active:
                self._last_user_speech_at = time.monotonic()
                self._request_tts_cancel_locked("mic capture started")

    def set_user_speaking(self, active: bool) -> None:
        with self._lock:
            self._user_speaking = active
            if active:
                self._last_user_speech_at = time.monotonic()
                self._request_tts_cancel_locked("user speech started")

    def set_transcribing(self, active: bool) -> None:
        with self._lock:
            self._transcribing = active
            if active:
                self._request_tts_cancel_locked("transcription started")

    def begin_assistant_generating(self, lane: str = "user_reply") -> None:
        with self._lock:
            self._set_assistant_state_locked("assistant_generating", lane)

    def end_assistant_generating(self, lane: str = "user_reply") -> None:
        with self._lock:
            if self._assistant_state == "assistant_generating":
                self._set_assistant_state_locked("assistant_idle", lane)

    def begin_assistant_speaking(self, lane: str = "user_reply") -> None:
        with self._lock:
            self._set_assistant_state_locked("assistant_speaking", lane)

    def end_assistant_speaking(self, lane: str = "user_reply") -> None:
        with self._lock:
            if self._assistant_state == "assistant_speaking":
                self._set_assistant_state_locked("assistant_idle", lane)

    def mark_user_speech(self) -> None:
        with self._lock:
            self._last_user_speech_at = time.monotonic()

    def try_begin_tts(self, lane: str = "user_reply") -> bool:
        with self._lock:
            if self._mic_recording or self._transcribing:
                return False
            if lane != "user_reply" and self._user_speaking:
                return False
            if self._tts_playing:
                return False
            self._tts_cancel_requested = False
            self._tts_cancel_reason = ""
            self._tts_playing = True
            self._set_assistant_state_locked("assistant_speaking", lane)
            return True

    def try_begin_autonomous_tts(self) -> str | None:
        with self._lock:
            if self._user_speaking or self._mic_recording:
                return "user speaking"
            if self._transcribing:
                return "transcribing"
            if self._tts_playing:
                return "TTS active"
            if self._assistant_state == "assistant_generating":
                return "assistant generating"
            if self._assistant_state == "assistant_speaking":
                return "assistant speaking"
            self._tts_cancel_requested = False
            self._tts_cancel_reason = ""
            self._tts_playing = True
            self._set_assistant_state_locked("assistant_speaking", "autonomous")
            return None

    def wait_begin_tts(self, lane: str = "user_reply") -> None:
        with self._tts_available:
            while self._tts_playing:
                self._tts_available.wait(timeout=0.1)
            self._tts_cancel_requested = False
            self._tts_cancel_reason = ""
            self._tts_playing = True
            self._set_assistant_state_locked("assistant_speaking", lane)

    def request_tts_cancel(self, reason: str) -> None:
        with self._lock:
            self._request_tts_cancel_locked(reason)

    def should_interrupt_tts(self, lane: str = "autonomous") -> bool:
        with self._lock:
            if lane == "user_reply":
                return bool(
                    self._tts_cancel_requested
                    or self._mic_recording
                    or self._transcribing
                )
            return bool(
                self._tts_cancel_requested
                or self._user_speaking
                or self._mic_recording
                or self._transcribing
            )

    def tts_cancel_reason(self) -> str:
        with self._lock:
            if self._tts_cancel_reason:
                return self._tts_cancel_reason
            if self._user_speaking:
                return "user speech active"
            if self._mic_recording:
                return "mic capture active"
            if self._transcribing:
                return "transcription active"
            return "cancel requested"

    def end_tts(self) -> None:
        with self._tts_available:
            self._tts_playing = False
            self._tts_cancel_requested = False
            self._tts_cancel_reason = ""
            self._last_tts_at = time.monotonic()
            if self._assistant_state == "assistant_speaking":
                self._set_assistant_state_locked("assistant_idle", "tts")
            self._tts_available.notify_all()

    def snapshot(self) -> RuntimeSnapshot:
        with self._lock:
            return RuntimeSnapshot(
                mic_recording=self._mic_recording,
                user_speaking=self._user_speaking,
                transcribing=self._transcribing,
                tts_playing=self._tts_playing,
                tts_cancel_requested=self._tts_cancel_requested,
                assistant_state=self._assistant_state,
                assistant_generating=self._assistant_state == "assistant_generating",
                assistant_speaking=self._assistant_state == "assistant_speaking",
                last_user_speech_at=self._last_user_speech_at,
                last_tts_at=self._last_tts_at,
            )

    def _request_tts_cancel_locked(self, reason: str) -> None:
        if not self._tts_playing:
            return
        self._tts_cancel_requested = True
        self._tts_cancel_reason = reason

    def _set_assistant_state_locked(self, new_state: str, lane: str) -> None:
        if self._assistant_state == new_state:
            return
        old_state = self._assistant_state
        self._assistant_state = new_state
        if new_state == "assistant_idle":
            print(f"[STATE] assistant state exit: {old_state} lane={lane}")
        else:
            print(f"[STATE] assistant state enter: {new_state} lane={lane}")


@dataclass(frozen=True)
class VisionFrameSnapshot:
    frame: Any
    captured_at: float
    face_present: bool
    likely_looking_at_camera: bool
    visual_change: bool
    confidence: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class VisionContextSnapshot:
    latest_vision_context: str
    previous_vision_context: str
    updated_at: float
    face_present: bool
    likely_looking_at_camera: bool
    visual_change: bool
    engagement: str = "unknown"
    activity: str = ""
    mood: str = "unknown"
    confidence: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class AudioSnapshot:
    user_speaking: bool
    user_silent: bool
    prolonged_silence: bool
    silence_duration: float
    audio_change: bool
    audio_rms: float = 0.0
    confidence: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class EventState:
    user_present: bool
    user_speaking: bool
    user_silent: bool
    new_user_presence: bool
    face_present: bool
    likely_looking_at_camera: bool
    sustained_eye_contact: bool
    prolonged_silence: bool
    visual_change: bool
    audio_change: bool
    low_engagement: bool
    high_engagement: bool
    vision_available: bool
    audio_available: bool
    engagement_score: float = 0.0
    engagement_level: str = "unknown"
    recent_activity: str = ""
    mood: str = "unknown"
    vision_context: str = ""
    silence_duration: float = 0.0
    audio_rms: float = 0.0
    confidence: dict[str, float] = field(default_factory=dict)

    def signal(self, name: str) -> bool:
        return bool(getattr(self, name, False))

    def signal_confidence(self, name: str) -> float:
        if not self.signal(name):
            return 0.0
        return float(self.confidence.get(name, 0.75))


@dataclass(frozen=True)
class EventTrigger:
    name: str
    required_signals: tuple[str, ...]
    optional_signals: tuple[str, ...] = ()
    cooldown: float = 20.0
    confidence: float = 0.7
    priority: int = 50


@dataclass(frozen=True)
class EventCandidate:
    trigger: EventTrigger
    confidence: float
    matched_signals: tuple[str, ...]


@dataclass(frozen=True)
class SpeechGenerationResult:
    phrase: str = ""
    raw_output: str = ""
    is_silent: bool = False
    rejection_reason: str = ""
    relaxed: bool = False


class EngagementStateManager:
    """Rolling engagement score across vision and audio signals."""

    def __init__(self, settings: PerceptionSettings) -> None:
        self.settings = settings
        self._samples: deque[float] = deque(maxlen=max(1, settings.engagement_window))
        self._lock = threading.RLock()

    def update(
        self,
        *,
        looking_at_camera: bool,
        user_speaking: bool,
        visual_change: bool,
    ) -> tuple[float, str]:
        current = (
            float(looking_at_camera)
            + float(user_speaking)
            + float(visual_change)
        ) / 3.0

        with self._lock:
            self._samples.append(current)
            score = sum(self._samples) / len(self._samples)

        if score <= self.settings.low_engagement_threshold:
            level = "low"
        elif score >= self.settings.high_engagement_threshold:
            level = "high"
        else:
            level = "steady"
        return score, level


class WebcamCaptureManager:
    """Threaded OpenCV frame capture with lightweight frame heuristics."""

    def __init__(
        self,
        settings: PerceptionSettings,
        logger: Callable[[str], None] = print,
    ) -> None:
        self.settings = settings
        self._logger = logger
        self._cv2: Any | None = None
        self._capture: Any | None = None
        self._face_cascade: Any | None = None
        self._latest_frame: VisionFrameSnapshot | None = None
        self._previous_gray: Any | None = None
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self.enabled = False

    def start(self) -> None:
        if not self.settings.enable_vision_input:
            return
        try:
            import cv2  # type: ignore[import-not-found]
        except Exception as exc:
            self._logger(f"[VISION] disabled: OpenCV unavailable ({exc})")
            return

        try:
            capture = cv2.VideoCapture(self.settings.camera_index)
            if not capture.isOpened():
                self._logger("[VISION] disabled: webcam unavailable")
                capture.release()
                return

            cascade_path = getattr(cv2.data, "haarcascades", "") + "haarcascade_frontalface_default.xml"
            face_cascade = cv2.CascadeClassifier(cascade_path)
            if face_cascade.empty():
                face_cascade = None
        except Exception as exc:
            self._logger(f"[VISION] disabled: webcam init failed ({exc})")
            return

        self._cv2 = cv2
        self._capture = capture
        self._face_cascade = face_cascade
        self.enabled = True
        self._thread = threading.Thread(target=self._run, name="caelum-webcam-capture", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self._capture is not None:
            with contextlib.suppress(Exception):
                self._capture.release()
        self.enabled = False

    def snapshot(self) -> VisionFrameSnapshot | None:
        with self._lock:
            return self._latest_frame

    def _run(self) -> None:
        while not self._stop_event.is_set():
            try:
                self._capture_frame()
            except Exception as exc:
                self._logger(f"[VISION] disabled: webcam capture failed ({exc})")
                self.enabled = False
                return
            time.sleep(max(0.01, self.settings.frame_interval_sec))

    def _capture_frame(self) -> None:
        if self._capture is None:
            return

        ok, frame = self._capture.read()
        if not ok or frame is None:
            return

        face_present, looking_at_camera, face_confidence, looking_confidence = self._detect_face(frame)
        visual_change, visual_confidence = self._detect_visual_change(frame)
        snapshot = VisionFrameSnapshot(
            frame=frame,
            captured_at=time.monotonic(),
            face_present=face_present,
            likely_looking_at_camera=looking_at_camera,
            visual_change=visual_change,
            confidence={
                "face_present": face_confidence,
                "likely_looking_at_camera": looking_confidence,
                "visual_change": visual_confidence,
            },
        )
        with self._lock:
            self._latest_frame = snapshot

    def _detect_face(self, frame: Any) -> tuple[bool, bool, float, float]:
        if self._cv2 is None or self._face_cascade is None:
            return False, False, 0.0, 0.0

        gray = self._cv2.cvtColor(frame, self._cv2.COLOR_BGR2GRAY)
        faces = self._face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(40, 40),
        )
        if len(faces) == 0:
            return False, False, 0.0, 0.0

        height, width = gray.shape[:2]
        x, y, w, h = max(faces, key=lambda face: face[2] * face[3])
        face_area_ratio = (w * h) / max(1, width * height)
        center_x = x + (w / 2)
        center_y = y + (h / 2)
        centered_x = abs(center_x - (width / 2)) <= width * 0.24
        centered_y = abs(center_y - (height * 0.45)) <= height * 0.32
        large_enough = face_area_ratio >= 0.025
        looking_at_camera = bool(centered_x and centered_y and large_enough)
        face_confidence = min(0.95, 0.55 + face_area_ratio * 6.0)
        looking_confidence = 0.72 if looking_at_camera else 0.0
        return True, looking_at_camera, face_confidence, looking_confidence

    def _detect_visual_change(self, frame: Any) -> tuple[bool, float]:
        if self._cv2 is None:
            return False, 0.0

        gray = self._cv2.cvtColor(frame, self._cv2.COLOR_BGR2GRAY)
        small = self._cv2.resize(gray, (160, 90))
        previous = self._previous_gray
        self._previous_gray = small
        if previous is None:
            return False, 0.0

        delta = self._cv2.absdiff(small, previous)
        mean_delta = float(delta.mean())
        changed = mean_delta >= self.settings.visual_change_threshold
        confidence = min(0.95, mean_delta / max(1.0, self.settings.visual_change_threshold * 2.0))
        return changed, confidence if changed else 0.0


class VisionContextManager:
    """Periodically asks an Ollama vision model for short visual context."""

    def __init__(
        self,
        settings: PerceptionSettings,
        ollama: OllamaService,
        capture_manager: WebcamCaptureManager,
        logger: Callable[[str], None] = print,
    ) -> None:
        self.settings = settings
        self.ollama = ollama
        self.capture_manager = capture_manager
        self._logger = logger
        self._latest_vision_context = ""
        self._previous_vision_context = ""
        self._latest_analysis: dict[str, Any] = {}
        self._updated_at = 0.0
        self._enabled = False
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def enabled(self) -> bool:
        return self._enabled

    def start(self) -> None:
        if not self.settings.enable_vision_input or not self.capture_manager.enabled:
            return
        self._enabled = True
        self._thread = threading.Thread(target=self._run, name="caelum-vision-context", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._enabled = False

    def snapshot(self) -> VisionContextSnapshot | None:
        if not self._enabled:
            return None

        frame_snapshot = self.capture_manager.snapshot()
        if frame_snapshot is None:
            return None

        with self._lock:
            latest_context = self._latest_vision_context
            previous_context = self._previous_vision_context
            latest_analysis = dict(self._latest_analysis)
            updated_at = self._updated_at
        if not latest_context:
            return None

        context_signals = self._context_signals(latest_context, latest_analysis)
        face_present = frame_snapshot.face_present or context_signals["face_present"]
        looking_at_camera = (
            frame_snapshot.likely_looking_at_camera
            or context_signals["likely_looking_at_camera"]
        )
        confidence = {
            **frame_snapshot.confidence,
            "face_present": max(
                frame_snapshot.confidence.get("face_present", 0.0),
                context_signals["confidence"].get("face_present", 0.0),
            ),
            "likely_looking_at_camera": max(
                frame_snapshot.confidence.get("likely_looking_at_camera", 0.0),
                context_signals["confidence"].get("likely_looking_at_camera", 0.0),
            ),
        }
        return VisionContextSnapshot(
            latest_vision_context=latest_context,
            previous_vision_context=previous_context,
            updated_at=updated_at,
            face_present=face_present,
            likely_looking_at_camera=looking_at_camera,
            visual_change=frame_snapshot.visual_change,
            engagement=str(latest_analysis.get("engagement", "unknown")),
            activity=str(latest_analysis.get("activity", "")),
            mood=str(latest_analysis.get("mood", "unknown")),
            confidence=confidence,
        )

    def format_context(self, max_entries: int = 2) -> str:
        with self._lock:
            entries = [entry for entry in (self._latest_vision_context, self._previous_vision_context) if entry]

        deduped: list[str] = []
        for entry in entries:
            if entry not in deduped:
                deduped.append(entry)
        return " Previous visual context: ".join(deduped[:max_entries])

    def _run(self) -> None:
        next_update_at = 0.0
        while not self._stop_event.is_set() and self._enabled:
            now = time.monotonic()
            if now < next_update_at:
                time.sleep(min(0.2, next_update_at - now))
                continue

            next_update_at = now + max(1.0, self.settings.vision_interval_sec)
            frame_snapshot = self.capture_manager.snapshot()
            if frame_snapshot is None:
                continue

            encoded = self._encode_frame(frame_snapshot.frame)
            if not encoded:
                continue

            result = self.ollama.generate(
                prompt=VISION_PROMPT,
                model=self.settings.vision_model,
                timeout_seconds=self.settings.vision_timeout_sec,
                options={"num_predict": 80, "temperature": 0.1},
                images=[encoded],
            )
            if not result.ok:
                self._logger(f"[VISION] disabled: vision model failed ({result.detail})")
                self._enabled = False
                return

            analysis = self._parse_analysis(result.content)
            context = str(analysis.get("summary", "")).strip()
            if not context:
                continue

            with self._lock:
                if context != self._latest_vision_context:
                    self._previous_vision_context = self._latest_vision_context
                    self._latest_vision_context = context
                    self._updated_at = time.monotonic()
                    engagement = analysis.get("engagement", "unknown")
                    mood = analysis.get("mood", "unknown")
                    self._logger(f"[VISION] {context} engagement={engagement} mood={mood}")
                self._latest_analysis = analysis

    def _encode_frame(self, frame: Any) -> str:
        if self.capture_manager._cv2 is None:
            return ""
        try:
            ok, buffer = self.capture_manager._cv2.imencode(
                ".jpg",
                frame,
                [int(self.capture_manager._cv2.IMWRITE_JPEG_QUALITY), 80],
            )
            if not ok:
                return ""
            return base64.b64encode(buffer).decode("ascii")
        except Exception:
            return ""

    def _normalize_context(self, text: str) -> str:
        cleaned = " ".join(text.split()).strip()
        if not cleaned:
            return ""

        sentences = re.split(r"(?<=[.!?])\s+", cleaned)
        limited = " ".join(sentences[: max(1, self.settings.vision_max_sentences)])
        return limited[:500].strip()

    def _parse_analysis(self, text: str) -> dict[str, Any]:
        cleaned = self._normalize_context(text)
        if not cleaned:
            return {}

        fields = {
            "summary": self._extract_field(text, ("summary", "visual summary")),
            "person_present": self._extract_field(text, ("person_present", "person present")),
            "looking_at_camera": self._extract_field(text, ("looking_at_camera", "looking at camera")),
            "engagement": self._extract_field(text, ("engagement",)),
            "activity": self._extract_field(text, ("activity", "recent activity")),
            "mood": self._extract_field(text, ("mood", "apparent mood")),
        }
        summary = fields["summary"] or cleaned
        return {
            "summary": self._normalize_context(summary),
            "person_present": self._parse_bool(fields["person_present"]),
            "looking_at_camera": self._parse_bool(fields["looking_at_camera"]),
            "engagement": self._normalize_label(fields["engagement"], "unknown"),
            "activity": self._normalize_phrase(fields["activity"]),
            "mood": self._normalize_label(fields["mood"], "unknown"),
            "raw": cleaned,
        }

    def _extract_field(self, text: str, names: tuple[str, ...]) -> str:
        for name in names:
            pattern = rf"(?im)^\s*{re.escape(name)}\s*:\s*(.+?)\s*$"
            match = re.search(pattern, text)
            if match:
                return match.group(1).strip()
        return ""

    def _parse_bool(self, text: str) -> bool | None:
        normalized = text.strip().lower()
        if normalized in {"true", "yes", "present"}:
            return True
        if normalized in {"false", "no", "absent"}:
            return False
        return None

    def _normalize_label(self, text: str, default: str) -> str:
        normalized = re.sub(r"[^a-zA-Z _-]", "", text).strip().lower()
        return normalized[:40] if normalized else default

    def _normalize_phrase(self, text: str) -> str:
        normalized = " ".join(text.split()).strip()
        return normalized[:120]

    def _context_signals(self, context: str, analysis: dict[str, Any]) -> dict[str, Any]:
        normalized = context.lower()
        face_terms = (
            "person",
            "someone",
            "human",
            "face",
            "man",
            "woman",
            "sitting",
            "standing",
        )
        looking_terms = (
            "looking at the camera",
            "facing the camera",
            "looking toward the camera",
            "looking forward",
            "eye contact",
        )
        person_present = analysis.get("person_present")
        looking_analysis = analysis.get("looking_at_camera")
        face_present = person_present is True or any(term in normalized for term in face_terms)
        looking_at_camera = looking_analysis is True or any(term in normalized for term in looking_terms)
        return {
            "face_present": face_present,
            "likely_looking_at_camera": looking_at_camera,
            "confidence": {
                "face_present": 0.78 if person_present is True else (0.65 if face_present else 0.0),
                "likely_looking_at_camera": 0.78 if looking_analysis is True else (0.66 if looking_at_camera else 0.0),
            },
        }


class AudioStateMonitor:
    """Audio-side state from the existing mic loop, without opening the mic."""

    def __init__(
        self,
        settings: PerceptionSettings,
        runtime_state: RuntimeActivityState,
    ) -> None:
        self.settings = settings
        self.runtime_state = runtime_state
        self._lock = threading.RLock()
        self._baseline_rms: float | None = None
        self._current_rms = 0.0
        self._last_audio_change_at = 0.0
        self._last_audio_change_confidence = 0.0
        self._speech_energy_active = False
        self._last_speech_energy_at = 0.0

    def start(self) -> None:
        return

    def stop(self) -> None:
        return

    def mark_user_speech(self, text: str) -> None:
        if text.strip():
            self.runtime_state.mark_user_speech()

    def record_audio_chunk(self, data: bytes) -> None:
        rms = self._calculate_rms(data)
        now = time.monotonic()
        if rms <= 0.0:
            self._update_runtime_speech_energy(rms, now)
            return

        with self._lock:
            if self._baseline_rms is None:
                self._baseline_rms = rms
            baseline = self._baseline_rms
            delta = abs(rms - baseline)
            if delta >= self.settings.audio_change_rms_delta:
                self._last_audio_change_at = now
                self._last_audio_change_confidence = min(
                    0.95,
                    delta / max(self.settings.audio_change_rms_delta * 2.0, 0.001),
                )
            self._baseline_rms = (baseline * 0.92) + (rms * 0.08)
            self._current_rms = rms

        self._update_runtime_speech_energy(rms, now)

    def snapshot(self) -> AudioSnapshot:
        runtime = self.runtime_state.snapshot()
        now = time.monotonic()
        has_heard_user = runtime.last_user_speech_at > 0
        silence_duration = now - runtime.last_user_speech_at if has_heard_user else 0.0
        with self._lock:
            audio_rms = self._current_rms
            audio_change = (
                now - self._last_audio_change_at
            ) <= self.settings.audio_change_window_sec
            audio_change_confidence = self._last_audio_change_confidence if audio_change else 0.0

        speech_energy = audio_rms >= self.settings.audio_energy_speech_threshold
        user_speaking = runtime.user_speaking or (runtime.mic_recording and speech_energy)
        if runtime.mic_recording and audio_rms <= 0.0:
            user_speaking = True
        user_silent = has_heard_user and not user_speaking
        prolonged_silence = user_silent and silence_duration >= self.settings.idle_timeout_sec
        return AudioSnapshot(
            user_speaking=user_speaking,
            user_silent=user_silent,
            prolonged_silence=prolonged_silence,
            silence_duration=silence_duration,
            audio_change=audio_change,
            audio_rms=audio_rms,
            confidence={
                "user_speaking": 0.85 if user_speaking else 0.0,
                "user_silent": 0.70 if user_silent else 0.0,
                "prolonged_silence": 0.82 if prolonged_silence else 0.0,
                "audio_change": audio_change_confidence,
            },
        )

    def _calculate_rms(self, data: bytes) -> float:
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

    def _update_runtime_speech_energy(self, rms: float, now: float) -> None:
        runtime = self.runtime_state.snapshot()
        if runtime.tts_playing:
            return

        speech_energy = rms >= self.settings.audio_energy_speech_threshold
        with self._lock:
            if speech_energy:
                self._last_speech_energy_at = now
                if runtime.assistant_generating and not self._speech_energy_active:
                    self._speech_energy_active = True
                    self.runtime_state.set_user_speaking(True)
                return

            if (
                self._speech_energy_active
                and now - self._last_speech_energy_at >= 0.7
            ):
                self._speech_energy_active = False
                self.runtime_state.set_user_speaking(False)


class EventEngine:
    """Parametric trigger evaluation over normalized modality-agnostic signals."""

    def __init__(
        self,
        triggers: list[EventTrigger],
        logger: Callable[[str], None] = print,
    ) -> None:
        self.triggers = triggers
        self._logger = logger
        self._last_fired_at: dict[str, float] = {}
        self._last_eval_log_at: dict[str, float] = {}
        self._last_skip_log_at: dict[str, float] = {}

    @classmethod
    def with_default_triggers(
        cls,
        settings: PerceptionSettings,
        logger: Callable[[str], None] = print,
    ) -> EventEngine:
        triggers = [
            EventTrigger(
                name="sustained_eye_contact",
                required_signals=("sustained_eye_contact", "likely_looking_at_camera"),
                optional_signals=("face_present", "user_present"),
                cooldown=max(settings.autonomous_follow_up_cooldown_sec, 10.0),
                confidence=0.70,
                priority=100,
            ),
            EventTrigger(
                name="new_user_presence",
                required_signals=("new_user_presence",),
                optional_signals=("face_present", "likely_looking_at_camera", "visual_change"),
                cooldown=max(settings.autonomous_cooldown_sec, 30.0),
                confidence=0.70,
                priority=96,
            ),
            EventTrigger(
                name="presence_attention",
                required_signals=("face_present", "likely_looking_at_camera"),
                optional_signals=("user_present",),
                cooldown=max(settings.autonomous_follow_up_cooldown_sec, 14.0),
                confidence=0.68,
                priority=92,
            ),
            EventTrigger(
                name="idle_timeout",
                required_signals=("prolonged_silence",),
                optional_signals=("user_present",),
                cooldown=max(settings.autonomous_cooldown_sec, 20.0),
                confidence=0.78,
                priority=54,
            ),
            EventTrigger(
                name="visual_activity_change",
                required_signals=("visual_change",),
                optional_signals=("user_present", "face_present"),
                cooldown=max(settings.autonomous_cooldown_sec, 18.0),
                confidence=0.66,
                priority=58,
            ),
            EventTrigger(
                name="audio_activity_change",
                required_signals=("audio_change",),
                optional_signals=("user_present", "user_silent"),
                cooldown=max(settings.autonomous_cooldown_sec, 18.0),
                confidence=0.70,
                priority=44,
            ),
            EventTrigger(
                name="gaze_silence",
                required_signals=("likely_looking_at_camera", "user_silent"),
                optional_signals=("face_present", "user_present"),
                cooldown=max(settings.autonomous_follow_up_cooldown_sec, 18.0),
                confidence=0.74,
                priority=84,
            ),
            EventTrigger(
                name="low_engagement",
                required_signals=("user_present", "low_engagement", "prolonged_silence"),
                optional_signals=("user_silent", "face_present"),
                cooldown=max(settings.autonomous_cooldown_sec, 75.0),
                confidence=0.74,
                priority=16,
            ),
            EventTrigger(
                name="high_engagement",
                required_signals=("user_present", "high_engagement"),
                optional_signals=("likely_looking_at_camera", "user_speaking"),
                cooldown=max(settings.autonomous_cooldown_sec, 32.0),
                confidence=0.72,
                priority=70,
            ),
        ]
        return cls(triggers, logger)

    def evaluate(self, state: EventState) -> EventCandidate | None:
        candidates: list[EventCandidate] = []
        now = time.monotonic()

        for trigger in self.triggers:
            candidate = self._evaluate_trigger(trigger, state)
            if candidate is None:
                continue

            self._log_evaluated(candidate)
            last_fired_at = self._last_fired_at.get(trigger.name, 0.0)
            if now - last_fired_at < trigger.cooldown:
                remaining = trigger.cooldown - (now - last_fired_at)
                self._log_skipped(candidate, f"trigger cooldown {remaining:.1f}s remaining")
                continue
            candidates.append(candidate)

        if not candidates:
            return None
        return max(candidates, key=lambda item: (item.trigger.priority, item.confidence))

    def mark_fired(self, candidate: EventCandidate) -> None:
        self._last_fired_at[candidate.trigger.name] = time.monotonic()

    def _evaluate_trigger(self, trigger: EventTrigger, state: EventState) -> EventCandidate | None:
        missing = [signal for signal in trigger.required_signals if not state.signal(signal)]
        if missing:
            return None

        matched = list(trigger.required_signals)
        required_confidence = [
            state.signal_confidence(signal)
            for signal in trigger.required_signals
        ]
        optional_confidence: list[float] = []
        for signal in trigger.optional_signals:
            if state.signal(signal):
                matched.append(signal)
                optional_confidence.append(state.signal_confidence(signal))

        base_confidence = sum(required_confidence) / max(1, len(required_confidence))
        if optional_confidence:
            base_confidence = min(0.98, base_confidence + (sum(optional_confidence) / len(optional_confidence)) * 0.12)

        if base_confidence < trigger.confidence:
            return None
        return EventCandidate(
            trigger=trigger,
            confidence=base_confidence,
            matched_signals=tuple(matched),
        )

    def _log_evaluated(self, candidate: EventCandidate) -> None:
        now = time.monotonic()
        last_log_at = self._last_eval_log_at.get(candidate.trigger.name, 0.0)
        if now - last_log_at < 5.0:
            return
        self._last_eval_log_at[candidate.trigger.name] = now
        signals = ", ".join(candidate.matched_signals)
        self._logger(
            f"[EVENT] {candidate.trigger.name} evaluated: confidence={candidate.confidence:.2f} "
            f"priority={candidate.trigger.priority} signals={signals}"
        )

    def _log_skipped(self, candidate: EventCandidate, reason: str) -> None:
        key = f"{candidate.trigger.name}:{reason}"
        now = time.monotonic()
        last_log_at = self._last_skip_log_at.get(key, 0.0)
        if now - last_log_at < 5.0:
            return
        self._last_skip_log_at[key] = now
        self._logger(
            f"[EVENT] {candidate.trigger.name} skipped: {reason} "
            f"confidence={candidate.confidence:.2f} priority={candidate.trigger.priority}"
        )


class AutonomousSpeechScheduler:
    """Fires short autonomous utterances only when runtime locks allow it."""

    SOCIAL_STATES = ("idle", "noticed_user", "engaging_user", "awaiting_reply", "cooldown")
    STRONG_VISUAL_TRIGGERS = {
        "new_user_presence",
        "presence_attention",
        "sustained_eye_contact",
        "gaze_silence",
        "social_follow_up",
    }
    LOW_VALUE_TRIGGERS = {"low_engagement"}
    ROBOTIC_OR_GENERIC_LINES = (
        "hello",
        "hello there",
        "i'm here",
        "i am here",
        "i notice your presence",
        "i sense your gaze",
        "i sense your focused gaze",
        "i sense your focused gaze upon me",
    )

    def __init__(
        self,
        settings: PerceptionSettings,
        event_engine: EventEngine,
        ollama: OllamaService,
        state_provider: Callable[[], EventState],
        runtime_state: RuntimeActivityState,
        speak_callback: Callable[[str], bool],
        primary_user_name: str = "there",
        logger: Callable[[str], None] = print,
    ) -> None:
        self.settings = settings
        self.event_engine = event_engine
        self.ollama = ollama
        self.state_provider = state_provider
        self.runtime_state = runtime_state
        self.speak_callback = speak_callback
        self.primary_user_name = primary_user_name.strip() or "there"
        self._logger = logger
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_spoke_at = 0.0
        self._last_follow_up_at = 0.0
        self._awaiting_reply_since_user_speech_at: float | None = None
        self._social_state = "idle"
        self._social_state_changed_at = time.monotonic()
        self._follow_up_count = 0
        self._last_success_trigger = ""
        self._recent_phrases: deque[str] = deque(maxlen=5)
        self._last_block_log_at: dict[str, float] = {}

    def start(self) -> None:
        if not self.settings.enable_autonomous_mode:
            return
        self._thread = threading.Thread(target=self._run, name="caelum-autonomous-speech", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def _run(self) -> None:
        while not self._stop_event.is_set():
            time.sleep(max(0.25, self.settings.event_evaluation_interval_sec))
            try:
                state = self.state_provider()
                runtime = self.runtime_state.snapshot()
                self._observe_user_reply(runtime)
                candidate = self._social_follow_up_candidate(state, runtime)
                if candidate is None:
                    candidate = self.event_engine.evaluate(state)
                if candidate is not None:
                    self._attempt(candidate, state, runtime=runtime)
            except Exception as exc:
                self._debug(f"loop exception: {exc}")
                continue

    def _attempt(
        self,
        candidate: EventCandidate,
        state: EventState,
        runtime: RuntimeSnapshot | None = None,
    ) -> None:
        self._debug(
            "attempt "
            f"trigger={candidate.trigger.name} "
            f"confidence={candidate.confidence:.2f} "
            f"priority={candidate.trigger.priority} "
            f"social_state={self._social_state}"
        )
        runtime = runtime or self.runtime_state.snapshot()
        if runtime.user_speaking or runtime.mic_recording:
            self._log_blocked(f"trigger={candidate.trigger.name} reason=user speaking")
            return
        if runtime.transcribing:
            self._log_blocked(f"trigger={candidate.trigger.name} reason=transcribing")
            return
        if runtime.assistant_generating:
            self._log_blocked(f"trigger={candidate.trigger.name} reason=assistant generating")
            return
        if runtime.assistant_speaking:
            self._log_blocked(f"trigger={candidate.trigger.name} reason=assistant speaking")
            return
        if runtime.tts_playing:
            self._log_blocked(f"trigger={candidate.trigger.name} reason=TTS active")
            return

        now = time.monotonic()
        last_speech_at = max(self._last_spoke_at, runtime.last_tts_at)
        cooldown_remaining = self.settings.autonomous_global_cooldown_sec - (now - last_speech_at)
        if cooldown_remaining > 0:
            self._transition_social_state("cooldown", f"global cooldown for {candidate.trigger.name}")
            self._log_blocked(
                f"trigger={candidate.trigger.name} reason=global cooldown "
                f"remaining={cooldown_remaining:.1f}s"
            )
            return
        if self._social_state == "cooldown":
            self._transition_social_state(
                "awaiting_reply"
                if self._awaiting_reply_since_user_speech_at is not None
                else "idle",
                "global cooldown elapsed",
            )

        if candidate.confidence < candidate.trigger.confidence:
            self._log_blocked(
                f"trigger={candidate.trigger.name} reason=low confidence "
                f"confidence={candidate.confidence:.2f} required={candidate.trigger.confidence:.2f}"
            )
            return

        if self._is_low_value_candidate(candidate, state):
            self.event_engine.mark_fired(candidate)
            self._log_blocked(
                f"trigger={candidate.trigger.name} reason=low-value evaluation suppressed"
            )
            return

        generation = self._generate_phrase(candidate, state)
        if not generation.phrase:
            self.event_engine.mark_fired(candidate)
            reason = generation.rejection_reason or "empty generated phrase"
            self._log_blocked(
                f"weak generated speech: trigger={candidate.trigger.name} "
                f"reason={reason} silent={generation.is_silent}"
            )
            return

        self._debug(
            f"tts_callback_called=true trigger={candidate.trigger.name} "
            f"phrase={generation.phrase!r} relaxed={generation.relaxed}"
        )
        if self.speak_callback(generation.phrase):
            self._last_spoke_at = time.monotonic()
            if candidate.trigger.name == "social_follow_up":
                self._last_follow_up_at = self._last_spoke_at
                self._follow_up_count += 1
            self._recent_phrases.append(generation.phrase)
            self.event_engine.mark_fired(candidate)
            self._record_success(candidate, state, runtime)
            self._logger(f"[SPEECH] fired: {generation.phrase}")
            return

        self._log_blocked(f"trigger={candidate.trigger.name} reason=TTS callback failed")

    def _social_follow_up_candidate(
        self,
        state: EventState,
        runtime: RuntimeSnapshot,
    ) -> EventCandidate | None:
        if not self._should_follow_up(state, runtime):
            return None

        now = time.monotonic()
        since_follow_up = now - self._last_follow_up_at if self._last_follow_up_at else 999.0
        if since_follow_up < self.settings.autonomous_follow_up_cooldown_sec:
            self._debug(
                "social_follow_up skipped: follow-up cooldown "
                f"remaining={self.settings.autonomous_follow_up_cooldown_sec - since_follow_up:.1f}s"
            )
            return None

        trigger = EventTrigger(
            name="social_follow_up",
            required_signals=("user_present", "likely_looking_at_camera"),
            optional_signals=("sustained_eye_contact", "face_present", "high_engagement"),
            cooldown=self.settings.autonomous_follow_up_cooldown_sec,
            confidence=0.72,
            priority=90,
        )
        matched = ["user_present", "likely_looking_at_camera"]
        if state.sustained_eye_contact:
            matched.append("sustained_eye_contact")
        if state.face_present:
            matched.append("face_present")
        if state.high_engagement:
            matched.append("high_engagement")
        confidence = min(
            0.96,
            0.72
            + (0.08 if state.sustained_eye_contact else 0.0)
            + (0.06 if state.high_engagement else 0.0)
            + (0.05 if state.visual_change else 0.0),
        )
        self._debug(
            f"social_follow_up selected: count={self._follow_up_count} "
            f"confidence={confidence:.2f} social_state={self._social_state}"
        )
        return EventCandidate(
            trigger=trigger,
            confidence=confidence,
            matched_signals=tuple(matched),
        )

    def _should_follow_up(self, state: EventState, runtime: RuntimeSnapshot) -> bool:
        if self._social_state not in {"noticed_user", "engaging_user", "awaiting_reply", "cooldown"}:
            return False
        if (
            runtime.user_speaking
            or runtime.mic_recording
            or runtime.transcribing
            or runtime.assistant_generating
            or runtime.assistant_speaking
        ):
            return False
        if self._follow_up_count >= self.settings.autonomous_max_follow_ups:
            return False
        if self._awaiting_reply_since_user_speech_at is None:
            return False
        if runtime.last_user_speech_at > self._awaiting_reply_since_user_speech_at:
            return False
        if not state.user_present or not state.likely_looking_at_camera:
            return False
        if not (state.sustained_eye_contact or state.high_engagement or state.visual_change):
            return False
        return (time.monotonic() - self._social_state_changed_at) <= self.settings.autonomous_follow_up_window_sec

    def _observe_user_reply(self, runtime: RuntimeSnapshot) -> None:
        if (
            self._awaiting_reply_since_user_speech_at is not None
            and runtime.last_user_speech_at > self._awaiting_reply_since_user_speech_at
        ):
            self._follow_up_count = 0
            self._awaiting_reply_since_user_speech_at = None
            self._transition_social_state("idle", "user replied")

    def _record_success(
        self,
        candidate: EventCandidate,
        state: EventState,
        runtime: RuntimeSnapshot,
    ) -> None:
        self._last_success_trigger = candidate.trigger.name
        if candidate.trigger.name == "new_user_presence":
            self._follow_up_count = 0
            self._transition_social_state("noticed_user", "new user presence")
        elif candidate.trigger.name in {"presence_attention", "sustained_eye_contact", "social_follow_up"}:
            self._transition_social_state("engaging_user", candidate.trigger.name)
        elif candidate.trigger.name == "low_engagement":
            self._transition_social_state("awaiting_reply", "low engagement re-engagement")

        if candidate.trigger.name in self.STRONG_VISUAL_TRIGGERS or candidate.trigger.name == "low_engagement":
            self._awaiting_reply_since_user_speech_at = runtime.last_user_speech_at
            if state.user_present:
                self._transition_social_state("awaiting_reply", "invitation spoken")

    def _transition_social_state(self, new_state: str, reason: str) -> None:
        if new_state not in self.SOCIAL_STATES:
            return
        if self._social_state == new_state:
            return
        old_state = self._social_state
        self._social_state = new_state
        self._social_state_changed_at = time.monotonic()
        self._debug(f"social_state {old_state} -> {new_state}: {reason}")

    def _generate_phrase(self, candidate: EventCandidate, state: EventState) -> SpeechGenerationResult:
        prompt = self._build_speech_prompt(candidate, state)
        model = self.settings.autonomous_speech_model.strip() or None
        result = self.ollama.generate(
            prompt=prompt,
            model=model,
            timeout_seconds=self.settings.autonomous_speech_timeout_sec,
            options={"num_predict": 90, "temperature": 0.72},
        )
        if not result.ok:
            return SpeechGenerationResult(
                rejection_reason=f"speech model failed: {result.detail}"
            )

        raw_output = result.content
        self._debug(
            f"raw_model_output trigger={candidate.trigger.name} output={raw_output!r}"
        )

        phrase, rejection_reason, is_silent = self._sanitize_phrase(raw_output)
        self._debug(
            f"output_was_silent trigger={candidate.trigger.name} value={is_silent}"
        )
        if not phrase:
            relaxed_phrase = self._relaxed_fallback_phrase(candidate, state, is_silent)
            if relaxed_phrase:
                self._debug(
                    f"relaxed_weak_speech=true trigger={candidate.trigger.name} "
                    f"original_reason={rejection_reason!r} fallback={relaxed_phrase!r}"
                )
                return SpeechGenerationResult(
                    phrase=relaxed_phrase,
                    raw_output=raw_output,
                    is_silent=is_silent,
                    relaxed=True,
                )
            return SpeechGenerationResult(
                raw_output=raw_output,
                is_silent=is_silent,
                rejection_reason=rejection_reason,
            )

        validator_reason = self._validator_rejection_reason(phrase)
        if validator_reason:
            fallback_phrase = self._contextual_fallback_phrase(candidate, state)
            if fallback_phrase:
                self._debug(
                    f"contextual_fallback=true trigger={candidate.trigger.name} "
                    f"reason={validator_reason} fallback={fallback_phrase!r}"
                )
                return SpeechGenerationResult(
                    phrase=fallback_phrase,
                    raw_output=raw_output,
                    is_silent=is_silent,
                    relaxed=True,
                )
        if validator_reason and not self.settings.autonomous_relax_weak_speech:
            return SpeechGenerationResult(
                raw_output=raw_output,
                is_silent=is_silent,
                rejection_reason=validator_reason,
            )
        if validator_reason:
            self._debug(
                f"validator_relaxed=true trigger={candidate.trigger.name} "
                f"reason={validator_reason} phrase={phrase!r}"
            )

        modality_reason = self._modality_rejection_reason(phrase, state)
        if modality_reason:
            return SpeechGenerationResult(
                raw_output=raw_output,
                is_silent=is_silent,
                rejection_reason=modality_reason,
            )
        if any(phrase.lower() == recent.lower() for recent in self._recent_phrases):
            return SpeechGenerationResult(
                raw_output=raw_output,
                is_silent=is_silent,
                rejection_reason="dedupe rejected repeated phrase",
            )
        return SpeechGenerationResult(
            phrase=phrase,
            raw_output=raw_output,
            is_silent=is_silent,
            relaxed=bool(validator_reason),
        )

    def _build_speech_prompt(self, candidate: EventCandidate, state: EventState) -> str:
        recent = "; ".join(self._recent_phrases) if self._recent_phrases else "none"
        visual_context = state.vision_context if state.vision_available else "unavailable"
        trigger_instruction = self._trigger_instruction(candidate)
        return "\n".join(
            [
                "You are Baby Caelum's autonomous social speech layer.",
                "Generate one to three short spoken sentences when speaking.",
                "Do not stop at a generic greeting.",
                "When speaking, do three things if possible: acknowledge the user, make one grounded contextual observation, and invite a reply with a question or prompt.",
                f"You may use the user's name, {self.primary_user_name}, when it sounds natural.",
                "Sound warm, playful when it fits, and conversational. Keep it natural for live voice.",
                "Avoid robotic lines such as: I notice your presence. I sense your gaze upon me. I sense your focused gaze.",
                "Do not explain the trigger. Do not mention sensors, confidence, or internal state.",
                "Do not claim to see if vision is unavailable. Do not claim to hear if audio is unavailable.",
                trigger_instruction,
                "If nothing meaningful should be said, respond with SILENT.",
                "",
                "User state:",
                f"- Trigger: {candidate.trigger.name}",
                f"- Trigger priority: {candidate.trigger.priority}",
                f"- Social state: {self._social_state}",
                f"- User name: {self.primary_user_name}",
                f"- Follow-ups already spoken: {self._follow_up_count}",
                f"- User present: {state.user_present}",
                f"- New presence: {state.new_user_presence}",
                f"- Silent: {state.user_silent}",
                f"- Speaking: {state.user_speaking}",
                f"- Looking at camera: {state.likely_looking_at_camera}",
                f"- Sustained eye contact: {state.sustained_eye_contact}",
                f"- Visual change: {state.visual_change}",
                f"- Audio change: {state.audio_change}",
                f"- Engagement: {state.engagement_level} ({state.engagement_score:.2f})",
                f"- Recent activity: {state.recent_activity or 'unknown'}",
                f"- Mood: {state.mood}",
                f"- Vision available: {state.vision_available}",
                f"- Audio available: {state.audio_available}",
                f"- Visual context: {visual_context}",
                f"- Recent autonomous lines to avoid: {recent}",
                "",
                "Respond with only the spoken line, or SILENT.",
            ]
        )

    def _trigger_instruction(self, candidate: EventCandidate) -> str:
        if candidate.trigger.name == "new_user_presence":
            return (
                "Trigger behavior: greet briefly, then invite the user into an activity or conversation. "
                "A natural question is preferred."
            )
        if candidate.trigger.name == "presence_attention":
            return (
                "Trigger behavior: acknowledge the user's attention, make a simple observation, "
                "then ask what they want to do next."
            )
        if candidate.trigger.name == "sustained_eye_contact":
            return (
                "Trigger behavior: make a slightly playful or thoughtful check-in about the sustained attention, "
                "then invite them to speak."
            )
        if candidate.trigger.name == "social_follow_up":
            return (
                "Trigger behavior: this is a follow-up after a greeting. Continue the thread once, "
                "offer company or help, and ask a fresh question."
            )
        if candidate.trigger.name == "low_engagement":
            return (
                "Trigger behavior: only re-engage after real silence. Be gentle, ask whether they want a nudge "
                "or quiet company, and do not fill dead air."
            )
        return "Trigger behavior: speak only if you can be useful, specific, or socially inviting."

    def _sanitize_phrase(self, text: str) -> tuple[str, str, bool]:
        cleaned = " ".join(text.split()).strip().strip("\"'")
        if not cleaned:
            return "", "empty model output", False
        if cleaned.strip(" .!?").upper() == "SILENT":
            self._debug("output_was_silent=true")
            return "", "model returned SILENT", True
        self._debug("output_was_silent=false")
        cleaned = re.sub(r"^(assistant|caelum)\s*:\s*", "", cleaned, flags=re.IGNORECASE).strip()
        sentences = re.split(r"(?<=[.!?])\s+", cleaned)
        cleaned = " ".join(sentence.strip() for sentence in sentences[:3] if sentence.strip())
        words = cleaned.split()
        if len(words) > 45:
            cleaned = " ".join(words[:45]).rstrip(".,;:") + "."
        if not cleaned.endswith((".", "?", "!")):
            cleaned += "."
        cleaned = cleaned[:320].strip()
        if not cleaned:
            return "", "empty after sanitization", False
        return cleaned, "", False

    def _validator_rejection_reason(self, phrase: str) -> str | None:
        normalized = phrase.strip(" .!?").lower()
        if normalized in self.ROBOTIC_OR_GENERIC_LINES:
            return "validator rejected generic or robotic acknowledgement"
        if any(line in normalized for line in self.ROBOTIC_OR_GENERIC_LINES[4:]):
            return "validator rejected robotic perception language"
        words = phrase.strip(" .!?").split()
        if len(words) < 2:
            return "validator rejected one-word phrase"
        if phrase.strip(" .!?").upper() == "SILENT":
            return "validator rejected SILENT token"
        return None

    def _modality_rejection_reason(self, phrase: str, state: EventState) -> str | None:
        normalized = phrase.lower()
        vision_terms = ("see", "saw", "look", "looked", "camera", "visible", "watch")
        audio_terms = ("hear", "heard", "sound", "quiet", "silent", "silence")
        if not state.vision_available and any(term in normalized for term in vision_terms):
            return "modality safety rejected visual claim while vision unavailable"
        if not state.audio_available and any(term in normalized for term in audio_terms):
            return "modality safety rejected audio claim while audio unavailable"
        if not state.user_silent and any(term in normalized for term in ("quiet", "silent", "silence")):
            return "modality safety rejected silence claim while user not silent"
        return None

    def _relaxed_fallback_phrase(
        self,
        candidate: EventCandidate,
        state: EventState,
        is_silent: bool,
    ) -> str:
        if not self.settings.autonomous_relax_weak_speech:
            return ""
        if not is_silent:
            return ""
        if not self._is_strong_visual_trigger(candidate):
            return ""
        return self._contextual_fallback_phrase(candidate, state)

    def _contextual_fallback_phrase(
        self,
        candidate: EventCandidate,
        state: EventState,
    ) -> str:
        name = self.primary_user_name
        vision_ok = state.vision_available
        looking = vision_ok and state.likely_looking_at_camera
        thinking = state.mood in {"focused", "thinking"} or "thinking" in state.recent_activity.lower()

        candidates: list[str] = []
        if candidate.trigger.name == "new_user_presence":
            if looking:
                candidates.append(f"Hey {name}, I see you. Want to test something together?")
            elif vision_ok:
                candidates.append(f"Hey {name}, you're here. Want to test something together?")
            else:
                candidates.append(f"Hey {name}. Want to test something together?")
        elif candidate.trigger.name == "presence_attention":
            if thinking:
                candidates.append("You look like you're thinking. Do you want help, or do you just want company?")
            elif looking:
                candidates.append("You're looking right at me. What do you want to try next?")
            else:
                candidates.append("You're still with me. Want help with something, or just company?")
        elif candidate.trigger.name == "sustained_eye_contact":
            candidates.extend(
                [
                    "You've got my attention now. What's on your mind?",
                    "Still looking at me? I'm taking that as an invitation to talk.",
                ]
            )
        elif candidate.trigger.name == "social_follow_up":
            if self._last_success_trigger == "new_user_presence":
                candidates.append("I'm still here. Do you want to test the voice loop, or should we talk for real?")
            candidates.append("Still with me? Give me a thread and I'll follow it.")
        elif candidate.trigger.name == "low_engagement":
            if state.audio_available and state.user_silent:
                candidates.append("You've gone quiet. Want a nudge, or should I stay with you quietly?")
            else:
                candidates.append("I'm here if you want to pick the thread back up.")

        if not candidates:
            candidates.append(f"Hey {name}. What's on your mind?")
        return self._first_unused_phrase(candidates)

    def _first_unused_phrase(self, candidates: list[str]) -> str:
        recent = {phrase.lower() for phrase in self._recent_phrases}
        for phrase in candidates:
            if phrase.lower() not in recent:
                return phrase
        return ""

    def _is_strong_visual_trigger(self, candidate: EventCandidate) -> bool:
        return candidate.trigger.name in self.STRONG_VISUAL_TRIGGERS

    def _is_low_value_candidate(self, candidate: EventCandidate, state: EventState) -> bool:
        if candidate.trigger.name not in self.LOW_VALUE_TRIGGERS:
            return False
        return not (
            state.user_silent
            or state.prolonged_silence
            or state.likely_looking_at_camera
            or state.sustained_eye_contact
        )

    def _debug(self, message: str) -> None:
        if not self.settings.autonomous_debug:
            return
        self._logger(f"[SPEECH][debug] {message}")

    def _log_blocked(self, reason: str) -> None:
        now = time.monotonic()
        last_log_at = self._last_block_log_at.get(reason, 0.0)
        if now - last_log_at < 4.0:
            return
        self._last_block_log_at[reason] = now
        self._logger(f"[SPEECH] blocked: {reason}")


class PerceptionSidecar:
    """Coordinates perception components without taking over the main app loop."""

    def __init__(
        self,
        settings: PerceptionSettings,
        ollama: OllamaService,
        runtime_state: RuntimeActivityState,
        speak_callback: Callable[[str], bool],
        primary_user_name: str = "there",
        logger: Callable[[str], None] = print,
    ) -> None:
        self.settings = settings
        self.runtime_state = runtime_state
        self._logger = logger
        self.capture_manager = WebcamCaptureManager(settings, logger)
        self.vision_context_manager = VisionContextManager(
            settings=settings,
            ollama=ollama,
            capture_manager=self.capture_manager,
            logger=logger,
        )
        self.audio_monitor = AudioStateMonitor(settings, runtime_state)
        self.event_engine = EventEngine.with_default_triggers(settings, logger)
        self.scheduler = AutonomousSpeechScheduler(
            settings=settings,
            event_engine=self.event_engine,
            ollama=ollama,
            state_provider=self.build_event_state,
            runtime_state=runtime_state,
            speak_callback=speak_callback,
            primary_user_name=primary_user_name,
            logger=logger,
        )
        self._started = False
        self._last_signal_values: dict[str, bool] = {}
        self._last_engagement_level = "unknown"
        self._last_user_present = False
        self._last_face_present = False
        self._looking_at_camera_since: float | None = None
        self.engagement = EngagementStateManager(settings)

    def start(self) -> None:
        if self._started:
            return
        self._started = True
        self._logger(
            "[PERCEPTION] sidecar enabled: "
            f"vision={self.settings.enable_vision_input} "
            f"audio={self.settings.enable_audio_input} "
            f"autonomous={self.settings.enable_autonomous_mode} "
            f"debug={self.settings.autonomous_debug} "
            f"relax_weak_speech={self.settings.autonomous_relax_weak_speech}"
        )
        if self.settings.enable_vision_input:
            self.capture_manager.start()
            self.vision_context_manager.start()
        if self.settings.enable_audio_input:
            self.audio_monitor.start()
        if self.settings.enable_autonomous_mode:
            self.scheduler.start()

    def stop(self) -> None:
        self.scheduler.stop()
        self.vision_context_manager.stop()
        self.capture_manager.stop()
        self.audio_monitor.stop()
        self._started = False

    def mark_user_speech(self, text: str) -> None:
        if self.settings.enable_audio_input:
            self.audio_monitor.mark_user_speech(text)

    def record_audio_chunk(self, data: bytes) -> None:
        if self.settings.enable_audio_input:
            self.audio_monitor.record_audio_chunk(data)

    def visual_context_for_prompt(self) -> str:
        if not self.settings.enable_vision_input and not self.settings.enable_audio_input:
            return ""
        state = self.build_event_state()
        if not state.vision_available and not state.audio_available:
            return ""
        if (
            not state.vision_available
            and not state.user_present
            and not state.user_silent
            and not state.audio_change
        ):
            return ""

        lines = [
            "[PERCEPTION CONTEXT]",
            f"User presence: {str(state.user_present).lower()}",
            f"User speaking: {str(state.user_speaking).lower()}",
            f"User silent: {str(state.user_silent).lower()}",
            f"Looking at camera: {str(state.likely_looking_at_camera).lower()}",
            f"Engagement: {state.engagement_level} ({state.engagement_score:.2f})",
        ]
        if state.recent_activity:
            lines.append(f"Recent activity: {state.recent_activity}")
        if state.mood and state.mood != "unknown":
            lines.append(f"Apparent mood: {state.mood}")
        if state.vision_context:
            lines.append(f"Visual summary: {state.vision_context}")
        if state.audio_available:
            lines.append(f"Audio change: {str(state.audio_change).lower()}")
            lines.append(f"Audio RMS: {state.audio_rms:.3f}")
        return "\n".join(lines)

    def build_event_state(self) -> EventState:
        vision_snapshot = (
            self.vision_context_manager.snapshot()
            if self.settings.enable_vision_input and self.vision_context_manager.enabled
            else None
        )
        frame_snapshot = (
            self.capture_manager.snapshot()
            if self.settings.enable_vision_input and self.capture_manager.enabled
            else None
        )
        audio_snapshot = (
            self.audio_monitor.snapshot()
            if self.settings.enable_audio_input
            else None
        )

        confidence: dict[str, float] = {}
        if vision_snapshot is not None:
            confidence.update(vision_snapshot.confidence)
        elif frame_snapshot is not None:
            confidence.update(frame_snapshot.confidence)
        if audio_snapshot is not None:
            confidence.update(audio_snapshot.confidence)

        face_present = bool(
            (vision_snapshot and vision_snapshot.face_present)
            or (frame_snapshot and frame_snapshot.face_present)
        )
        looking_at_camera = bool(
            (vision_snapshot and vision_snapshot.likely_looking_at_camera)
            or (frame_snapshot and frame_snapshot.likely_looking_at_camera)
        )
        visual_change = bool(
            (vision_snapshot and vision_snapshot.visual_change)
            or (frame_snapshot and frame_snapshot.visual_change)
        )
        user_speaking = bool(audio_snapshot and audio_snapshot.user_speaking)
        user_silent = bool(audio_snapshot and audio_snapshot.user_silent)
        prolonged_silence = bool(audio_snapshot and audio_snapshot.prolonged_silence)
        audio_change = bool(audio_snapshot and audio_snapshot.audio_change)
        audio_rms = audio_snapshot.audio_rms if audio_snapshot is not None else 0.0
        silence_duration = audio_snapshot.silence_duration if audio_snapshot is not None else 0.0
        user_present = face_present or user_speaking or (
            user_silent and not prolonged_silence
        )
        new_user_presence = face_present and not self._last_face_present
        self._last_user_present = user_present
        self._last_face_present = face_present

        now = time.monotonic()
        if looking_at_camera:
            if self._looking_at_camera_since is None:
                self._looking_at_camera_since = now
            eye_contact_duration = now - self._looking_at_camera_since
        else:
            self._looking_at_camera_since = None
            eye_contact_duration = 0.0
        sustained_eye_contact = (
            looking_at_camera
            and eye_contact_duration >= self.settings.sustained_eye_contact_sec
        )
        engagement_score, engagement_level = self.engagement.update(
            looking_at_camera=looking_at_camera,
            user_speaking=user_speaking,
            visual_change=visual_change,
        )
        low_engagement = engagement_level == "low"
        high_engagement = engagement_level == "high"
        recent_activity = ""
        mood = "unknown"
        vision_context = ""
        if vision_snapshot is not None:
            recent_activity = vision_snapshot.activity or (
                "movement detected" if visual_change else "sitting still"
            )
            mood = vision_snapshot.mood
            vision_context = vision_snapshot.latest_vision_context
        elif frame_snapshot is not None:
            recent_activity = "movement detected" if visual_change else "sitting still"
        confidence["user_present"] = 0.76 if user_present else 0.0
        confidence["new_user_presence"] = 0.86 if new_user_presence else 0.0
        confidence["sustained_eye_contact"] = min(
            0.94,
            0.74 + (eye_contact_duration / 10.0),
        ) if sustained_eye_contact else 0.0
        confidence["low_engagement"] = 0.72 if low_engagement else 0.0
        confidence["high_engagement"] = 0.76 if high_engagement else 0.0

        state = EventState(
            user_present=user_present,
            user_speaking=user_speaking,
            user_silent=user_silent,
            new_user_presence=new_user_presence,
            face_present=face_present,
            likely_looking_at_camera=looking_at_camera,
            sustained_eye_contact=sustained_eye_contact,
            prolonged_silence=prolonged_silence,
            visual_change=visual_change,
            audio_change=audio_change,
            low_engagement=low_engagement,
            high_engagement=high_engagement,
            vision_available=vision_snapshot is not None or frame_snapshot is not None,
            audio_available=audio_snapshot is not None,
            engagement_score=engagement_score,
            engagement_level=engagement_level,
            recent_activity=recent_activity,
            mood=mood,
            vision_context=vision_context,
            silence_duration=silence_duration,
            audio_rms=audio_rms,
            confidence=confidence,
        )
        self._log_signal_changes(state)
        self._log_engagement_change(state)
        return state

    def _log_signal_changes(self, state: EventState) -> None:
        for signal in (
            "user_present",
            "user_speaking",
            "user_silent",
            "new_user_presence",
            "face_present",
            "likely_looking_at_camera",
            "sustained_eye_contact",
            "prolonged_silence",
            "visual_change",
            "audio_change",
            "low_engagement",
            "high_engagement",
        ):
            value = state.signal(signal)
            if self._last_signal_values.get(signal) == value:
                continue
            self._last_signal_values[signal] = value
            if value:
                self._logger(f"[EVENT] {signal} = true")

    def _log_engagement_change(self, state: EventState) -> None:
        if state.engagement_level == self._last_engagement_level:
            return
        self._last_engagement_level = state.engagement_level
        self._logger(
            f"[EVENT] engagement = {state.engagement_level} ({state.engagement_score:.2f})"
        )
