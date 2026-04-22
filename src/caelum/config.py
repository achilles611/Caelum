from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class PiperVoiceSettings:
    speaker: int | None = None
    length_scale: float | None = None
    noise_scale: float | None = None
    noise_w_scale: float | None = None
    sentence_silence: float | None = None


@dataclass(frozen=True)
class BehaviorSettings:
    normal_max_tokens: int = 320
    verbose_max_tokens: int = 700
    symbolic_max_tokens: int = 420
    concise_sentence_limit: int = 6
    max_bullets: int = 3


@dataclass(frozen=True)
class PerceptionSettings:
    enable_vision_input: bool = True
    enable_audio_input: bool = True
    enable_autonomous_mode: bool = True
    autonomous_debug: bool = False
    autonomous_relax_weak_speech: bool = False
    autonomous_global_cooldown_sec: float = 5.0
    frame_interval_sec: float = 1.0 / 12.0
    vision_interval_sec: float = 6.0
    autonomous_cooldown_sec: float = 18.0
    autonomous_follow_up_cooldown_sec: float = 7.0
    autonomous_follow_up_window_sec: float = 35.0
    autonomous_max_follow_ups: int = 2
    idle_timeout_sec: float = 20.0
    sustained_eye_contact_sec: float = 2.5
    camera_index: int = 0
    vision_model: str = "llava"
    vision_timeout_sec: int = 45
    vision_max_sentences: int = 2
    event_evaluation_interval_sec: float = 1.0
    visual_change_threshold: float = 10.0
    audio_change_rms_delta: float = 0.05
    audio_energy_speech_threshold: float = 0.025
    audio_change_window_sec: float = 3.0
    engagement_window: int = 20
    low_engagement_threshold: float = 0.25
    high_engagement_threshold: float = 0.70
    autonomous_speech_model: str = ""
    autonomous_speech_timeout_sec: int = 30


def _to_int(value: Any) -> int | None:
    if value in ("", None):
        return None
    return int(value)


def _to_float(value: Any) -> float | None:
    if value in ("", None):
        return None
    return float(value)


def _to_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _to_string_map(value: Any) -> dict[str, str]:
    if not isinstance(value, dict):
        return {}
    return {str(key): str(item) for key, item in value.items()}


def _to_dict_list(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, dict)]


@dataclass
class AssistantConfig:
    raw: dict[str, Any]

    @property
    def name(self) -> str:
        assistant = self.raw.get("assistant", {})
        return str(assistant.get("name", "Offline Assistant"))

    @property
    def mode(self) -> str:
        assistant = self.raw.get("assistant", {})
        return str(assistant.get("mode", "offline"))

    @property
    def project_roots(self) -> list[str]:
        projects = self.raw.get("projects", {})
        roots = projects.get("roots", [])
        return [str(root) for root in roots]

    @property
    def personality_path(self) -> str:
        assistant = self.raw.get("assistant", {})
        return str(assistant.get("personality_path", "caelum personality.rtf"))

    @property
    def user_context_path(self) -> str:
        assistant = self.raw.get("assistant", {})
        return str(assistant.get("user_context_path", ""))

    @property
    def user_context_paths(self) -> list[str]:
        assistant = self.raw.get("assistant", {})
        paths = assistant.get("user_context_paths")
        if isinstance(paths, list):
            return [str(path) for path in paths if str(path).strip()]

        fallback_path = self.user_context_path
        return [fallback_path] if fallback_path else []

    @property
    def primary_user_name(self) -> str:
        assistant = self.raw.get("assistant", {})
        return str(assistant.get("primary_user_name", "User"))

    @property
    def behavior_settings(self) -> BehaviorSettings:
        behavior = self.raw.get("behavior", {})
        return BehaviorSettings(
            normal_max_tokens=int(behavior.get("normal_max_tokens", 320)),
            verbose_max_tokens=int(behavior.get("verbose_max_tokens", 700)),
            symbolic_max_tokens=int(behavior.get("symbolic_max_tokens", 420)),
            concise_sentence_limit=int(behavior.get("concise_sentence_limit", 6)),
            max_bullets=int(behavior.get("max_bullets", 3)),
        )

    @property
    def perception_settings(self) -> PerceptionSettings:
        perception = self.raw.get("perception", {})
        if not isinstance(perception, dict):
            perception = {}

        def value(name: str, default: Any) -> Any:
            return perception.get(name, perception.get(name.lower(), default))

        return PerceptionSettings(
            enable_vision_input=_to_bool(value("ENABLE_VISION_INPUT", True)),
            enable_audio_input=_to_bool(value("ENABLE_AUDIO_INPUT", True)),
            enable_autonomous_mode=_to_bool(value("ENABLE_AUTONOMOUS_MODE", True)),
            autonomous_debug=_to_bool(value("AUTONOMOUS_DEBUG", False)),
            autonomous_relax_weak_speech=_to_bool(value("AUTONOMOUS_RELAX_WEAK_SPEECH", False)),
            autonomous_global_cooldown_sec=float(value("AUTONOMOUS_GLOBAL_COOLDOWN_SEC", 5.0)),
            frame_interval_sec=float(value("FRAME_INTERVAL_SEC", 1.0 / 12.0)),
            vision_interval_sec=float(value("VISION_INTERVAL_SEC", 6.0)),
            autonomous_cooldown_sec=float(value("AUTONOMOUS_COOLDOWN_SEC", 18.0)),
            autonomous_follow_up_cooldown_sec=float(value("AUTONOMOUS_FOLLOW_UP_COOLDOWN_SEC", 7.0)),
            autonomous_follow_up_window_sec=float(value("AUTONOMOUS_FOLLOW_UP_WINDOW_SEC", 35.0)),
            autonomous_max_follow_ups=int(value("AUTONOMOUS_MAX_FOLLOW_UPS", 2)),
            idle_timeout_sec=float(value("IDLE_TIMEOUT_SEC", 20.0)),
            sustained_eye_contact_sec=float(value("SUSTAINED_EYE_CONTACT_SEC", 2.5)),
            camera_index=int(value("CAMERA_INDEX", 0)),
            vision_model=str(value("VISION_MODEL", "llava")),
            vision_timeout_sec=int(value("VISION_TIMEOUT_SEC", 45)),
            vision_max_sentences=int(value("VISION_MAX_SENTENCES", 2)),
            event_evaluation_interval_sec=float(value("EVENT_EVALUATION_INTERVAL_SEC", 1.0)),
            visual_change_threshold=float(value("VISUAL_CHANGE_THRESHOLD", 10.0)),
            audio_change_rms_delta=float(value("AUDIO_CHANGE_RMS_DELTA", 0.05)),
            audio_energy_speech_threshold=float(value("AUDIO_ENERGY_SPEECH_THRESHOLD", 0.025)),
            audio_change_window_sec=float(value("AUDIO_CHANGE_WINDOW_SEC", 3.0)),
            engagement_window=int(value("ENGAGEMENT_WINDOW", 20)),
            low_engagement_threshold=float(value("LOW_ENGAGEMENT_THRESHOLD", 0.25)),
            high_engagement_threshold=float(value("HIGH_ENGAGEMENT_THRESHOLD", 0.70)),
            autonomous_speech_model=str(value("AUTONOMOUS_SPEECH_MODEL", "")),
            autonomous_speech_timeout_sec=int(value("AUTONOMOUS_SPEECH_TIMEOUT_SEC", 30)),
        )

    @property
    def ollama_base_url(self) -> str:
        services = self.raw.get("services", {})
        ollama = services.get("ollama", {})
        return str(ollama.get("base_url", "http://127.0.0.1:11434"))

    @property
    def ollama_model(self) -> str:
        services = self.raw.get("services", {})
        ollama = services.get("ollama", {})
        return str(ollama.get("model", "llama3.2:3b"))

    @property
    def ollama_voice_model(self) -> str:
        services = self.raw.get("services", {})
        ollama = services.get("ollama", {})
        return str(ollama.get("voice_model", self.ollama_model))

    @property
    def ollama_fallback_model(self) -> str:
        services = self.raw.get("services", {})
        ollama = services.get("ollama", {})
        return str(ollama.get("fallback_model", self.ollama_model))

    @property
    def ollama_timeout_seconds(self) -> int:
        services = self.raw.get("services", {})
        ollama = services.get("ollama", {})
        return int(ollama.get("timeout_seconds", 60))

    @property
    def ollama_fast_timeout_seconds(self) -> int:
        services = self.raw.get("services", {})
        ollama = services.get("ollama", {})
        return int(ollama.get("fast_timeout_seconds", 45))

    @property
    def piper_executable_path(self) -> str:
        services = self.raw.get("services", {})
        piper = services.get("piper", {})
        return str(piper.get("executable_path", ""))

    @property
    def piper_model_path(self) -> str:
        services = self.raw.get("services", {})
        piper = services.get("piper", {})
        return str(piper.get("model_path", ""))

    @property
    def piper_config_path(self) -> str:
        services = self.raw.get("services", {})
        piper = services.get("piper", {})
        return str(piper.get("config_path", ""))

    @property
    def piper_output_dir(self) -> str:
        services = self.raw.get("services", {})
        piper = services.get("piper", {})
        return str(piper.get("output_dir", ""))

    @property
    def piper_style(self) -> str | None:
        services = self.raw.get("services", {})
        piper = services.get("piper", {})
        value = piper.get("style")
        if value in ("", None):
            return None
        return str(value)

    @property
    def piper_styles(self) -> dict[str, dict[str, Any]]:
        services = self.raw.get("services", {})
        piper = services.get("piper", {})
        styles = piper.get("styles", {})
        if not isinstance(styles, dict):
            return {}
        return {
            str(name): payload
            for name, payload in styles.items()
            if isinstance(payload, dict)
        }

    @property
    def piper_speaker(self) -> int | None:
        services = self.raw.get("services", {})
        piper = services.get("piper", {})
        return _to_int(piper.get("speaker"))

    @property
    def piper_length_scale(self) -> float | None:
        services = self.raw.get("services", {})
        piper = services.get("piper", {})
        return _to_float(piper.get("length_scale"))

    @property
    def piper_noise_scale(self) -> float | None:
        services = self.raw.get("services", {})
        piper = services.get("piper", {})
        return _to_float(piper.get("noise_scale"))

    @property
    def piper_noise_w_scale(self) -> float | None:
        services = self.raw.get("services", {})
        piper = services.get("piper", {})
        return _to_float(piper.get("noise_w_scale"))

    @property
    def piper_sentence_silence(self) -> float | None:
        services = self.raw.get("services", {})
        piper = services.get("piper", {})
        return _to_float(piper.get("sentence_silence"))

    def resolve_piper_settings(self, style_override: str | None = None) -> PiperVoiceSettings:
        styles = self.piper_styles
        active_style = style_override or self.piper_style
        style_payload = styles.get(active_style, {}) if active_style else {}

        return PiperVoiceSettings(
            speaker=_to_int(style_payload.get("speaker", self.piper_speaker)),
            length_scale=_to_float(style_payload.get("length_scale", self.piper_length_scale)),
            noise_scale=_to_float(style_payload.get("noise_scale", self.piper_noise_scale)),
            noise_w_scale=_to_float(style_payload.get("noise_w_scale", self.piper_noise_w_scale)),
            sentence_silence=_to_float(
                style_payload.get("sentence_silence", self.piper_sentence_silence)
            ),
        )

    @property
    def vosk_model_path(self) -> str:
        services = self.raw.get("services", {})
        vosk = services.get("vosk", {})
        return str(vosk.get("model_path", ""))

    @property
    def vosk_device_index(self) -> int | None:
        services = self.raw.get("services", {})
        vosk = services.get("vosk", {})
        value = vosk.get("device_index")
        if value in ("", None):
            return None
        return int(value)

    @property
    def vosk_sample_rate(self) -> int | None:
        services = self.raw.get("services", {})
        vosk = services.get("vosk", {})
        value = vosk.get("sample_rate")
        if value in ("", None):
            return None
        return int(value)

    @property
    def whisper_cpp_executable_path(self) -> str:
        services = self.raw.get("services", {})
        whisper_cpp = services.get("whisper_cpp", {})
        return str(whisper_cpp.get("executable_path", ""))

    @property
    def whisper_cpp_model_path(self) -> str:
        services = self.raw.get("services", {})
        whisper_cpp = services.get("whisper_cpp", {})
        return str(whisper_cpp.get("model_path", ""))

    @property
    def whisper_cpp_language(self) -> str:
        services = self.raw.get("services", {})
        whisper_cpp = services.get("whisper_cpp", {})
        return str(whisper_cpp.get("language", "en"))

    @property
    def whisper_cpp_threads(self) -> int:
        services = self.raw.get("services", {})
        whisper_cpp = services.get("whisper_cpp", {})
        return int(whisper_cpp.get("threads", 4))

    @property
    def whisper_cpp_device_index(self) -> int | None:
        services = self.raw.get("services", {})
        whisper_cpp = services.get("whisper_cpp", {})
        value = whisper_cpp.get("device_index")
        if value in ("", None):
            return None
        return int(value)

    @property
    def whisper_cpp_sample_rate(self) -> int | None:
        services = self.raw.get("services", {})
        whisper_cpp = services.get("whisper_cpp", {})
        value = whisper_cpp.get("sample_rate")
        if value in ("", None):
            return None
        return int(value)

    @property
    def whisper_cpp_recordings_dir(self) -> str:
        services = self.raw.get("services", {})
        whisper_cpp = services.get("whisper_cpp", {})
        return str(whisper_cpp.get("recordings_dir", "data/stt"))

    @property
    def whisper_cpp_keep_recordings(self) -> bool:
        services = self.raw.get("services", {})
        whisper_cpp = services.get("whisper_cpp", {})
        return bool(whisper_cpp.get("keep_recordings", False))

    @property
    def whisper_cpp_generated_corrections_path(self) -> str:
        services = self.raw.get("services", {})
        whisper_cpp = services.get("whisper_cpp", {})
        return str(whisper_cpp.get("generated_corrections_path", "data/voice_training/generated_corrections.yaml"))

    @property
    def whisper_cpp_initial_prompt(self) -> str:
        services = self.raw.get("services", {})
        whisper_cpp = services.get("whisper_cpp", {})
        return str(whisper_cpp.get("initial_prompt", "")).strip()

    @property
    def whisper_cpp_corrections(self) -> dict[str, str]:
        services = self.raw.get("services", {})
        whisper_cpp = services.get("whisper_cpp", {})
        return _to_string_map(whisper_cpp.get("corrections", {}))

    @property
    def whisper_cpp_contextual_confusions(self) -> list[dict[str, Any]]:
        services = self.raw.get("services", {})
        whisper_cpp = services.get("whisper_cpp", {})
        return _to_dict_list(whisper_cpp.get("contextual_confusions", []))


def load_config(path: Path) -> AssistantConfig:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing config file at {path}. Copy config/assistant.example.yaml to config/assistant.yaml first."
        )

    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}

    return AssistantConfig(raw=payload)
