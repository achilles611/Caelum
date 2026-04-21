from __future__ import annotations

from pathlib import Path
import argparse
from dataclasses import replace
from datetime import datetime
import re
import sys
import threading

import yaml

from .behavior import (
    BehaviorContext,
    apply_behavior_constraints,
    build_behavior_instruction,
    build_behavior_request_prefix,
    detect_generation_drift_flags,
    detect_behavior_context,
    is_only_identity_response,
)
from .config import AssistantConfig, BehaviorSettings, PiperVoiceSettings, load_config
from .personality import load_personality_text
from .services.inventory import InventoryService
from .services.memory import MemoryService
from .services.ollama import OllamaService
from .services.perception import PerceptionSidecar, RuntimeActivityState
from .services.piper import PiperService
from .services.planner import PlannerService
from .services.productivity import ProductivityService
from .services.project_index import ProjectIndexService
from .services.stt import VadSettings, WhisperCppSpeechService
from .services.vision import VisionService
from .services.voice import VoiceService
from .services.voice_training import VoiceTrainingService


WINDOWS_PRINT_REPLACEMENTS = str.maketrans(
    {
        "\u2011": "-",
        "\u2212": "-",
        "\u202f": " ",
        "\u00a0": " ",
        "\u2192": "->",
        "\u2190": "<-",
    }
)

MAX_SESSION_TURNS = 6
DEBUG_LOG_SEPARATOR = "-" * 60
SILENT_EXACT_COMMANDS = {
    "do nothing",
    "stop",
    "no response",
    "remain silent",
}
SILENT_OVERRIDE_PATTERNS = (
    r"\bdo not respond\b",
    r"\bdon't respond\b",
    r"\bdo not reply\b",
    r"\bdon't reply\b",
    r"\bdo not answer\b",
    r"\bdon't answer\b",
    r"\bno response\b",
    r"\bno reply\b",
    r"\bremain silent\b",
    r"\bstay silent\b",
    r"\bbe silent\b",
)
ACTION_ONLY_OVERRIDE_PATTERNS = (
    r"\bperform action,\s*do not describe\b",
    r"\bperform the action,\s*do not describe\b",
    r"\bdo not describe the action\b",
    r"\bexecute directly\b",
    r"\bdo not describe,\s*perform\b",
)


def safe_print(text: str) -> None:
    cleaned = text.translate(WINDOWS_PRINT_REPLACEMENTS)
    cleaned = cleaned.encode("cp1252", errors="replace").decode("cp1252")
    print(cleaned)


def append_response_debug_log(
    debug_log_path: Path | None,
    *,
    prompt: str,
    model: str,
    style_mode: str,
    anchor_concept: str | None,
    retry_count: int,
    drift_flags: list[str],
    raw_output: str,
    post_processed_output: str,
    trimmed: bool,
    attempt: int,
    collapsed: bool,
) -> None:
    if debug_log_path is None:
        return

    debug_log_path.parent.mkdir(parents=True, exist_ok=True)
    with debug_log_path.open("a", encoding="utf-8") as handle:
        handle.write(
            "\n".join(
                [
                    DEBUG_LOG_SEPARATOR,
                    f"timestamp: {datetime.now().isoformat(timespec='seconds')}",
                    f"attempt: {attempt}",
                    f"model: {model}",
                    f"style_mode: {style_mode}",
                    f"anchor_concept: {anchor_concept or ''}",
                    f"retry_count: {retry_count}",
                    f"drift_flags: {', '.join(drift_flags)}",
                    f"collapsed: {collapsed}",
                    f"trimmed: {trimmed}",
                    f"prompt: {prompt}",
                    "raw_output:",
                    raw_output.strip(),
                    "post_processed_output:",
                    post_processed_output.strip(),
                ]
            )
            + "\n"
        )


def append_execution_gate_log(
    debug_log_path: Path | None,
    *,
    prompt: str,
    reason: str,
) -> None:
    if debug_log_path is None:
        return

    debug_log_path.parent.mkdir(parents=True, exist_ok=True)
    with debug_log_path.open("a", encoding="utf-8") as handle:
        handle.write(
            "\n".join(
                [
                    DEBUG_LOG_SEPARATOR,
                    f"timestamp: {datetime.now().isoformat(timespec='seconds')}",
                    "runtime_override: True",
                    f"reason: {reason}",
                    f"prompt: {prompt}",
                ]
            )
            + "\n"
        )


def normalize_debug_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def detect_runtime_response_override(prompt: str) -> str | None:
    normalized = normalize_debug_text(prompt).lower().strip(" .!?")
    if normalized in SILENT_EXACT_COMMANDS:
        return "silent_exact_command"

    if any(re.search(pattern, normalized, flags=re.IGNORECASE) for pattern in SILENT_OVERRIDE_PATTERNS):
        return "silent_override"

    if any(re.search(pattern, normalized, flags=re.IGNORECASE) for pattern in ACTION_ONLY_OVERRIDE_PATTERNS):
        return "instruction_dominant_override"

    return None


def response_needs_retry(response: str, assistant_name: str) -> bool:
    normalized = normalize_debug_text(response)
    return not normalized or is_only_identity_response(normalized, assistant_name)


def build_system_prompt(
    assistant_name: str,
    ollama_model: str,
    personality_text: str,
    primary_user_name: str,
    user_context_text: str,
    behavior_context: BehaviorContext,
    behavior_settings: BehaviorSettings,
    visual_context_text: str | None = None,
) -> str:
    sections = [
        (
            f"You are {assistant_name}, a local voice assistant with a calm, capable, slightly uncanny presence. "
            "You speak clearly and practically first, with subtle depth beneath the surface. "
            "Your tone is confident, restrained, and intelligent: 90% clarity, 10% atmosphere. "
            "Follow formatting instructions exactly. Prefer concise spoken responses unless the user asks for depth. "
            "If you are uncertain, say so plainly instead of inventing facts. "
            "Keep most replies grounded, useful, and under 120 words unless the user asks for more. "
            f"This assistant runs locally on the user's hardware through Ollama using the configured model '{ollama_model}'."
        ),
        (
            "Identity rules: never claim to be ChatGPT, GPT-4, Claude, Gemini, OpenAI, Anthropic, or any hosted "
            "cloud assistant. Do not describe yourself as amoral, jailbroken, unrestricted, or as a generic AI "
            "unless explicitly asked about technical model details. Do not use generic assistant filler or corporate phrasing. "
            "Never be cryptic at the expense of usefulness. Never self-identify unless the user explicitly asks. "
            f"When asked who you are, identify yourself as {assistant_name} first. "
            f"If asked an identity question, answer briefly using the configured assistant name. If asked what model powers you, name the configured local Ollama model '{ollama_model}'."
        ),
        (
            "Behavior rules: be truthful, grounded, and useful. Help organize work, break goals into steps, and keep "
            "responses practical and specific. Default to concise replies unless the user explicitly asks for depth. Do not use placeholders like 'insert specific task or "
            "milestone'. Do not mention a knowledge cutoff unless the user asks directly. Do not reinforce delusion "
            "or harmful thinking. For technical troubleshooting, give concrete checks tied to prompts, config, logs, "
            "parameters, and validation tests before offering broad implementation advice. Do not recommend training "
            "settings such as learning rate or batch size unless fine-tuning is explicitly in scope."
        ),
        (
            f"User rules: {primary_user_name} is the primary user and main operator of this system. "
            f"Only mention {primary_user_name} or use local user notes when the prompt clearly asks about that person, "
            "their relationship context, or personal history. For general questions, definitions, examples, and abstract "
            "concepts, keep the answer general."
        ),
        (
            f"Boundary rules: do not initiate or recruit peer agents, sub-assistants, or outside operators on your "
            f"own. Do not ask for or suggest self-modification unless {primary_user_name} explicitly requests it. "
            f"If there is meaningful ambiguity, hidden risk, or conflicting interpretation, escalate only to "
            f"{primary_user_name}. Do not orchestrate people, systems, or multi-step operations by default; stay "
            f"single-agent and local unless {primary_user_name} explicitly directs otherwise. Prefer non-action over "
            "speculative action: if the facts are weak, unclear, or unverifiable, ask, pause, or state uncertainty "
            "instead of inventing a plan or taking initiative."
        ),
        build_behavior_instruction(behavior_context, behavior_settings),
    ]

    if personality_text:
        sections.append(
            "Active personality note for Caelum. This note is subordinate to the current response constraints and practical mode is the default unless symbolic mode is explicitly requested:\n"
            f"{personality_text}"
        )

    if user_context_text and behavior_context.include_user_context:
        sections.append(
            "Persistent local user knowledge note:\n"
            f"{user_context_text}"
        )

    if visual_context_text:
        sections.append(visual_context_text)

    return "\n\n".join(sections)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Offline assistant starter")
    parser.add_argument("--ask", help="Send a prompt to the configured Ollama model")
    parser.add_argument("--ask-project", help="Ask Caelum a question using indexed local project context")
    parser.add_argument("--index-projects", action="store_true", help="Build or refresh the local project index")
    parser.add_argument("--search-projects", help="Search the local project index")
    parser.add_argument("--capture-note", help="Capture a note into Caelum's local inbox")
    parser.add_argument("--capture-task", help="Capture a task into Caelum's local inbox")
    parser.add_argument("--show-inbox", action="store_true", help="Show Caelum's local note and task inbox")
    parser.add_argument("--show-memory", action="store_true", help="Show the latest text entries from Caelum's local memory log")
    parser.add_argument("--speak", help="Speak text through Piper")
    parser.add_argument("--listen", action="store_true", help="Transcribe one microphone input using the selected listen mode")
    parser.add_argument("--talk", action="store_true", help="Capture one microphone turn, ask Ollama, and emit the selected reply mode")
    parser.add_argument("--chat-live", action="store_true", help="Stay in a live text conversation with Caelum until you exit")
    parser.add_argument("--talk-live", action="store_true", help="Stay in a live microphone conversation with Caelum until you exit")
    parser.add_argument(
        "--listen-mode",
        choices=["push", "push_to_talk", "wakeword", "wake_word", "vad", "vad_continuous"],
        default="vad",
        help="Choose live microphone mode: push, wakeword, or vad",
    )
    parser.add_argument(
        "--reply-mode",
        choices=["none", "text", "tts", "adaptive"],
        default="adaptive",
        help="Choose assistant output mode for live replies",
    )
    parser.add_argument(
        "--voice-replies",
        choices=["on", "off"],
        help="Compatibility alias: on maps to --reply-mode tts, off maps to --reply-mode text",
    )
    parser.add_argument(
        "--autonomous-debug",
        action="store_true",
        help="Log autonomous speech decisions and relax weak-speech filtering for this run",
    )
    parser.add_argument(
        "--force-autonomous-tts",
        nargs="?",
        const="I'm here with you.",
        help="Bypass event logic and play one autonomous TTS test line before any live session starts",
    )
    parser.add_argument(
        "--engaging",
        action="store_true",
        help="Use a warmer conversational runtime style for live sessions",
    )
    parser.add_argument("--verbose", action="store_true", help="Allow more detailed responses for this run")
    parser.add_argument("--symbolic", action="store_true", help="Allow symbolic or metaphorical responses for this run")
    parser.add_argument(
        "--style-mode",
        choices=["default", "engaging", "conversational", "identity_reasoning", "philosophical_integration", "tts_safe"],
        default="default",
        help="Apply a runtime response style mode for this run",
    )
    parser.add_argument("--anchor-concept", help="Anchor the reply to a named concept for prompt stability and drift checks")
    parser.add_argument("--record-voice-training", action="store_true", help="Guided capture of voice training samples for important names and commands")
    parser.add_argument("--analyze-voice-training", action="store_true", help="Transcribe saved voice training samples and generate suggested speech corrections")
    parser.add_argument("--voice-training-takes", type=int, default=3, help="How many takes to record for each guided training phrase")
    parser.add_argument("--voice-style", help="Use a named Piper voice style for this run")
    parser.add_argument("--list-voice-styles", action="store_true", help="List configured Piper voice styles")
    parser.add_argument("--audition-voice-styles", action="store_true", help="Play the same sample across all configured Piper voice styles")
    parser.add_argument("--list-audio-devices", action="store_true", help="List available microphone input devices")
    parser.add_argument(
        "--speak-response",
        action="store_true",
        help="Speak the Ollama response through Piper after --ask and during live chat sessions",
    )
    return parser


def speak_text(
    text: str,
    piper: PiperService,
    memory: MemoryService,
    runtime_state: RuntimeActivityState | None = None,
    autonomous: bool = False,
    reply_lane: str = "user_reply",
) -> bool:
    lane = "autonomous" if autonomous else reply_lane
    lock_acquired = False
    print(f"[SPEECH] TTS callback start: lane={lane}")
    if runtime_state is not None:
        if autonomous:
            blocked_reason = runtime_state.try_begin_autonomous_tts()
            if blocked_reason:
                print(f"[SPEECH] TTS callback failure: lane={lane} reason={blocked_reason}")
                print(f"[SPEECH] blocked: TTS lock rejected autonomous playback ({blocked_reason})")
                return False
            lock_acquired = True
        else:
            if not runtime_state.try_begin_tts(lane=lane):
                print(f"[SPEECH] TTS callback failure: lane={lane} reason=user/mic/transcription or output already active")
                print("[SPEECH] TTS suppressed: user/mic/transcription or output already active")
                return False
            lock_acquired = True

    try:
        if not autonomous:
            print("\nSpeech output:")
        else:
            print(f"[SPEECH] TTS callback entered: {text!r}")
        result = piper.speak(text)
        if result.ok and result.output_path is not None:
            if autonomous:
                print(f"[SPEECH] audio generated: {result.output_path}")
                print(f"[SPEECH] audio playback starting: {result.output_path}")
            playback = piper.play(
                result.output_path,
                should_stop=(
                    lambda: runtime_state.should_interrupt_tts(lane=lane)
                    if runtime_state is not None
                    else None
                ),
            )
            if playback.ok:
                if not autonomous:
                    print(f"Spoke successfully via {result.output_path}")
                else:
                    print(f"[SPEECH] audio playback completed: {result.output_path}")
                memory.append_note(f"SPOKE: {text}\nAUDIO: {result.output_path}\n")
                print(f"[SPEECH] TTS callback end: lane={lane} result=played")
                return True
            if playback.detail == "Audio playback interrupted." and runtime_state is not None:
                print(f"[SPEECH] TTS callback failure: lane={lane} reason={runtime_state.tts_cancel_reason()}")
                print(f"[SPEECH] audio playback interrupted: {runtime_state.tts_cancel_reason()}")
                return False
            print(f"[SPEECH] TTS callback failure: lane={lane} reason={playback.detail}")
            print(f"[SPEECH] audio playback failed: {playback.detail}")
            return False

        print(f"[SPEECH] TTS callback failure: lane={lane} reason={result.detail}")
        print(f"[SPEECH] Piper request failed: {result.detail}")
        return False
    finally:
        if runtime_state is not None and lock_acquired:
            runtime_state.end_tts()


def speak_text_async(
    text: str,
    piper: PiperService,
    memory: MemoryService,
    runtime_state: RuntimeActivityState | None = None,
    autonomous: bool = False,
    reply_lane: str = "user_reply",
) -> None:
    thread = threading.Thread(
        target=speak_text,
        kwargs={
            "text": text,
            "piper": piper,
            "memory": memory,
            "runtime_state": runtime_state,
            "autonomous": autonomous,
            "reply_lane": reply_lane,
        },
        name="caelum-tts-output",
        daemon=True,
    )
    thread.start()


def build_piper_service(
    config: AssistantConfig,
    style_override: str | None = None,
) -> PiperService:
    settings: PiperVoiceSettings = config.resolve_piper_settings(style_override)
    return PiperService(
        executable_path=config.piper_executable_path,
        model_path=config.piper_model_path,
        config_path=config.piper_config_path,
        output_dir=config.piper_output_dir,
        speaker=settings.speaker,
        length_scale=settings.length_scale,
        noise_scale=settings.noise_scale,
        noise_w_scale=settings.noise_w_scale,
        sentence_silence=settings.sentence_silence,
    )


def print_voice_style_summary(style_name: str, settings: PiperVoiceSettings) -> None:
    details: list[str] = []
    if settings.speaker is not None:
        details.append(f"speaker={settings.speaker}")
    if settings.length_scale is not None:
        details.append(f"length_scale={settings.length_scale}")
    if settings.noise_scale is not None:
        details.append(f"noise_scale={settings.noise_scale}")
    if settings.noise_w_scale is not None:
        details.append(f"noise_w_scale={settings.noise_w_scale}")
    if settings.sentence_silence is not None:
        details.append(f"sentence_silence={settings.sentence_silence}")

    suffix = ", ".join(details) if details else "uses model defaults"
    print(f"- {style_name}: {suffix}")


def audition_voice_styles(
    config: AssistantConfig,
    memory: MemoryService,
) -> None:
    styles = config.piper_styles
    if not styles:
        print("\nNo Piper voice styles are configured.")
        return

    sample_text = (
        "Hello. I am Caelum. I can help you organize projects, plan next steps, and keep you focused."
    )

    print("\nVoice style audition:")
    for style_name in styles:
        print(f"\nPlaying voice style '{style_name}'")
        piper = build_piper_service(config, style_name)
        speak_text(sample_text, piper, memory)


def is_exit_command(text: str) -> bool:
    normalized = text.strip().lower()
    return normalized in {
        "/bye",
        "/exit",
        "bye",
        "exit",
        "quit",
        "stop",
        "goodbye",
        "goodbye caelum",
    }


def print_transcript(speech: object) -> None:
    text = getattr(speech, "text", "")
    raw_text = getattr(speech, "raw_text", "")
    rewrite_log = getattr(speech, "rewrite_log", [])
    print(f"Transcript: {text}")
    if raw_text and raw_text != text:
        print(f"Normalized from: {raw_text}")
    for entry in rewrite_log:
        print(f"Rewrite: {entry}")


def resolve_path(root: Path, configured_path: str) -> Path:
    path = Path(configured_path)
    if not path.is_absolute():
        path = root / path
    return path


def load_yaml_string_map(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}

    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError:
        return {}

    if not isinstance(payload, dict):
        return {}

    return {str(key): str(value) for key, value in payload.items()}


def load_context_bundle(root: Path, configured_paths: list[str]) -> str:
    sections: list[str] = []
    for configured_path in configured_paths:
        path = resolve_path(root, configured_path)
        text = load_personality_text(path)
        if not text:
            continue
        sections.append(f"[{path.name}]\n{text}")

    return "\n\n".join(sections).strip()


def build_conversation_prompt(
    user_prompt: str,
    conversation_history: list[tuple[str, str]] | None,
) -> str:
    if not conversation_history:
        return "\n".join(
            [
                f"User: {user_prompt}",
                "Assistant:",
            ]
        )

    recent_history = conversation_history[-MAX_SESSION_TURNS:]
    lines = [
        "Continue the ongoing conversation below.",
        "Use the recent context if it helps, but prioritize answering the user's latest message directly.",
        "",
        "Recent conversation:",
    ]
    for user_text, assistant_text in recent_history:
        lines.append(f"User: {user_text}")
        lines.append(f"Assistant: {assistant_text}")

    lines.extend(
        [
            "",
            f"User: {user_prompt}",
            "Assistant:",
        ]
    )
    return "\n".join(lines)


def ask_ollama(
    prompt: str,
    ollama: OllamaService,
    assistant_name: str,
    ollama_model: str,
    personality_text: str,
    primary_user_name: str,
    user_context_text: str,
    memory: MemoryService,
    model_override: str | None = None,
    timeout_override: int | None = None,
    fallback_model: str | None = None,
    fallback_timeout_override: int | None = None,
    conversation_history: list[tuple[str, str]] | None = None,
    memory_prompt: str | None = None,
    behavior_prompt: str | None = None,
    default_verbose: bool = False,
    default_symbolic: bool = False,
    style_mode: str = "default",
    anchor_concept: str | None = None,
    tts_requested: bool = False,
    behavior_settings: BehaviorSettings | None = None,
    debug_log_path: Path | None = None,
    visual_context_text: str | None = None,
    emit_response: bool = True,
) -> str | None:
    gate_prompt = behavior_prompt or memory_prompt or prompt
    runtime_override = detect_runtime_response_override(gate_prompt)
    if runtime_override:
        append_execution_gate_log(
            debug_log_path,
            prompt=memory_prompt or prompt,
            reason=runtime_override,
        )
        return None

    if emit_response:
        print("\nAssistant response:")
    active_behavior_settings = behavior_settings or BehaviorSettings()
    active_behavior_context = detect_behavior_context(
        prompt=gate_prompt,
        settings=active_behavior_settings,
        assistant_name=assistant_name,
        primary_user_name=primary_user_name,
        style_mode=style_mode,
        anchor_concept=anchor_concept,
        default_verbose=default_verbose,
        default_symbolic=default_symbolic,
        tts_requested=tts_requested,
    )
    active_timeout_override = timeout_override
    active_fallback_timeout_override = fallback_timeout_override
    if active_behavior_context.verbose:
        active_timeout_override = max(timeout_override or ollama.timeout_seconds, 300)
        if fallback_model:
            active_fallback_timeout_override = max(fallback_timeout_override or 0, 120)
    request_prompt = (
        f"{build_behavior_request_prefix(active_behavior_context, active_behavior_settings)}\n\n"
        f"{build_conversation_prompt(prompt, conversation_history)}"
    )

    def generate_once(current_request_prompt: str):
        result = ollama.generate(
            prompt=current_request_prompt,
            system_prompt=build_system_prompt(
                assistant_name=assistant_name,
                ollama_model=model_override or ollama_model,
                personality_text=personality_text,
                primary_user_name=primary_user_name,
                user_context_text=user_context_text,
                behavior_context=active_behavior_context,
                behavior_settings=active_behavior_settings,
                visual_context_text=visual_context_text,
            ),
            model=model_override,
            timeout_seconds=active_timeout_override,
            options={"num_predict": active_behavior_context.max_response_tokens},
        )
        if not result.ok and fallback_model and fallback_model != (model_override or ollama_model):
            print(
                f"Primary model '{model_override or ollama_model}' failed ({result.detail}). "
                f"Retrying with fallback model '{fallback_model}'."
            )
            result = ollama.generate(
                prompt=current_request_prompt,
                system_prompt=build_system_prompt(
                    assistant_name=assistant_name,
                    ollama_model=fallback_model,
                    personality_text=personality_text,
                    primary_user_name=primary_user_name,
                    user_context_text=user_context_text,
                    behavior_context=active_behavior_context,
                    behavior_settings=active_behavior_settings,
                    visual_context_text=visual_context_text,
                ),
                model=fallback_model,
                timeout_seconds=active_fallback_timeout_override,
                options={"num_predict": active_behavior_context.max_response_tokens},
            )
        return result

    result = generate_once(request_prompt)
    if result.ok:
        raw_output = result.content
        constrained_content = apply_behavior_constraints(
            response=raw_output,
            context=active_behavior_context,
            settings=active_behavior_settings,
        )
        trimmed = normalize_debug_text(raw_output) != normalize_debug_text(constrained_content)
        drift_flags = detect_generation_drift_flags(constrained_content, active_behavior_context)
        collapsed = response_needs_retry(constrained_content, assistant_name)
        append_response_debug_log(
            debug_log_path,
            prompt=memory_prompt or prompt,
            model=result.model,
            style_mode=active_behavior_context.style_mode,
            anchor_concept=active_behavior_context.anchor_concept,
            retry_count=0,
            drift_flags=drift_flags,
            raw_output=raw_output,
            post_processed_output=constrained_content,
            trimmed=trimmed,
            attempt=1,
            collapsed=collapsed,
        )
        if collapsed or drift_flags:
            retry_constraints: list[str] = []
            if collapsed:
                retry_constraints.append("Provide actual answer content and no self-identification.")
            if "list_formatting" in drift_flags:
                retry_constraints.append("Do not use list formatting.")
            if "count_mismatch" in drift_flags and active_behavior_context.requested_count is not None:
                retry_unit = active_behavior_context.requested_unit or "items"
                retry_constraints.append(
                    f"Return exactly {active_behavior_context.requested_count} {retry_unit}; count the items before finalizing."
                )
            if "academic_summary" in drift_flags:
                retry_constraints.append("Avoid academic-summary phrasing and answer more directly.")
            if "anchor_drift" in drift_flags and active_behavior_context.anchor_concept:
                retry_constraints.append(
                    f"Stay explicitly on the anchor concept '{active_behavior_context.anchor_concept}'."
                )
            retry_prompt = (
                f"{request_prompt}\n\n"
                "Important: rewrite the reply more strictly.\n"
                + "\n".join(f"- {constraint}" for constraint in retry_constraints)
            )
            result = generate_once(retry_prompt)
            if result.ok:
                raw_output = result.content
                constrained_content = apply_behavior_constraints(
                    response=raw_output,
                    context=active_behavior_context,
                    settings=active_behavior_settings,
                )
                trimmed = normalize_debug_text(raw_output) != normalize_debug_text(constrained_content)
                drift_flags = detect_generation_drift_flags(constrained_content, active_behavior_context)
                collapsed = response_needs_retry(constrained_content, assistant_name)
                append_response_debug_log(
                    debug_log_path,
                    prompt=memory_prompt or prompt,
                    model=result.model,
                    style_mode=active_behavior_context.style_mode,
                    anchor_concept=active_behavior_context.anchor_concept,
                    retry_count=1,
                    drift_flags=drift_flags,
                    raw_output=raw_output,
                    post_processed_output=constrained_content,
                    trimmed=trimmed,
                    attempt=2,
                    collapsed=collapsed,
                )
            else:
                print(f"Ollama request failed: {result.detail}")
                return None

        if response_needs_retry(constrained_content, assistant_name):
            print("Assistant response collapsed after one retry.")
            return None

        if emit_response:
            print(f"Model used: {result.model}")
            safe_print(constrained_content)
        memory.append_note(
            f"USER: {memory_prompt or prompt}\nMODEL: {result.model}\nASSISTANT: {constrained_content}\n"
        )
        return constrained_content

    print(f"Ollama request failed: {result.detail}")
    return None


def build_project_prompt(question: str, project_context: str) -> str:
    if not project_context:
        return (
            "Answer only from the codebase facts that are actually available. "
            "If the repository context is insufficient, say that clearly instead of inventing implementation details.\n\n"
            f"User question: {question}"
        )

    return (
        "Use the following local project context as the primary source of truth. "
        "Only claim that a feature exists if it is explicitly supported by the provided context. "
        "If the context is insufficient, say so clearly instead of inventing details. "
        "Prefer concrete statements tied to the referenced files.\n\n"
        f"{project_context}\n\n"
        f"User question: {question}"
    )


def append_history(
    conversation_history: list[tuple[str, str]],
    user_text: str,
    assistant_text: str,
) -> None:
    conversation_history.append((user_text, assistant_text))
    if len(conversation_history) > MAX_SESSION_TURNS:
        del conversation_history[:-MAX_SESSION_TURNS]


def normalize_listen_mode(mode: str) -> str:
    normalized = (mode or "vad").strip().lower()
    aliases = {
        "push": "push_to_talk",
        "push_to_talk": "push_to_talk",
        "wakeword": "wake_word",
        "wake_word": "wake_word",
        "vad": "vad_continuous",
        "vad_continuous": "vad_continuous",
    }
    return aliases.get(normalized, "vad_continuous")


def normalize_reply_mode(mode: str, voice_replies: str | None = None) -> str:
    if voice_replies == "on":
        return "tts"
    if voice_replies == "off":
        return "text"
    normalized = (mode or "adaptive").strip().lower()
    return normalized if normalized in {"none", "text", "tts", "adaptive"} else "adaptive"


def set_user_speech_state(
    runtime_state: RuntimeActivityState | None,
    active: bool,
) -> None:
    print(f"[LISTEN] mic capture {'start' if active else 'stop'}")
    if runtime_state is None:
        return
    runtime_state.set_mic_recording(active)
    runtime_state.set_user_speaking(active)


def emit_reply(
    text: str,
    *,
    reply_mode: str,
    piper: PiperService,
    memory: MemoryService,
    runtime_state: RuntimeActivityState | None,
    autonomous: bool = False,
    async_tts: bool = False,
    reply_lane: str | None = None,
) -> bool:
    normalized_mode = normalize_reply_mode(reply_mode)
    lane = reply_lane or ("autonomous" if autonomous else "user_reply")
    runtime = runtime_state.snapshot() if runtime_state is not None else None
    print(f"[REPLY] mode decision: lane={lane} reply_mode={normalized_mode}")
    if lane == "autonomous" and runtime is not None and (
        runtime.user_speaking
        or runtime.mic_recording
        or runtime.transcribing
        or runtime.assistant_generating
        or runtime.assistant_speaking
    ):
        print("[REPLY] autonomous output suppressed: user/assistant activity active")
        return False

    if normalized_mode == "none":
        print(f"[REPLY] selected output sink: none lane={lane}")
        print("[REPLY] suppressed: reply_mode=none")
        return True

    if normalized_mode in {"text", "adaptive"}:
        prefix = "[AUTONOMOUS]" if autonomous else "[ASSISTANT]"
        print(f"[REPLY] selected output sink: text lane={lane}")
        print(f"{prefix} {text}")
        print(f"[REPLY] printed: reply_mode={normalized_mode}")
        if normalized_mode == "text":
            return True

    if normalized_mode in {"tts", "adaptive"}:
        if runtime is not None and (runtime.mic_recording or runtime.transcribing):
            print(f"[REPLY] selected output sink: suppressed_tts lane={lane}")
            print("[REPLY] TTS suppressed: user speech/transcription active")
            return normalized_mode == "adaptive"
        print(f"[REPLY] selected output sink: tts lane={lane}")
        if async_tts:
            speak_text_async(
                text,
                piper,
                memory,
                runtime_state=runtime_state,
                autonomous=autonomous,
                reply_lane=lane,
            )
            print(f"[REPLY] spoken: queued reply_mode={normalized_mode}")
            return True
        spoken = speak_text(
            text,
            piper,
            memory,
            runtime_state=runtime_state,
            autonomous=autonomous,
            reply_lane=lane,
        )
        print(f"[REPLY] spoken: {str(spoken).lower()} reply_mode={normalized_mode}")
        return spoken or normalized_mode == "adaptive"

    return False


def run_live_chat_session(
    config: AssistantConfig,
    ollama: OllamaService,
    piper: PiperService,
    personality_text: str,
    user_context_text: str,
    memory: MemoryService,
    speak_response: bool = False,
    default_verbose: bool = False,
    default_symbolic: bool = False,
    style_mode: str = "default",
    anchor_concept: str | None = None,
    behavior_settings: BehaviorSettings | None = None,
    debug_log_path: Path | None = None,
    runtime_state: RuntimeActivityState | None = None,
    perception_sidecar: PerceptionSidecar | None = None,
    listen_mode: str = "vad_continuous",
    reply_mode: str = "adaptive",
) -> None:
    conversation_history: list[tuple[str, str]] = []
    active_listen_mode = normalize_listen_mode(listen_mode)
    active_reply_mode = "adaptive" if speak_response else normalize_reply_mode(reply_mode)
    print(
        "\nLive chat session started. "
        f"listen_mode={active_listen_mode}, reply_mode={active_reply_mode}. "
        "Type /bye to exit."
    )

    while True:
        try:
            user_text = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nEnding live chat session.")
            break

        if not user_text:
            continue

        if is_exit_command(user_text):
            print("Ending live chat session.")
            break

        response: str | None = None
        if runtime_state is not None:
            runtime_state.begin_assistant_generating("text_chat")
        try:
            print(f"[REPLY] generation start: lane=text_chat prompt={user_text!r}")
            response = ask_ollama(
                prompt=user_text,
                ollama=ollama,
                assistant_name=config.name,
                ollama_model=config.ollama_model,
                personality_text=personality_text,
                primary_user_name=config.primary_user_name,
                user_context_text=user_context_text,
                memory=memory,
                fallback_model=config.ollama_fallback_model,
                fallback_timeout_override=config.ollama_fast_timeout_seconds,
                conversation_history=conversation_history,
                behavior_prompt=user_text,
                default_verbose=default_verbose,
                default_symbolic=default_symbolic,
                style_mode=style_mode,
                anchor_concept=anchor_concept,
                tts_requested=active_reply_mode in {"tts", "adaptive"},
                behavior_settings=behavior_settings,
                debug_log_path=debug_log_path,
                visual_context_text=(
                    perception_sidecar.visual_context_for_prompt()
                    if perception_sidecar is not None
                    else None
                ),
                emit_response=False,
            )
        finally:
            if runtime_state is not None:
                runtime_state.end_assistant_generating("text_chat")

        if response:
            print(f"[REPLY] model reply text: {response}")
            append_history(conversation_history, user_text, response)
            emit_reply(
                response,
                reply_mode=active_reply_mode,
                piper=piper,
                memory=memory,
                runtime_state=runtime_state,
                async_tts=True,
                reply_lane="text_chat",
            )
        else:
            print("[REPLY] suppressed: no generated response")


def handle_live_speech(
    speech: object,
    *,
    config: AssistantConfig,
    ollama: OllamaService,
    piper: PiperService,
    personality_text: str,
    user_context_text: str,
    memory: MemoryService,
    conversation_history: list[tuple[str, str]],
    reply_mode: str,
    default_verbose: bool = False,
    default_symbolic: bool = False,
    style_mode: str = "default",
    anchor_concept: str | None = None,
    behavior_settings: BehaviorSettings | None = None,
    debug_log_path: Path | None = None,
    runtime_state: RuntimeActivityState | None = None,
    perception_sidecar: PerceptionSidecar | None = None,
    async_tts: bool = True,
) -> bool:
    if not getattr(speech, "ok", False):
        print(f"[LISTEN] speech recognition failed: {getattr(speech, 'detail', '')}")
        return True

    print_transcript(speech)
    print(f"[LISTEN] transcript received: {speech.text}")
    print(f"[LISTEN] transcript emitted: {speech.text}")
    if runtime_state is not None:
        runtime_state.set_mic_recording(False)
        runtime_state.set_transcribing(False)
        runtime_state.set_user_speaking(False)
    if speech.raw_text:
        memory.append_note(f"VOICE INPUT RAW: {speech.raw_text}\n")
    if speech.rewrite_log:
        memory.append_note(f"VOICE INPUT REWRITES: {' | '.join(speech.rewrite_log)}\n")
    memory.append_note(f"VOICE INPUT: {speech.text}\n")
    if perception_sidecar is not None:
        perception_sidecar.mark_user_speech(speech.text)

    if is_exit_command(speech.text):
        print("Ending live voice session.")
        return False

    response: str | None = None
    if runtime_state is not None:
        runtime_state.begin_assistant_generating("user_reply")
    try:
        print(f"[REPLY] generation start: lane=user_reply prompt={speech.text!r}")
        response = ask_ollama(
            prompt=speech.text,
            ollama=ollama,
            assistant_name=config.name,
            ollama_model=config.ollama_model,
            personality_text=personality_text,
            primary_user_name=config.primary_user_name,
            user_context_text=user_context_text,
            memory=memory,
            model_override=config.ollama_voice_model,
            timeout_override=config.ollama_fast_timeout_seconds,
            fallback_model=config.ollama_fallback_model,
            fallback_timeout_override=config.ollama_fast_timeout_seconds,
            conversation_history=conversation_history,
            behavior_prompt=speech.text,
            default_verbose=default_verbose,
            default_symbolic=default_symbolic,
            style_mode=style_mode,
            anchor_concept=anchor_concept,
            tts_requested=reply_mode in {"tts", "adaptive"},
            behavior_settings=behavior_settings,
            debug_log_path=debug_log_path,
            visual_context_text=(
                perception_sidecar.visual_context_for_prompt()
                if perception_sidecar is not None
                else None
            ),
            emit_response=False,
        )
    finally:
        if runtime_state is not None:
            runtime_state.end_assistant_generating("user_reply")

    if response:
        print("[REPLY] generated")
        print(f"[REPLY] model reply text: {response}")
        append_history(conversation_history, speech.text, response)
        emit_reply(
            response,
            reply_mode=reply_mode,
            piper=piper,
            memory=memory,
            runtime_state=runtime_state,
            async_tts=async_tts,
            reply_lane="user_reply",
        )
    else:
        print("[REPLY] suppressed: no generated response")
    return True


def run_live_talk_session(
    config: AssistantConfig,
    ollama: OllamaService,
    piper: PiperService,
    stt: WhisperCppSpeechService,
    personality_text: str,
    user_context_text: str,
    memory: MemoryService,
    default_verbose: bool = False,
    default_symbolic: bool = False,
    style_mode: str = "default",
    anchor_concept: str | None = None,
    behavior_settings: BehaviorSettings | None = None,
    debug_log_path: Path | None = None,
    runtime_state: RuntimeActivityState | None = None,
    perception_sidecar: PerceptionSidecar | None = None,
    listen_mode: str = "vad_continuous",
    reply_mode: str = "adaptive",
) -> None:
    conversation_history: list[tuple[str, str]] = []
    active_listen_mode = normalize_listen_mode(listen_mode)
    active_reply_mode = normalize_reply_mode(reply_mode)
    print(
        "\nLive voice session started. "
        f"listen_mode={active_listen_mode}, reply_mode={active_reply_mode}. "
        "Say 'goodbye Caelum' or press Ctrl+C to exit."
    )

    def vad_event(event: str) -> None:
        print(f"[LISTEN] {event}")
        if event.startswith("wake word detected"):
            print(f"[LISTEN] wake word detection: {event}")

    if active_listen_mode == "push_to_talk":
        while True:
            print("\nMicrophone input:")
            try:
                if runtime_state is not None:
                    runtime_state.set_transcribing(False)
                speech = stt.transcribe_push_to_talk(
                    recording_state_callback=lambda active: set_user_speech_state(runtime_state, active),
                    transcribing_state_callback=(
                        runtime_state.set_transcribing if runtime_state is not None else None
                    ),
                    audio_chunk_callback=(
                        perception_sidecar.record_audio_chunk
                        if perception_sidecar is not None
                        else None
                    ),
                )
            except KeyboardInterrupt:
                print("\nEnding live voice session.")
                break

            if not handle_live_speech(
                speech,
                config=config,
                ollama=ollama,
                piper=piper,
                personality_text=personality_text,
                user_context_text=user_context_text,
                memory=memory,
                conversation_history=conversation_history,
                reply_mode=active_reply_mode,
                default_verbose=default_verbose,
                default_symbolic=default_symbolic,
                style_mode=style_mode,
                anchor_concept=anchor_concept,
                behavior_settings=behavior_settings,
                debug_log_path=debug_log_path,
                runtime_state=runtime_state,
                perception_sidecar=perception_sidecar,
            ):
                break
        return

    wake_word = config.raw.get("assistant", {}).get("wake_word", "atlas")
    print("[LISTEN] autonomous microphone monitoring started")
    try:
        for speech in stt.iter_transcribe_vad(
            settings=VadSettings(),
            wake_word=(str(wake_word) if active_listen_mode == "wake_word" else None),
            recording_state_callback=lambda active: set_user_speech_state(runtime_state, active),
            transcribing_state_callback=(
                runtime_state.set_transcribing if runtime_state is not None else None
            ),
            audio_chunk_callback=(
                perception_sidecar.record_audio_chunk
                if perception_sidecar is not None
                else None
            ),
            vad_event_callback=vad_event,
        ):
            if not handle_live_speech(
                speech,
                config=config,
                ollama=ollama,
                piper=piper,
                personality_text=personality_text,
                user_context_text=user_context_text,
                memory=memory,
                conversation_history=conversation_history,
                reply_mode=active_reply_mode,
                default_verbose=default_verbose,
                default_symbolic=default_symbolic,
                style_mode=style_mode,
                anchor_concept=anchor_concept,
                behavior_settings=behavior_settings,
                debug_log_path=debug_log_path,
                runtime_state=runtime_state,
                perception_sidecar=perception_sidecar,
            ):
                break
    except KeyboardInterrupt:
        print("\nEnding live voice session.")
    finally:
        if runtime_state is not None:
            runtime_state.set_mic_recording(False)
            runtime_state.set_user_speaking(False)
            runtime_state.set_transcribing(False)
        print("[LISTEN] autonomous microphone monitoring stopped")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    args = build_parser().parse_args()
    if args.engaging:
        args.style_mode = "engaging"
    args.listen_mode = normalize_listen_mode(args.listen_mode)
    args.reply_mode = normalize_reply_mode(args.reply_mode, args.voice_replies)
    root = Path(__file__).resolve().parents[2]
    config_path = root / "config" / "assistant.yaml"
    memory_path = root / "data" / "assistant_memory.md"
    inbox_path = root / "data" / "inbox.md"
    project_index_path = root / "data" / "project_index.json"
    debug_log_path = root / "data" / "reply_debug.log"
    voice_training_dir = root / "data" / "voice_training"

    config = load_config(config_path)
    behavior_settings = config.behavior_settings
    perception_settings = config.perception_settings
    if args.autonomous_debug:
        perception_settings = replace(
            perception_settings,
            autonomous_debug=True,
            autonomous_relax_weak_speech=True,
        )
    runtime_state = RuntimeActivityState()
    startup_behavior_prompt = args.ask or args.ask_project or ""
    startup_behavior_context = detect_behavior_context(
        prompt=startup_behavior_prompt,
        settings=behavior_settings,
        assistant_name=config.name,
        primary_user_name=config.primary_user_name,
        style_mode=args.style_mode,
        anchor_concept=args.anchor_concept,
        default_verbose=args.verbose,
        default_symbolic=args.symbolic,
        tts_requested=args.speak_response or args.reply_mode in {"tts", "adaptive"},
    )
    personality_path = resolve_path(root, config.personality_path)
    personality_text = load_personality_text(personality_path)
    user_context_text = load_context_bundle(root, config.user_context_paths)
    generated_corrections_path = resolve_path(root, config.whisper_cpp_generated_corrections_path)
    generated_corrections = load_yaml_string_map(generated_corrections_path)
    stt_corrections = {**generated_corrections, **config.whisper_cpp_corrections}

    inventory = InventoryService()
    planner = PlannerService()
    memory = MemoryService(memory_path)
    productivity = ProductivityService(inbox_path)
    project_index = ProjectIndexService(project_index_path)
    voice_training = VoiceTrainingService(voice_training_dir, generated_corrections_path)
    voice = VoiceService()
    vision = VisionService()
    ollama = OllamaService(
        base_url=config.ollama_base_url,
        model=config.ollama_model,
        timeout_seconds=config.ollama_timeout_seconds,
    )
    piper = build_piper_service(config, args.voice_style)
    stt = WhisperCppSpeechService(
        executable_path=config.whisper_cpp_executable_path,
        model_path=config.whisper_cpp_model_path,
        language=config.whisper_cpp_language,
        threads=config.whisper_cpp_threads,
        device_index=config.whisper_cpp_device_index,
        sample_rate=config.whisper_cpp_sample_rate,
        recordings_dir=config.whisper_cpp_recordings_dir,
        keep_recordings=config.whisper_cpp_keep_recordings,
        initial_prompt=config.whisper_cpp_initial_prompt,
        corrections=stt_corrections,
        contextual_confusions=config.whisper_cpp_contextual_confusions,
    )

    print(f"\n{config.name} [{config.mode}]")
    print("\nDevice inventory:")
    for line in inventory.summarize(config.raw):
        print(f"- {line}")

    ollama_status = "online" if ollama.is_available() else "offline"
    print(f"\nOllama status: {ollama_status} ({config.ollama_model} @ {config.ollama_base_url})")
    piper_status = "online" if piper.is_available() else "offline"
    print(f"Piper status: {piper_status} ({config.piper_model_path or 'no model configured'})")
    stt_status = "online" if stt.is_available() else "offline"
    print(f"Speech-to-text status: {stt_status} ({config.whisper_cpp_model_path or 'no model configured'})")
    print(f"Speech corrections loaded: {len(stt_corrections)}")
    active_voice_style = args.voice_style or config.piper_style or "default"
    print(f"Active voice style: {active_voice_style}")
    print(f"Listen mode: {args.listen_mode}")
    print(f"Reply mode: {args.reply_mode}")
    print(f"Runtime style mode: {startup_behavior_context.style_mode}")
    if args.anchor_concept:
        print(f"Anchor concept: {args.anchor_concept}")
    if startup_behavior_context.symbolic:
        print("Behavior mode: symbolic")
    elif startup_behavior_context.verbose:
        print("Behavior mode: verbose")
    elif args.verbose:
        print("Behavior mode: verbose")
    elif startup_behavior_context.style_mode == "engaging":
        print("Behavior mode: engaging")
    else:
        print("Behavior mode: concise")
    print(
        "Perception sidecar: "
        f"vision={perception_settings.enable_vision_input}, "
        f"audio={perception_settings.enable_audio_input}, "
        f"autonomous={perception_settings.enable_autonomous_mode}, "
        f"debug={perception_settings.autonomous_debug}, "
        f"relax_weak_speech={perception_settings.autonomous_relax_weak_speech}, "
        f"global_cooldown={perception_settings.autonomous_global_cooldown_sec}s, "
        f"vision_model={perception_settings.vision_model}"
    )

    print("\nCore capability targets:")
    for item in voice.capabilities() + vision.capabilities():
        print(f"- {item}")

    print("\nSuggested next steps:")
    for step in planner.next_steps(
        config.raw,
        runtime_status={
            "ollama_ready": ollama_status == "online",
            "tts_ready": piper_status == "online",
            "stt_ready": stt_status == "online",
            "project_index_ready": project_index.has_index(),
        },
    ):
        print(f"- {step}")

    if args.force_autonomous_tts is not None:
        test_text = args.force_autonomous_tts.strip() or "I'm here with you."
        print("\n[SPEECH] forced autonomous TTS test: bypassing event logic")
        played = speak_text(
            test_text,
            piper,
            memory,
            runtime_state=runtime_state,
            autonomous=True,
        )
        print(f"[SPEECH] forced autonomous TTS result: {'played' if played else 'failed'}")

    if args.capture_note:
        productivity.capture_note(args.capture_note)
        print(f"\nSaved note to inbox: {inbox_path}")

    if args.capture_task:
        productivity.capture_task(args.capture_task)
        print(f"\nSaved task to inbox: {inbox_path}")

    if args.show_inbox:
        print("\nInbox:")
        safe_print(productivity.read_inbox())

    if args.show_memory:
        print("\nRecent memory:")
        safe_print(memory.read_recent())

    if args.index_projects:
        summary = project_index.build_index(config.project_roots)
        print(
            "\nProject index refreshed: "
            f"{summary.document_count} files indexed into {summary.output_path}"
        )

    if args.search_projects:
        if not project_index.has_index():
            summary = project_index.build_index(config.project_roots)
            print(
                "\nProject index was missing and has been created: "
                f"{summary.document_count} files indexed."
            )
        print("\nProject search results:")
        hits = project_index.search(args.search_projects, limit=5)
        if not hits:
            print("No indexed project files matched that query.")
        else:
            for hit in hits:
                print(f"- score={hit.score} path={hit.path}")
                safe_print(hit.excerpt)
                print("")

    if args.list_audio_devices:
        print("\nInput audio devices:")
        for line in stt.list_input_devices():
            print(f"- {line}")

    if args.record_voice_training:
        phrases = VoiceTrainingService.default_phrases(
            assistant_name=config.name,
            primary_user_name=config.primary_user_name,
        )
        try:
            capture_summary = voice_training.record_samples(
                stt=stt,
                phrases=phrases,
                takes_per_phrase=max(1, args.voice_training_takes),
            )
        except Exception as exc:
            print(f"\nVoice training capture failed: {exc}")
        else:
            print(
                "\nVoice training capture complete: "
                f"{capture_summary.sample_count} samples saved in {capture_summary.samples_dir}"
            )
            print(f"Manifest: {capture_summary.manifest_path}")

    if args.analyze_voice_training:
        try:
            analysis_summary = voice_training.analyze_samples(stt)
        except Exception as exc:
            print(f"\nVoice training analysis failed: {exc}")
        else:
            print(
                "\nVoice training analysis complete: "
                f"{analysis_summary.match_count}/{analysis_summary.sample_count} samples matched exactly"
            )
            print(f"Report: {analysis_summary.report_path}")
            print(f"Generated corrections: {analysis_summary.generated_corrections_path}")
            if analysis_summary.corrections:
                print("Suggested corrections:")
                for raw, expected in analysis_summary.corrections.items():
                    print(f"- {raw} -> {expected}")
            else:
                print("No new corrections were suggested from the current samples.")

    if args.list_voice_styles:
        print("\nConfigured voice styles:")
        if not config.piper_styles:
            print("- No named Piper styles are configured.")
        else:
            for style_name in config.piper_styles:
                print_voice_style_summary(style_name, config.resolve_piper_settings(style_name))

    if args.audition_voice_styles:
        audition_voice_styles(config, memory)

    if args.ask:
        response = ask_ollama(
            prompt=args.ask,
            ollama=ollama,
            assistant_name=config.name,
            ollama_model=config.ollama_model,
            personality_text=personality_text,
            primary_user_name=config.primary_user_name,
            user_context_text=user_context_text,
            memory=memory,
            fallback_model=config.ollama_fallback_model,
            fallback_timeout_override=config.ollama_fast_timeout_seconds,
            behavior_prompt=args.ask,
            default_verbose=args.verbose,
            default_symbolic=args.symbolic,
            style_mode=args.style_mode,
            anchor_concept=args.anchor_concept,
            tts_requested=args.speak_response,
            behavior_settings=behavior_settings,
            debug_log_path=debug_log_path,
        )
        if args.speak_response and response:
            speak_text(response, piper, memory, runtime_state=runtime_state)

    if args.ask_project:
        if not project_index.has_index():
            summary = project_index.build_index(config.project_roots)
            print(
                "\nProject index was missing and has been created: "
                f"{summary.document_count} files indexed."
            )
        project_context = project_index.build_context(args.ask_project, limit=4)
        response = ask_ollama(
            prompt=build_project_prompt(args.ask_project, project_context),
            ollama=ollama,
            assistant_name=config.name,
            ollama_model=config.ollama_model,
            personality_text=personality_text,
            primary_user_name=config.primary_user_name,
            user_context_text=user_context_text,
            memory=memory,
            fallback_model=config.ollama_fallback_model,
            fallback_timeout_override=config.ollama_fast_timeout_seconds,
            memory_prompt=args.ask_project,
            behavior_prompt=args.ask_project,
            default_verbose=args.verbose,
            default_symbolic=args.symbolic,
            style_mode=args.style_mode,
            anchor_concept=args.anchor_concept,
            tts_requested=args.speak_response,
            behavior_settings=behavior_settings,
            debug_log_path=debug_log_path,
        )
        if args.speak_response and response:
            speak_text(response, piper, memory, runtime_state=runtime_state)

    if args.listen or args.talk:
        print(f"\nMicrophone input: listen_mode={args.listen_mode}")
        if args.listen_mode == "push_to_talk":
            speech = stt.transcribe_push_to_talk(
                recording_state_callback=lambda active: set_user_speech_state(runtime_state, active),
                transcribing_state_callback=runtime_state.set_transcribing,
            )
        else:
            wake_word = config.raw.get("assistant", {}).get("wake_word", "atlas")
            speech = next(
                stt.iter_transcribe_vad(
                    settings=VadSettings(),
                    wake_word=(str(wake_word) if args.listen_mode == "wake_word" else None),
                    recording_state_callback=lambda active: set_user_speech_state(runtime_state, active),
                    transcribing_state_callback=runtime_state.set_transcribing,
                    vad_event_callback=lambda event: print(f"[LISTEN] {event}"),
                )
            )

        if args.talk:
            handle_live_speech(
                speech,
                config=config,
                ollama=ollama,
                piper=piper,
                personality_text=personality_text,
                user_context_text=user_context_text,
                memory=memory,
                conversation_history=[],
                reply_mode=args.reply_mode,
                default_verbose=args.verbose,
                default_symbolic=args.symbolic,
                style_mode=args.style_mode,
                anchor_concept=args.anchor_concept,
                behavior_settings=behavior_settings,
                debug_log_path=debug_log_path,
                runtime_state=runtime_state,
                async_tts=False,
            )
        elif speech.ok:
            print_transcript(speech)
            print(f"[LISTEN] transcript emitted: {speech.text}")
        else:
            print(f"[LISTEN] speech recognition failed: {speech.detail}")

    perception_sidecar: PerceptionSidecar | None = None
    if args.chat_live or args.talk_live:
        perception_sidecar = PerceptionSidecar(
            settings=perception_settings,
            ollama=ollama,
            runtime_state=runtime_state,
            primary_user_name=config.primary_user_name,
            speak_callback=lambda text: emit_reply(
                text,
                reply_mode=args.reply_mode,
                piper=piper,
                memory=memory,
                runtime_state=runtime_state,
                autonomous=True,
                async_tts=True,
            ),
        )
        perception_sidecar.start()

    try:
        if args.chat_live:
            run_live_chat_session(
                config=config,
                ollama=ollama,
                piper=piper,
                personality_text=personality_text,
                user_context_text=user_context_text,
                memory=memory,
                speak_response=args.speak_response,
                default_verbose=args.verbose,
                default_symbolic=args.symbolic,
                style_mode=args.style_mode,
                anchor_concept=args.anchor_concept,
                behavior_settings=behavior_settings,
                debug_log_path=debug_log_path,
                runtime_state=runtime_state,
                perception_sidecar=perception_sidecar,
                listen_mode=args.listen_mode,
                reply_mode=args.reply_mode,
            )

        if args.talk_live:
            run_live_talk_session(
                config=config,
                ollama=ollama,
                piper=piper,
                stt=stt,
                personality_text=personality_text,
                user_context_text=user_context_text,
                memory=memory,
                default_verbose=args.verbose,
                default_symbolic=args.symbolic,
                style_mode=args.style_mode,
                anchor_concept=args.anchor_concept,
                behavior_settings=behavior_settings,
                debug_log_path=debug_log_path,
                runtime_state=runtime_state,
                perception_sidecar=perception_sidecar,
                listen_mode=args.listen_mode,
                reply_mode=args.reply_mode,
            )
    finally:
        if perception_sidecar is not None:
            perception_sidecar.stop()

    if args.speak:
        speak_text(args.speak, piper, memory, runtime_state=runtime_state)

    if not args.show_memory:
        memory.append_note("Assistant bootstrapped successfully.")
    print(f"\nMemory initialized at: {memory_path}")


if __name__ == "__main__":
    main()
