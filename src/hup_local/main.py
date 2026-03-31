from __future__ import annotations

from pathlib import Path
import argparse
import sys

from .config import load_config
from .personality import load_personality_text
from .services.inventory import InventoryService
from .services.memory import MemoryService
from .services.ollama import OllamaService
from .services.piper import PiperService
from .services.planner import PlannerService
from .services.vision import VisionService
from .services.voice import VoiceService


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


def safe_print(text: str) -> None:
    cleaned = text.translate(WINDOWS_PRINT_REPLACEMENTS)
    cleaned = cleaned.encode("cp1252", errors="replace").decode("cp1252")
    print(cleaned)


def build_system_prompt(
    assistant_name: str,
    ollama_model: str,
    personality_text: str,
) -> str:
    sections = [
        (
            f"You are {assistant_name}, the user's private local AI assistant in the Caelum project. "
            f"You run locally on the user's hardware through Ollama using the configured model '{ollama_model}'."
        ),
        (
            "Identity rules: never claim to be ChatGPT, GPT-4, Claude, Gemini, OpenAI, Anthropic, or any hosted "
            f"cloud assistant. If asked who you are, say you are {assistant_name}, a local offline-first assistant. "
            f"If asked what model powers you, say you are powered by the local Ollama model '{ollama_model}'."
        ),
        (
            "Behavior rules: be truthful, grounded, and useful. Help organize work, break goals into steps, and keep "
            "responses practical, concise, and specific. Do not use placeholders like 'insert specific task or "
            "milestone'. Do not mention a knowledge cutoff unless the user asks directly. Do not reinforce delusion "
            "or harmful thinking."
        ),
    ]

    if personality_text:
        sections.append(
            "Active personality note for Caelum:\n"
            f"{personality_text}"
        )

    return "\n\n".join(sections)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Offline assistant starter")
    parser.add_argument("--ask", help="Send a prompt to the configured Ollama model")
    parser.add_argument("--speak", help="Speak text through Piper")
    parser.add_argument(
        "--speak-response",
        action="store_true",
        help="Speak the Ollama response through Piper after --ask",
    )
    return parser


def speak_text(text: str, piper: PiperService, memory: MemoryService) -> None:
    print("\nSpeech output:")
    result = piper.speak(text)
    if result.ok and result.output_path is not None:
        playback = piper.play(result.output_path)
        if playback.ok:
            print(f"Spoke successfully via {result.output_path}")
            memory.append_note(f"SPOKE: {text}\nAUDIO: {result.output_path}\n")
        else:
            print(f"Audio generated at {result.output_path}, but playback failed: {playback.detail}")
    else:
        print(f"Piper request failed: {result.detail}")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    args = build_parser().parse_args()
    root = Path(__file__).resolve().parents[2]
    config_path = root / "config" / "assistant.yaml"
    memory_path = root / "data" / "assistant_memory.md"

    config = load_config(config_path)
    personality_path = Path(config.personality_path)
    if not personality_path.is_absolute():
        personality_path = root / personality_path
    personality_text = load_personality_text(personality_path)

    inventory = InventoryService()
    planner = PlannerService()
    memory = MemoryService(memory_path)
    voice = VoiceService()
    vision = VisionService()
    ollama = OllamaService(
        base_url=config.ollama_base_url,
        model=config.ollama_model,
        timeout_seconds=config.ollama_timeout_seconds,
    )
    piper = PiperService(
        executable_path=config.piper_executable_path,
        model_path=config.piper_model_path,
        config_path=config.piper_config_path,
        output_dir=config.piper_output_dir,
    )

    print(f"\n{config.name} [{config.mode}]")
    print("\nDevice inventory:")
    for line in inventory.summarize(config.raw):
        print(f"- {line}")

    ollama_status = "online" if ollama.is_available() else "offline"
    print(f"\nOllama status: {ollama_status} ({config.ollama_model} @ {config.ollama_base_url})")
    piper_status = "online" if piper.is_available() else "offline"
    print(f"Piper status: {piper_status} ({config.piper_model_path or 'no model configured'})")

    print("\nCore capability targets:")
    for item in voice.capabilities() + vision.capabilities():
        print(f"- {item}")

    print("\nSuggested next steps:")
    for step in planner.next_steps(config.raw):
        print(f"- {step}")

    if args.ask:
        print("\nAssistant response:")
        result = ollama.generate(
            prompt=args.ask,
            system_prompt=build_system_prompt(
                assistant_name=config.name,
                ollama_model=config.ollama_model,
                personality_text=personality_text,
            ),
        )
        if result.ok:
            safe_print(result.content)
            memory.append_note(f"USER: {args.ask}\nASSISTANT: {result.content}\n")
            if args.speak_response:
                speak_text(result.content, piper, memory)
        else:
            print(f"Ollama request failed: {result.detail}")

    if args.speak:
        speak_text(args.speak, piper, memory)

    memory.append_note("Assistant bootstrapped successfully.")
    print(f"\nMemory initialized at: {memory_path}")


if __name__ == "__main__":
    main()
