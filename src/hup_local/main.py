from __future__ import annotations

from pathlib import Path
import argparse

from .config import load_config
from .services.inventory import InventoryService
from .services.memory import MemoryService
from .services.ollama import OllamaService
from .services.piper import PiperService
from .services.planner import PlannerService
from .services.vision import VisionService
from .services.voice import VoiceService


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Offline assistant starter")
    parser.add_argument("--ask", help="Send a prompt to the configured Ollama model")
    parser.add_argument("--speak", help="Speak text through Piper")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    root = Path(__file__).resolve().parents[2]
    config_path = root / "config" / "assistant.yaml"
    memory_path = root / "data" / "assistant_memory.md"

    config = load_config(config_path)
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
            system_prompt=(
                "You are a private local project assistant. Help organize work, break goals into steps, "
                "and keep responses practical and concise."
            ),
        )
        if result.ok:
            print(result.content)
            memory.append_note(f"USER: {args.ask}\nASSISTANT: {result.content}\n")
        else:
            print(f"Ollama request failed: {result.detail}")

    if args.speak:
        print("\nSpeech output:")
        result = piper.speak(args.speak)
        if result.ok and result.output_path is not None:
            playback = piper.play(result.output_path)
            if playback.ok:
                print(f"Spoke successfully via {result.output_path}")
                memory.append_note(f"SPOKE: {args.speak}\nAUDIO: {result.output_path}\n")
            else:
                print(f"Audio generated at {result.output_path}, but playback failed: {playback.detail}")
        else:
            print(f"Piper request failed: {result.detail}")

    memory.append_note("Assistant bootstrapped successfully.")
    print(f"\nMemory initialized at: {memory_path}")


if __name__ == "__main__":
    main()
