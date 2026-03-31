# Offline Project Assistant

This repository is a starter kit for building a private, offline-first AI assistant on your own hardware.

The initial design assumes:

- Windows PC is the main control node
- Raspberry Pi camera is a secondary vision node
- Laptop is an optional sync or remote-control node
- External drives are used for model storage, recordings, backups, and project archives

## What This Starter Does

- Defines a practical local architecture for an assistant similar in spirit to a home productivity AI
- Tracks your devices, storage, and project areas
- Provides a simple planning engine for productivity workflows
- Creates service boundaries for voice, vision, memory, and task orchestration
- Includes a real Ollama integration for offline local LLM chat
- Includes a local Piper text-to-speech integration for offline voice output

## What It Does Not Do Yet

- Capture from your webcam or Pi camera
- Perform speech-to-text or text-to-speech
- Sync files across machines

Those are the next implementation steps after the foundation is in place.

## Suggested Architecture

1. Main brain on this PC
2. Vision edge node on Raspberry Pi
3. Shared storage and backups on your external drives
4. Optional lightweight dashboard or remote console on your laptop

More detail is in [docs/architecture.md](C:\Users\atlas\Documents\AIPROj\docs\architecture.md).

## Quick Start

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item config\assistant.example.yaml config\assistant.yaml
python -m src.hup_local.main
python -m src.hup_local.main --ask "Help me organize my current projects"
python -m src.hup_local.main --speak "System online. Ready to help."
python -m src.hup_local.main --ask "What should I work on next?" --speak-response
```

## Ollama Setup

Install Ollama on the Windows PC, then pull a model:

```powershell
ollama pull llama3.2:3b
ollama serve
```

If Ollama is already installed as a background app, you may only need the `pull` command.

The default config points to:

- Base URL: `http://127.0.0.1:11434`
- Model: `gpt-oss:20b`

You can change both in [assistant.example.yaml](C:\Users\atlas\Documents\AIPROj\config\assistant.example.yaml).

## Piper Setup

Install Piper, download a voice model, and point the config to the local files:

- `services.piper.executable_path`
- `services.piper.model_path`
- `services.piper.config_path`

Then test speech:

```powershell
python -m src.hup_local.main --speak "System online. Ready to help."
```

Generated audio is written to the configured output directory before playback.

## Combined Local Assistant Flow

Once Ollama and Piper are both working, you can run a simple local ask-and-speak loop:

```powershell
python -m src.hup_local.main --ask "What should I focus on today?" --speak-response
```

That sends the prompt to Ollama, prints the reply, and speaks the same reply through Piper.

## Personality

Caelum's working personality is loaded from the file configured at `assistant.personality_path`.

By default this points to:

- `caelum personality.rtf`

You can keep editing that file and the assistant will use the updated personality the next time it runs.

## Next Milestones

1. Connect a local LLM runtime such as Ollama or llama.cpp
2. Add Whisper-based speech-to-text for offline voice input
3. Add Whisper-based speech-to-text so voice input matches the new Piper voice output
4. Add OpenCV capture for the 4K webcam
5. Add a small Pi-side camera publisher for the Raspberry Pi stream
6. Add a project dashboard and task memory layer

## Notes On Privacy

Keep models, recordings, indexes, and backups on your own drives. If you later add ElevenLabs or cloud sync, treat those as optional services outside the offline core.
