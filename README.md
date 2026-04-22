# Caelum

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

- Run a Pi-side camera publisher
- Sync files across machines
- Run as a persistent background assistant service
- Run a dedicated low-power wake-word engine

Those are the next implementation steps after the foundation is in place.

## Suggested Architecture

1. Main brain on this PC
2. Vision edge node on Raspberry Pi
3. Shared storage and backups on your external drives
4. Optional lightweight dashboard or remote console on your laptop

More detail is in [docs/architecture.md](docs/architecture.md).

## Quick Start

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item config\assistant.example.yaml config\assistant.yaml
python -m src.caelum.main
python -m src.caelum.main --ask "Help me organize my current projects"
python -m src.caelum.main --ask "Go deep on this topic" --verbose
python -m src.caelum.main --ask-project "What does this codebase still need?"
python -m src.caelum.main --speak "System online. Ready to help."
python -m src.caelum.main --ask "What should I work on next?" --speak-response
python -m src.caelum.main --index-projects
python -m src.caelum.main --search-projects "ollama timeout"
python -m src.caelum.main --list-audio-devices
python -m src.caelum.main --listen
python -m src.caelum.main --talk
python -m src.caelum.main --chat-live
python -m src.caelum.main --chat-live --speak-response
python -m src.caelum.main --talk-live
python -m src.caelum.main --talk-live --listen-mode vad --reply-mode text
python -m src.caelum.main --talk-live --listen-mode wakeword --reply-mode tts
python -m src.caelum.main --record-voice-training
python -m src.caelum.main --analyze-voice-training
python -m src.caelum.main --capture-task "Wire in webcam later"
python -m src.caelum.main --show-inbox
python -m src.caelum.main --show-memory
```

You can also launch Caelum from PowerShell without changing directories:

```powershell
caelum --talk-live
caelum --ask "Help me plan my next build step"
caelum --verbose --ask "Go deep on this"
caelum --symbolic --ask "Speak symbolically about balance"
caelum --chat-live --speak-response
caelum --talk-live --voice-replies off
caelum --show-memory
caelum --record-voice-training
caelum --analyze-voice-training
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
- Voice Model: `llama3.2:3b`
- Fallback Model: `llama3.2:3b`

You can change both in [assistant.example.yaml](config/assistant.example.yaml).

## Behavior Modes

Caelum now defaults to concise, grounded replies unless you explicitly ask for more.

Runtime switches:

```powershell
python -m src.caelum.main --verbose --ask "Go deep on this topic"
python -m src.caelum.main --symbolic --ask "Speak symbolically about this"
caelum --verbose --chat-live
caelum --symbolic --chat-live
```

Prompt triggers:

- `go deep`
- `--verbose`
- `speak symbolically`
- `enter oracle mode`
- `do not make this about me`
- `do not relate this to me`
- `explain simply`

Behavior defaults:

- concise answers unless depth is requested
- reduced personalization unless it is relevant
- concrete language unless symbolic mode is requested
- stricter obedience to user count and scope constraints
- short clarification questions instead of broad speculative guesses when intent is unclear

The behavior layer is tuned through the top-level `behavior:` block in [config/assistant.example.yaml](config/assistant.example.yaml). The current defaults keep normal replies shorter and more grounded, while `--verbose` and symbolic triggers allow deliberate expansion.

## Piper Setup

Install Piper, download a voice model, and point the config to the local files:

- `services.piper.executable_path`
- `services.piper.model_path`
- `services.piper.config_path`
- `services.piper.style`
- `services.piper.length_scale`
- `services.piper.noise_scale`
- `services.piper.noise_w_scale`
- `services.piper.sentence_silence`

Then test speech:

```powershell
python -m src.caelum.main --speak "System online. Ready to help."
```

Generated audio is written to the configured output directory before playback.

The live config now uses the `en_US-libritts_r-medium` Piper voice with speaker `180`. It also supports named voice styles such as `native`, `calm`, `conversational`, and `deliberate`.

Useful commands:

```powershell
caelum --list-voice-styles
caelum --audition-voice-styles
caelum --voice-style calm --speak "Let's focus on the next step."
caelum --voice-style deliberate --talk-live
```

The current default style is `native`, which uses these `libritts_r` defaults:

- `length_scale: 1.0`
- `noise_scale: 0.333`
- `noise_w_scale: 0.333`
- `sentence_silence: 0.20`

Those values stay close to the selected `libritts_r` voice while keeping a small pause between sentences.

## Combined Local Assistant Flow

Once Ollama and Piper are both working, you can run a simple local ask-and-speak loop:

```powershell
python -m src.caelum.main --ask "What should I focus on today?" --speak-response
```

That sends the prompt to Ollama, prints the reply, and speaks the same reply through Piper.

For faster voice interactions, the talk loop uses the configured voice model rather than the heavier primary model.

## Voice Input

Caelum supports offline speech input using `whisper.cpp`. Live voice mode now defaults to autonomous VAD monitoring, so `--talk-live` listens continuously and sends completed speech segments directly into the assistant loop without waiting for Enter.

Useful commands:

```powershell
python -m src.caelum.main --list-audio-devices
python -m src.caelum.main --listen
python -m src.caelum.main --talk
python -m src.caelum.main --chat-live
python -m src.caelum.main --talk-live
python -m src.caelum.main --talk-live --listen-mode push
python -m src.caelum.main --talk-live --listen-mode wakeword
python -m src.caelum.main --talk-live --listen-mode vad
python -m src.caelum.main --talk-live --reply-mode none
python -m src.caelum.main --talk-live --reply-mode text
python -m src.caelum.main --talk-live --reply-mode tts
python -m src.caelum.main --talk-live --reply-mode adaptive
python -m src.caelum.main --talk-live --voice-replies off
```

`--listen` records one microphone turn and prints the transcript.

`--talk` records one microphone turn, sends it to Ollama, prints the reply, and speaks the reply through Piper.

`--chat-live` keeps an ongoing text conversation open until you type `/bye`.

`--chat-live --speak-response` keeps the typed conversation open and speaks each assistant reply through Piper.

`--talk-live` keeps an ongoing voice conversation open until you say `goodbye Caelum`, `exit`, or stop the program.

Listen modes:

- `push` / `push_to_talk`: manual Enter-to-record behavior
- `wakeword` / `wake_word`: continuous VAD capture, only emitting transcripts that include the configured wake word
- `vad` / `vad_continuous`: continuous VAD capture, emitting every accepted speech segment

Reply modes:

- `none`: generate the assistant reply and store it, but do not print or speak it
- `text`: print the assistant reply only
- `tts`: speak the assistant reply through Piper
- `adaptive`: print the reply and queue optional Piper speech when runtime arbitration allows it

`--voice-replies on|off` is a compatibility alias for quickly mapping voice output to `tts` or `text`.

The current default `whisper.cpp` runtime and model paths are configured in:

- `config/assistant.yaml`

The current live config uses:

- `tools/whisper.cpp/Release/whisper-cli.exe`
- `data/whisper.cpp/ggml-base.en.bin`

Caelum records microphone audio to a temporary WAV, passes it to `whisper-cli`, and uses the transcript for the assistant reply. In live VAD and wake-word modes, microphone start/stop, VAD start/end, wake-word detection, transcript emission, reply generation, and reply output decisions are logged to the console.

The live config also supports `whisper_cpp.initial_prompt` and `whisper_cpp.corrections`, which are useful for assistant-name recovery and other likely transcription fixes. The current config biases recognition toward `Caelum`, `Joseph`, and `Shy`, and rewrites common assistant-name mishears such as `Caleb` and `Kayla` back to `Caelum`.

It also supports `whisper_cpp.generated_corrections_path`, which lets Caelum load extra corrections generated from your own recorded voice samples.

For ambiguous domain words, the live config also supports `whisper_cpp.contextual_confusions`. These rules are intentionally narrow: they score only a small token window around an ambiguous word, require a minimum score, require a winning margin, and log each contextual rewrite so you can audit what changed.

## Perception Sidecar

Live sessions can now start an additive perception sidecar. It does not replace the existing STT, TTS, or chat loop.

The sidecar includes:

- `WebcamCaptureManager`: threaded OpenCV webcam capture near 12 FPS
- `VisionContextManager`: periodic Ollama vision state inference using `llava` by default
- `AudioStateMonitor`: lightweight state and RMS change from the existing push-to-talk buffer
- `EventEngine`: parametric triggers over normalized audio, vision, and engagement signals
- `AutonomousSpeechScheduler`: model-generated short speech gated by user speech, transcription, assistant activity, confidence, and cooldown arbitration

The top-level `perception:` block in `config/assistant.yaml` controls:

- `ENABLE_VISION_INPUT`
- `ENABLE_AUDIO_INPUT`
- `ENABLE_AUTONOMOUS_MODE`
- `FRAME_INTERVAL_SEC`
- `VISION_INTERVAL_SEC`
- `AUTONOMOUS_COOLDOWN_SEC`
- `IDLE_TIMEOUT_SEC`
- `CAMERA_INDEX`
- `VISION_MODEL`
- `AUDIO_CHANGE_RMS_DELTA`
- `ENGAGEMENT_WINDOW`
- `LOW_ENGAGEMENT_THRESHOLD`
- `HIGH_ENGAGEMENT_THRESHOLD`
- `AUTONOMOUS_SPEECH_MODEL`

Run a live session to use it:

```powershell
python -m src.caelum.main --talk-live
python -m src.caelum.main --chat-live --speak-response
```

Install the webcam dependency and pull a vision model first:

```powershell
pip install -r requirements.txt
ollama pull llava
```

Useful logs look like:

- `[VISION] person sitting at desk engagement=thinking mood=focused`
- `[EVENT] likely_looking_at_camera = true`
- `[EVENT] engagement = steady (0.42)`
- `[SPEECH] blocked: mic active`
- `[SPEECH] fired: The room changed, and so did your attention.`

If the webcam, OpenCV, audio state, or vision model is unavailable, that layer disables itself and the live STT/TTS path continues.

Prompt injection now uses a compact structured block instead of a loose sentence:

```text
[PERCEPTION CONTEXT]
User presence: true
User speaking: false
User silent: true
Looking at camera: true
Engagement: steady (0.42)
Recent activity: sitting still
Visual summary: A person sits at a desk facing the camera.
Audio change: false
Audio RMS: 0.012
```

## Voice Training

Caelum can record your voice saying important names and phrases, then analyze the recordings to build a correction map from what Whisper hears to what you actually meant.

Useful commands:

```powershell
python -m src.caelum.main --record-voice-training
python -m src.caelum.main --analyze-voice-training
caelum --record-voice-training
caelum --analyze-voice-training
```

The guided recorder captures a small built-in phrase set around:

- `Caelum`
- `Hey Caelum`
- `Caelum help me`
- `goodbye Caelum`
- `Joseph`
- `Shy`
- `Joseph and Shy`

By default it records three takes of each phrase. You can change that with:

```powershell
caelum --record-voice-training --voice-training-takes 5
```

Recorded samples and analysis artifacts are stored in:

- `data/voice_training/samples`
- `data/voice_training/manifest.json`
- `data/voice_training/analysis_report.json`
- `data/voice_training/generated_corrections.yaml`

After you run `--analyze-voice-training`, future Caelum runs automatically load the generated corrections file.

## Project Index

Caelum can build a lightweight local index of your project files and use it to answer questions with local context.

Useful commands:

```powershell
python -m src.caelum.main --index-projects
python -m src.caelum.main --search-projects "voice input"
python -m src.caelum.main --ask-project "How is speech input currently implemented?"
```

The current live config scopes project roots to the Caelum workspace so indexing stays fast and focused.

## Productivity Capture

Caelum includes a simple local inbox for notes and tasks:

```powershell
python -m src.caelum.main --capture-note "Remember to test the webcam later"
python -m src.caelum.main --capture-task "Tune wake word after speech-to-text is stable"
python -m src.caelum.main --show-inbox
```

Caelum also keeps a plain-text memory log you can inspect directly:

```powershell
python -m src.caelum.main --show-memory
caelum --show-memory
```

## Personality

Caelum's working personality is loaded from the file configured at `assistant.personality_path`.

By default this points to:

- `caelum personality.rtf`

You can keep editing that file and the assistant will use the updated personality the next time it runs.

Caelum can also load a persistent user knowledge note from `assistant.user_context_path`.

The live config now points this at:

- `JosephandShy.rtf`

The live config also sets `assistant.primary_user_name` to `Joseph`, so Caelum treats Joseph as the main user while still using the note for shared background about Joseph and Shy.

## Core Boundaries

Caelum also has built-in operating boundaries in the core system prompt. These are hardwired in code rather than delegated to the personality note.

- No peer-agent initiation
- No self-modification requests
- Ambiguity escalates only to Joseph
- No orchestration by default
- Non-action over speculative action

In practice, this means Caelum should stay local, avoid recruiting other agents or operators, avoid suggesting changes to her own core behavior unless Joseph explicitly asks, and prefer asking, pausing, or stating uncertainty over taking speculative initiative.

## Next Milestones

1. Validate the live headset voice loop end to end
2. Expand project indexing into richer retrieval and long-term memory
3. Add a persistent desktop or tray mode for background use
4. Tune perception thresholds against the 4K webcam
5. Add a small Pi-side camera publisher for the Raspberry Pi stream
6. Add a project dashboard and deeper task workflow layer

## Notes On Privacy

Keep models, recordings, indexes, and backups on your own drives. If you later add ElevenLabs or cloud sync, treat those as optional services outside the offline core.
