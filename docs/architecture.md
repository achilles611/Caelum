# Architecture

## Device Roles

### Main PC

This is the primary host for the assistant.

- Runs orchestration, memory, planning, and local model inference
- Connects to speakers and microphone
- Connects to your 4K webcam
- Stores active project context

### Raspberry Pi

This is the camera edge node.

- Captures video from the Pi camera
- Performs lightweight local preprocessing if needed
- Sends snapshots or low-rate streams to the main PC over your local network

### Laptop

This is the portable companion node.

- Lets you review tasks, notes, and alerts
- Can become a remote control surface later
- Does not need to host the main models

### External Drives

- Drive 1: large models, embeddings, searchable project memory
- Drive 2: backups, recordings, exports, and snapshots

## Software Layers

1. Interface layer
   - Voice input
   - Voice output
   - Optional local dashboard
2. Intelligence layer
   - Local LLM
   - Project planner
   - Retrieval and memory
3. Perception layer
   - Webcam capture
   - Pi camera capture
   - Vision event pipeline
4. System layer
   - Storage management
   - Device registry
   - Task scheduling

## Recommended Stack

- LLM: Ollama on the Windows PC
- STT: faster-whisper or whisper.cpp
- TTS: Piper
- Vision: OpenCV on the PC, lightweight camera publisher on the Pi
- Memory: SQLite plus local markdown notes
- Search: local embeddings later, after the base system works

## Voice Direction

Keep voice optional and modular:

- Offline-first path: Whisper plus Piper
- Optional premium path later: ElevenLabs for higher quality speech output

That lets the assistant stay usable without internet while still leaving room for a better voice experience later.

### Current Choice

The current repository is set up for Piper as the local text-to-speech engine. Piper should run on the main PC, write audio locally, and play responses through the PC speakers.

## Why This Layout

It keeps the heavy inference on your strongest machine while allowing the Pi to act as a sensor. That makes the system practical, private, and easier to maintain.
