---
title: Chatterbox Voiceovers
emoji: 📊
colorFrom: pink
colorTo: purple
sdk: gradio
sdk_version: 6.8.0
app_file: app.py
pinned: false
license: mit
short_description: Reel script to voiceover model
---

# Chatterbox Voiceovers

This Space serves a Gradio app for turning short Instagram Reel scripts into
downloadable WAV voiceovers with Chatterbox Turbo.

## Features

- Paste a script up to 2,000 characters.
- Upload or record an optional reference clip for voice cloning.
- Insert paralinguistic tags from UI buttons:
  `[clear throat]`, `[sigh]`, `[shush]`, `[cough]`, `[groan]`, `[sniff]`,
  `[gasp]`, `[chuckle]`, `[laugh]`.
- Insert punctuation-based pauses into the script.
- Automatically pronounce `zapply` as `zap-lee`, case-insensitively.
- Preview generated audio and download the WAV output.

## ZeroGPU

The app is built for Hugging Face ZeroGPU. Select ZeroGPU in the Space hardware
settings. The model is loaded on `cuda` at module startup, and generation is
wrapped with `@spaces.GPU(...)` so GPU time is only requested while creating
audio.
