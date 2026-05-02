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
downloadable WAV voiceovers with Chatterbox Turbo or the base English
Chatterbox TTS model.

## Features

- Paste a script up to 2,000 characters.
- Switch between Turbo and Base generation.
- Upload or record an optional reference clip for voice cloning.
- Insert Turbo-only paralinguistic tags from UI buttons:
  `[clear throat]`, `[sigh]`, `[shush]`, `[cough]`, `[groan]`, `[sniff]`,
  `[gasp]`, `[chuckle]`, `[laugh]`.
- Insert punctuation-based pauses into the script.
- Slow down or speed up the final WAV with an output speed control.
- Preview generated audio and download the WAV output.

## ZeroGPU

The app is built for Hugging Face ZeroGPU. Select ZeroGPU in the Space hardware
settings. Models are loaded on `cuda` when first used, and generation is wrapped
with `@spaces.GPU(...)` so GPU time is only requested while creating audio.
