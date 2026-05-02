import os
import re
import subprocess
import tempfile
from typing import Optional, Tuple

try:
    import spaces
except ImportError:
    class _LocalSpaces:
        @staticmethod
        def GPU(*args, **kwargs):
            if args and callable(args[0]) and len(args) == 1 and not kwargs:
                return args[0]

            def decorator(fn):
                return fn

            return decorator

    spaces = _LocalSpaces()

import gradio as gr
import torch
import torchaudio as ta
from chatterbox.tts import ChatterboxTTS
from chatterbox.tts_turbo import ChatterboxTurboTTS


MAX_CHARS = 2000
MODEL_TURBO = "Turbo"
MODEL_BASE = "Base"
MODEL_CHOICES = [MODEL_TURBO, MODEL_BASE]
PARALINGUISTIC_TAGS = [
    "[clear throat]",
    "[sigh]",
    "[shush]",
    "[cough]",
    "[groan]",
    "[sniff]",
    "[gasp]",
    "[chuckle]",
    "[laugh]",
]
PARALINGUISTIC_TAG_PATTERN = re.compile(r"\[[^\[\]]+\]")
PARALINGUISTIC_TAG_SET = set(PARALINGUISTIC_TAGS)
PAUSE_MARKS = [
    ("Short pause", ", "),
    ("Medium pause", ". "),
    ("Long pause", "... "),
    ("Line break", "\n"),
]
MODEL_LOADERS = {
    MODEL_TURBO: ChatterboxTurboTTS,
    MODEL_BASE: ChatterboxTTS,
}
MODEL_CACHE = {}


def _running_on_hf_space() -> bool:
    return bool(os.getenv("SPACE_ID") or os.getenv("SPACE_AUTHOR_NAME"))


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _resolve_device() -> str:
    override = os.getenv("CHATTERBOX_DEVICE")
    if override:
        return override
    if _running_on_hf_space():
        return "cuda"
    return "cuda" if torch.cuda.is_available() else "cpu"


DEVICE = _resolve_device()


def _estimate_gpu_duration(
    script: str,
    model_variant: str,
    reference_audio: Optional[str],
    speed: float,
) -> int:
    del reference_audio, speed
    chars = len(script or "")
    if model_variant == MODEL_BASE:
        return min(240, max(90, 45 + chars // 14))
    return min(180, max(60, 30 + chars // 18))


def _get_model(model_variant: str):
    model_variant = model_variant or MODEL_TURBO
    if model_variant not in MODEL_LOADERS:
        raise gr.Error("Choose either Turbo or Base before generating.")
    if model_variant not in MODEL_CACHE:
        MODEL_CACHE[model_variant] = MODEL_LOADERS[model_variant].from_pretrained(
            device=DEVICE,
        )
    return MODEL_CACHE[model_variant]


def _validate_script(script: str, model_variant: str) -> str:
    script = (script or "").strip()
    if not script:
        raise gr.Error("Paste a script before generating a voiceover.")
    if len(script) > MAX_CHARS:
        raise gr.Error(f"Keep scripts to {MAX_CHARS} characters or fewer.")
    tags = PARALINGUISTIC_TAG_PATTERN.findall(script)
    if model_variant == MODEL_BASE and tags:
        raise gr.Error(
            "Paralinguistic tags only work with Turbo. Switch to Turbo or remove the tags."
        )
    unsupported_tags = sorted(set(tags) - PARALINGUISTIC_TAG_SET)
    if unsupported_tags:
        raise gr.Error(
            "Unsupported tag: "
            f"{', '.join(unsupported_tags)}. Use only {', '.join(PARALINGUISTIC_TAGS)}."
        )
    return script


def _save_wav(wav: torch.Tensor, sample_rate: int) -> str:
    if not isinstance(wav, torch.Tensor):
        wav = torch.as_tensor(wav)
    wav = wav.detach().cpu().float()
    if wav.ndim == 1:
        wav = wav.unsqueeze(0)

    output = tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".wav",
        prefix="chatterbox_voiceover_",
    )
    output.close()
    ta.save(output.name, wav, sample_rate)
    return output.name


def _adjust_speed(audio_path: str, speed: float) -> str:
    if abs(speed - 1.0) < 0.01:
        return audio_path

    output = tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".wav",
        prefix="chatterbox_voiceover_speed_",
    )
    output.close()
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            audio_path,
            "-filter:a",
            f"atempo={speed:.2f}",
            output.name,
        ],
        check=True,
        capture_output=True,
    )
    return output.name


@spaces.GPU(duration=_estimate_gpu_duration)
def generate_voiceover(
    script: str,
    model_variant: str,
    reference_audio: Optional[str],
    speed: float,
) -> Tuple[str, str]:
    script = _validate_script(script, model_variant)
    generation_args = {}
    if reference_audio:
        generation_args["audio_prompt_path"] = reference_audio

    try:
        with torch.inference_mode():
            model = _get_model(model_variant)
            wav = model.generate(script, **generation_args)
    except TypeError as exc:
        if not reference_audio:
            raise gr.Error(
                "This Chatterbox model requires a reference voice clip. "
                "Upload a short WAV, MP3, FLAC, M4A, or OGG file and try again."
            ) from exc
        raise gr.Error(f"Generation failed: {exc}") from exc
    except Exception as exc:
        raise gr.Error(f"Generation failed: {exc}") from exc

    output_path = _save_wav(wav, model.sr)
    try:
        output_path = _adjust_speed(output_path, speed)
    except subprocess.CalledProcessError as exc:
        raise gr.Error(f"Speed adjustment failed: {exc.stderr.decode('utf-8')}") from exc
    return output_path, output_path


def append_tag(script: str, tag: str) -> Tuple[str, str]:
    script = (script or "").rstrip()
    separator = " " if script else ""
    updated_script = f"{script}{separator}{tag} "
    return updated_script, character_count(updated_script)


def append_pause(script: str, pause_mark: str) -> Tuple[str, str]:
    script = script or ""
    updated_script = f"{script.rstrip()}{pause_mark}"
    return updated_script, character_count(updated_script)


def character_count(script: str) -> str:
    count = len(script or "")
    status = "OK" if count <= MAX_CHARS else "Too long"
    return f"{count}/{MAX_CHARS} characters - {status}"


def update_model_ui(model_variant: str):
    if model_variant == MODEL_BASE:
        return (
            gr.update(visible=False),
            "Base selected. Paralinguistic tags are disabled because only Turbo supports them.",
        )
    return (
        gr.update(visible=True),
        "Turbo selected. Paralinguistic tags are available.",
    )


CSS = """
.tag-row button {
  min-width: 6rem;
}
.voiceover-output audio {
  width: 100%;
}
"""


with gr.Blocks(title="Chatterbox Voiceovers") as demo:
    gr.Markdown(
        """
        # Chatterbox Voiceovers
        Create short-form voiceovers from reel scripts. Choose Turbo for supported expressive tags or Base for standard Chatterbox TTS.
        """
    )

    with gr.Row():
        with gr.Column(scale=7):
            script_input = gr.Textbox(
                label="Script",
                placeholder=(
                    "Paste your reel script here. Example: "
                    "This one mistake is costing creators hours every week [chuckle]."
                ),
                lines=12,
                max_lines=18,
            )
            count_output = gr.Markdown(character_count(""))

            with gr.Group(elem_classes=["tag-row"]) as tag_group:
                gr.Markdown("Paralinguistic tags")
                with gr.Row():
                    tag_buttons = [gr.Button(tag, size="sm") for tag in PARALINGUISTIC_TAGS]

            with gr.Group(elem_classes=["tag-row"]):
                gr.Markdown("Pause helpers")
                with gr.Row():
                    pause_buttons = [
                        gr.Button(label, size="sm")
                        for label, _pause_mark in PAUSE_MARKS
                    ]

        with gr.Column(scale=5):
            model_choice = gr.Radio(
                choices=MODEL_CHOICES,
                value=MODEL_TURBO,
                label="Model",
            )
            model_note = gr.Markdown("Turbo selected. Paralinguistic tags are available.")
            speed_slider = gr.Slider(
                minimum=0.75,
                maximum=1.10,
                value=1.0,
                step=0.05,
                label="Output speed",
            )
            reference_audio = gr.Audio(
                label="Optional voice reference",
                sources=["upload", "microphone"],
                type="filepath",
            )
            generate_button = gr.Button("Generate voiceover", variant="primary")

            output_audio = gr.Audio(
                label="Generated voiceover",
                type="filepath",
                elem_classes=["voiceover-output"],
            )
            download_file = gr.File(label="Download WAV")

    gr.Examples(
        examples=[
            [
                "Stop scrolling [chuckle]. If your reels sound flat, try writing like you speak, then cut every sentence in half."
            ],
            [
                "I thought this would take all afternoon [sigh], but the whole edit was done before my coffee got cold."
            ],
            [
                "Here is the simple three-part hook that keeps people watching [chuckle]. Problem, surprise, payoff."
            ],
        ],
        inputs=[script_input],
    )

    script_input.change(character_count, inputs=script_input, outputs=count_output)
    model_choice.change(
        update_model_ui,
        inputs=model_choice,
        outputs=[tag_group, model_note],
    )
    for tag_button, tag in zip(tag_buttons, PARALINGUISTIC_TAGS):
        tag_button.click(
            fn=lambda current_script, selected_tag=tag: append_tag(current_script, selected_tag),
            inputs=script_input,
            outputs=[script_input, count_output],
        )
    for pause_button, (_label, pause_mark) in zip(pause_buttons, PAUSE_MARKS):
        pause_button.click(
            fn=lambda current_script, selected_pause=pause_mark: append_pause(
                current_script,
                selected_pause,
            ),
            inputs=script_input,
            outputs=[script_input, count_output],
        )

    generate_button.click(
        fn=generate_voiceover,
        inputs=[script_input, model_choice, reference_audio, speed_slider],
        outputs=[output_audio, download_file],
        show_progress="full",
    )


if __name__ == "__main__":
    demo.queue(max_size=20, default_concurrency_limit=1).launch(
        css=CSS,
        share=_env_flag("GRADIO_SHARE", default=False),
    )
