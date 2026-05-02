import os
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


MAX_CHARS = 2000
PARALINGUISTIC_TAGS = [
    "[laugh]",
    "[chuckle]",
    "[sigh]",
    "[gasp]",
    "[cough]",
]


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
MODEL = ChatterboxTTS.from_pretrained(device=DEVICE)


def _estimate_gpu_duration(script: str, reference_audio: Optional[str]) -> int:
    del reference_audio
    chars = len(script or "")
    return min(180, max(60, 30 + chars // 18))


def _validate_script(script: str) -> str:
    script = (script or "").strip()
    if not script:
        raise gr.Error("Paste a script before generating a voiceover.")
    if len(script) > MAX_CHARS:
        raise gr.Error(f"Keep scripts to {MAX_CHARS} characters or fewer.")
    return script


def _save_wav(wav: torch.Tensor) -> str:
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
    ta.save(output.name, wav, MODEL.sr)
    return output.name


@spaces.GPU(duration=_estimate_gpu_duration)
def generate_voiceover(
    script: str,
    reference_audio: Optional[str],
) -> Tuple[str, str]:
    script = _validate_script(script)
    generation_args = {}
    if reference_audio:
        generation_args["audio_prompt_path"] = reference_audio

    try:
        with torch.inference_mode():
            wav = MODEL.generate(script, **generation_args)
    except TypeError as exc:
        if not reference_audio:
            raise gr.Error(
                "This Chatterbox build requires a reference voice clip. "
                "Upload a short WAV, MP3, FLAC, M4A, or OGG file and try again."
            ) from exc
        raise gr.Error(f"Generation failed: {exc}") from exc
    except Exception as exc:
        raise gr.Error(f"Generation failed: {exc}") from exc

    output_path = _save_wav(wav)
    return output_path, output_path


def append_tag(script: str, tag: str) -> Tuple[str, str]:
    script = (script or "").rstrip()
    separator = " " if script else ""
    updated_script = f"{script}{separator}{tag} "
    return updated_script, character_count(updated_script)


def character_count(script: str) -> str:
    count = len(script or "")
    status = "OK" if count <= MAX_CHARS else "Too long"
    return f"{count}/{MAX_CHARS} characters - {status}"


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
        Create short-form voiceovers from reel scripts. Add expressive tags inline, upload an optional voice reference, then generate a WAV.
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

            with gr.Group(elem_classes=["tag-row"]):
                gr.Markdown("Paralinguistic tags")
                with gr.Row():
                    tag_buttons = [gr.Button(tag, size="sm") for tag in PARALINGUISTIC_TAGS]

        with gr.Column(scale=5):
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
    for tag_button, tag in zip(tag_buttons, PARALINGUISTIC_TAGS):
        tag_button.click(
            fn=lambda current_script, selected_tag=tag: append_tag(current_script, selected_tag),
            inputs=script_input,
            outputs=[script_input, count_output],
        )

    generate_button.click(
        fn=generate_voiceover,
        inputs=[script_input, reference_audio],
        outputs=[output_audio, download_file],
        show_progress="full",
    )


if __name__ == "__main__":
    demo.queue(max_size=20, default_concurrency_limit=1).launch(
        css=CSS,
        share=_env_flag("GRADIO_SHARE", default=False),
    )
