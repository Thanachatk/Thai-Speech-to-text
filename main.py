from pathlib import Path

import soundfile as sf
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline


SAMPLE_RATE = 16_000
DURATION_SECONDS = 5
AUDIO_PATH = Path("audio.wav")
MODEL_ID = "typhoon-ai/typhoon-whisper-turbo"


def record_audio(sample_rate: int, duration: int) -> Path:
    try:
        import sounddevice as sd

        device = sd.default.device[0]
        info = sd.query_devices(device, "input")
        print(f"Microphone: {info['name']}")
        print(f"Input channels: {info['max_input_channels']}")

        if info["max_input_channels"] < 1:
            raise RuntimeError("No microphone input available")

        print(f"Recording for {duration} seconds...")
        audio = sd.rec(
            int(duration * sample_rate),
            samplerate=sample_rate,
            channels=1,
            dtype="float32",
        )
        sd.wait()
    except Exception as error:
        raise RuntimeError(
            "Could not access the default microphone. Check the microphone and "
            "system audio service."
        ) from error

    sf.write(AUDIO_PATH, audio, sample_rate)
    print(f"Saved recording to {AUDIO_PATH}")
    return AUDIO_PATH


def model_speech_to_text(audio_path: Path) -> dict:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch_dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        MODEL_ID,
        torch_dtype=torch_dtype,
        low_cpu_mem_usage=True,
        use_safetensors=True,
    )
    model.to(device)

    processor = AutoProcessor.from_pretrained(MODEL_ID)
    transcriber = pipeline(
        "automatic-speech-recognition",
        model=model,
        tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor,
        # Thai language prompting adds 3 decoder tokens. Whisper supports at
        # most 448 total decoder tokens, so leave room for that prompt.
        max_new_tokens=445,
        chunk_length_s=30,
        batch_size=16 if torch.cuda.is_available() else 1,
        return_timestamps=True,
        torch_dtype=torch_dtype,
        device=device,
    )
    return transcriber(str(audio_path), generate_kwargs={"language": "thai"})


def main() -> None:
    print("Start")
    audio_path = record_audio(SAMPLE_RATE, DURATION_SECONDS)
    print("Loading speech-recognition model...")
    result = model_speech_to_text(audio_path)
    print("Transcript:")
    print(result["text"])


if __name__ == "__main__":
    main()
