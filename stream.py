"""Local 16 kHz WAV replay. Prints metrics only."""
import argparse
import json
import time
import wave
from pathlib import Path

import numpy as np
import sherpa_onnx as so

from bench import aggregate, score


def recognizer(model, folder):
    options = dict(num_threads=3, enable_endpoint_detection=True)
    tokens = str(folder / "tokens.txt")
    encoder = str(folder / "encoder.int8.onnx")
    decoder = str(folder / "decoder.onnx")
    if model == "ctc":
        return so.OnlineRecognizer.from_zipformer2_ctc(
            tokens, str(folder / "model.int8.onnx"), **options)
    if model == "para":
        return so.OnlineRecognizer.from_paraformer(tokens, encoder, str(folder / "decoder.int8.onnx"), **options)
    return so.OnlineRecognizer.from_transducer(
        tokens, encoder, decoder, str(folder / "joiner.int8.onnx"), **options)


def replay(engine, audio):
    stream = engine.create_stream()
    parts = []
    while True:
        chunk = audio.readframes(1600)
        if chunk:
            stream.accept_waveform(16000, np.frombuffer(chunk, dtype="<i2").astype("float32") / 32768)
        else:
            stream.accept_waveform(16000, np.zeros(16000, dtype="float32"))
            stream.input_finished()
        while engine.is_ready(stream):
            engine.decode_stream(stream)
        if not chunk or engine.is_endpoint(stream):
            parts.append(engine.get_result(stream))
            if not chunk:
                return "".join(parts)
            engine.reset(stream)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=["zip", "para", "ctc"])
    parser.add_argument("folder", type=Path)
    parser.add_argument("wav")
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    ref = args.reference.read_text(encoding="utf-8-sig")
    with wave.open(args.wav, "rb") as audio:
        if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) != (16000, 1, 2):
            parser.error("Expected 16 kHz mono 16-bit PCM")
        duration = audio.getnframes() / 16000
        if not duration:
            parser.error("Empty audio")
        engine = recognizer(args.model, args.folder)
        start = time.perf_counter()
        hypothesis = replay(engine, audio)
        elapsed = time.perf_counter() - start
    print(json.dumps(dict(**aggregate([score(ref, hypothesis)]), rtf=elapsed / duration)))


if __name__ == "__main__":
    main()
