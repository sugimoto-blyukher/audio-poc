import csv
import time

import numpy as np
import sounddevice as sd
import torch
import webrtcvad
from silero_vad import load_silero_vad

SAMPLE_RATE = 16000
WEBRTC_FRAME = 160
SILERO_FRAME = 512
THRESHOLD = 0.5

torch.set_num_threads(1)

rtc = webrtcvad.Vad(2)
silero = load_silero_vad(onnx=True)

silero_buffer = bytearray()

rtc_state = False
silero_state = False
probability = 0.0

rtc_samples = 0
silero_samples = 0

with (
    open("result.csv", "w", newline="") as file,
    sd.RawInputStream(
        samplerate=SAMPLE_RATE,
        blocksize=WEBRTC_FRAME,
        channels=1,
        dtype="int16",
    ) as stream,
):
    writer = csv.writer(file)
    writer.writerow([
        "audio_time_s",
        "model",
        "speech",
        "probability",
        "inference_ms",
    ])

    print("Listening... Ctrl+C to stop")

    try:
        while True:
            data, overflow = stream.read(WEBRTC_FRAME)
            pcm = bytes(data)

            if overflow:
                print("\nAudio overflow: trial invalid")
                break

            # WebRTC VAD
            start = time.perf_counter_ns()
            rtc_state = rtc.is_speech(pcm, SAMPLE_RATE)
            rtc_ms = (time.perf_counter_ns() - start) / 1e6

            rtc_samples += WEBRTC_FRAME

            writer.writerow([
                rtc_samples / SAMPLE_RATE,
                "webrtc",
                int(rtc_state),
                "",
                rtc_ms,
            ])

            # Silero VAD
            silero_buffer.extend(pcm)

            while len(silero_buffer) >= SILERO_FRAME * 2:
                chunk = bytes(silero_buffer[:SILERO_FRAME * 2])
                del silero_buffer[:SILERO_FRAME * 2]

                audio = (
                    np.frombuffer(chunk, dtype=np.int16)
                    .astype(np.float32) / 32768.0
                )

                tensor = torch.from_numpy(audio)

                start = time.perf_counter_ns()

                probability = silero(tensor, SAMPLE_RATE).item()
                silero_state = probability >= THRESHOLD

                silero_ms = (
                    time.perf_counter_ns() - start
                ) / 1e6

                silero_samples += SILERO_FRAME

                writer.writerow([
                    silero_samples / SAMPLE_RATE,
                    "silero",
                    int(silero_state),
                    probability,
                    silero_ms,
                ])

            print(
                f"\rWebRTC: {'SPEECH' if rtc_state else 'SILENT':6} | "
                f"Silero: {'SPEECH' if silero_state else 'SILENT':6} | "
                f"Probability: {probability:.3f}",
                end="",
                flush=True,
            )

    except KeyboardInterrupt:
        print("\nFinished.")