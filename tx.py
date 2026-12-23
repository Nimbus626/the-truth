import sys
import numpy as np
import sounddevice as sd

from protocol import (
    AMPLITUDE,
    FREQ_ONE,
    FREQ_PREAMBLE,
    FREQ_SYNC,
    FREQ_ZERO,
    PREAMBLE_SYMBOLS,
    SAMPLE_RATE,
    SYMBOL_DURATION,
    build_frame,
    tone_samples,
)


def synthesize(payload: str) -> np.ndarray:
    bits = build_frame(payload)
    chunks = [np.zeros(int(SAMPLE_RATE * 0.25), dtype=np.float32)]

    for _ in range(PREAMBLE_SYMBOLS):
        chunks.append(tone_samples(FREQ_PREAMBLE, SYMBOL_DURATION))

    for bit in bits[:8]:
        chunks.append(tone_samples(FREQ_SYNC if bit else FREQ_ZERO, SYMBOL_DURATION))

    # Re-emit exact SYNC_PATTERN using FREQ_SYNC/FREQ_ZERO framing
    chunks[-len(bits[:8]) :] = [
        tone_samples(FREQ_SYNC if b else FREQ_ZERO, SYMBOL_DURATION) for b in bits[:8]
    ]

    for bit in bits[8:]:
        chunks.append(tone_samples(FREQ_ONE if bit else FREQ_ZERO, SYMBOL_DURATION))

    chunks.append(np.zeros(int(SAMPLE_RATE * 0.25), dtype=np.float32))
    wave = np.concatenate(chunks)
    peak = np.max(np.abs(wave))
    if peak > AMPLITUDE:
        wave = wave * (AMPLITUDE / peak)
    return wave


def main() -> None:
    if len(sys.argv) < 2:
        print('Usage: python tx.py "message to send"')
        sys.exit(1)

    message = " ".join(sys.argv[1:])
    wave = synthesize(message)
    print(f"Transmitting {len(message.encode('utf-8'))} bytes ({len(wave) / SAMPLE_RATE:.2f}s)...")
    sd.play(wave, samplerate=SAMPLE_RATE, blocking=True)
    print("Done.")


if __name__ == "__main__":
    main()