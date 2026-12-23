import queue
import numpy as np
import sounddevice as sd

from protocol import (
    FREQ_ONE,
    FREQ_PREAMBLE,
    FREQ_SYNC,
    FREQ_ZERO,
    SAMPLE_RATE,
    SYMBOL_DURATION,
    bits_to_bytes,
    crc8,
    goertzel_power,
)

SAMPLES_PER_SYM = int(SAMPLE_RATE * SYMBOL_DURATION)
SYNC_PATTERN = [1, 0, 1, 1, 0, 1, 0, 0]


def classify_bit(window: np.ndarray) -> int:
    p0 = goertzel_power(window, FREQ_ZERO)
    p1 = goertzel_power(window, FREQ_ONE)
    return 1 if p1 >= p0 else 0


def decode_stream(audio_q: "queue.Queue[np.ndarray]") -> None:
    buf = np.zeros(0, dtype=np.float32)
    recent_sync = []

    print("Listening for near-ultrasonic frames (Ctrl+C to stop)...")
    while True:
        chunk = audio_q.get().reshape(-1)
        buf = np.concatenate([buf, chunk])

        # Step by quarter-symbol while hunting for preamble/sync
        step = max(1, SAMPLES_PER_SYM // 4)
        idx = 0
        while idx + SAMPLES_PER_SYM <= len(buf):
            win = buf[idx : idx + SAMPLES_PER_SYM]
            p_pre = goertzel_power(win, FREQ_PREAMBLE)
            p_sync = goertzel_power(win, FREQ_SYNC)
            p_zero = goertzel_power(win, FREQ_ZERO)
            p_one = goertzel_power(win, FREQ_ONE)

            noise_floor = max(1e-9, (p_zero + p_one) * 0.5)
            if p_pre > noise_floor * 2.5 or p_sync > noise_floor * 2.5:
                bit = 1 if p_sync >= p_zero else 0
                recent_sync.append(bit)
                recent_sync = recent_sync[-len(SYNC_PATTERN) :]

                if recent_sync == SYNC_PATTERN:
                    payload_start = idx + SAMPLES_PER_SYM
                    # Need at least 1 length byte (8 bits)
                    if payload_start + 8 * SAMPLES_PER_SYM > len(buf):
                        break

                    len_bits = [
                        classify_bit(
                            buf[payload_start + i * SAMPLES_PER_SYM : payload_start + (i + 1) * SAMPLES_PER_SYM]
                        )
                        for i in range(8)
                    ]
                    length = bits_to_bytes(len_bits)[0]
                    total_bytes = 1 + length + 1
                    total_bits = total_bytes * 8

                    if payload_start + total_bits * SAMPLES_PER_SYM > len(buf):
                        break

                    frame_bits = [
                        classify_bit(
                            buf[payload_start + i * SAMPLES_PER_SYM : payload_start + (i + 1) * SAMPLES_PER_SYM]
                        )
                        for i in range(total_bits)
                    ]
                    frame = bits_to_bytes(frame_bits)
                    body, expected_crc = frame[:-1], frame[-1]
                    if crc8(body) == expected_crc:
                        text = body[1:].decode("utf-8", errors="replace")
                        print(f"[RX OK] {text}")
                    else:
                        print("[RX ERR] CRC mismatch")

                    idx = payload_start + total_bits * SAMPLES_PER_SYM
                    recent_sync.clear()
                    continue

            idx += step

        buf = buf[idx:]


def main() -> None:
    audio_q: "queue.Queue[np.ndarray]" = queue.Queue()

    def callback(indata, frames, time_info, status):
        if status:
            pass
        audio_q.put(indata[:, 0].copy())

    try:
        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=SAMPLES_PER_SYM,
            callback=callback,
        ):
            decode_stream(audio_q)
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()