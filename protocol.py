import numpy as np

SAMPLE_RATE = 48000
SYMBOL_DURATION = 0.06      # seconds per bit (slower = more noise-tolerant)
AMPLITUDE = 0.35

# Near-ultrasonic FSK frequencies (Hz)
FREQ_PREAMBLE = 17500.0
FREQ_SYNC = 18000.0
FREQ_ZERO = 18600.0
FREQ_ONE = 19400.0

PREAMBLE_SYMBOLS = 6
SYNC_PATTERN = [1, 0, 1, 1, 0, 1, 0, 0]


def crc8(data: bytes) -> int:
    crc = 0x00
    for byte in data:
        crc ^= byte
        for _ in range(8):
            if crc & 0x80:
                crc = ((crc << 1) ^ 0x07) & 0xFF
            else:
                crc = (crc << 1) & 0xFF
    return crc


def bytes_to_bits(data: bytes) -> list[int]:
    bits = []
    for byte in data:
        for shift in range(7, -1, -1):
            bits.append((byte >> shift) & 1)
    return bits


def bits_to_bytes(bits: list[int]) -> bytes:
    if len(bits) % 8 != 0:
        bits = bits[: len(bits) - (len(bits) % 8)]
    out = bytearray()
    for i in range(0, len(bits), 8):
        val = 0
        for b in bits[i : i + 8]:
            val = (val << 1) | (1 if b else 0)
        out.append(val)
    return bytes(out)


def build_frame(payload: str) -> list[int]:
    raw = payload.encode("utf-8")
    if len(raw) > 255:
        raise ValueError("Payload must be <= 255 UTF-8 bytes.")
    header = bytes([len(raw)])
    checksum = bytes([crc8(header + raw)])
    frame_bytes = header + raw + checksum
    return SYNC_PATTERN + bytes_to_bits(frame_bytes)


def tone_samples(freq: float, duration: float = SYMBOL_DURATION) -> np.ndarray:
    n = int(SAMPLE_RATE * duration)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    # Raised-cosine edge taper prevents spectral splatter / clicks
    fade = min(int(0.008 * SAMPLE_RATE), n // 4)
    env = np.ones(n, dtype=np.float64)
    if fade > 0:
        ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(fade) / fade))
        env[:fade] = ramp
        env[-fade:] = ramp[::-1]
    return (AMPLITUDE * env * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


def goertzel_power(samples: np.ndarray, freq: float, sample_rate: int = SAMPLE_RATE) -> float:
    n = len(samples)
    if n == 0:
        return 0.0
    k = int(0.5 + (n * freq) / sample_rate)
    omega = (2.0 * np.pi * k) / n
    coeff = 2.0 * np.cos(omega)
    s0 = s1 = s2 = 0.0
    for x in samples:
        s0 = float(x) + coeff * s1 - s2
        s2 = s1
        s1 = s0
    power = s1 * s1 + s2 * s2 - coeff * s1 * s2
    return max(power, 0.0)