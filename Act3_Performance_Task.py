"""Reproducible Act 3 performance-task simulations.

Scenario: a remote environmental-monitoring station sends categorical sensor
states over a wireless digital link. Running this file creates a report, CSV
tables, and figures in Act3_Performance_Task_Results.
"""

from __future__ import annotations

import csv
import heapq
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "Act3_Performance_Task_Results"
PLOT_DIR = OUTPUT_DIR / "plots"
RNG_SEED = 241128

SYMBOLS = ("N", "W", "A", "F")
SYMBOL_NAMES = {
    "N": "Normal",
    "W": "Warning",
    "A": "Alert",
    "F": "Fault",
}
SOURCE_COUNTS = {"N": 70, "W": 20, "A": 7, "F": 3}
SOURCE_SEQUENCE = "".join(symbol * count for symbol, count in SOURCE_COUNTS.items())
SOURCE_ID = {symbol: index for index, symbol in enumerate(SYMBOLS)}
SYMBOL_WIDTH = math.ceil(math.log2(len(SYMBOLS)))
SOURCE_BITS = len(SOURCE_SEQUENCE) * SYMBOL_WIDTH
SAMPLE_MESSAGE = SOURCE_SEQUENCE


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def entropy(probabilities: list[float] | np.ndarray) -> float:
    values = np.asarray(probabilities, dtype=float)
    values = values[values > 0]
    return float(-np.sum(values * np.log2(values)))


def normalized_redundancy(probabilities: list[float] | np.ndarray) -> float:
    values = np.asarray(probabilities, dtype=float)
    maximum = math.log2(len(values))
    if maximum == 0:
        return 0.0
    return 1.0 - entropy(values) / maximum


def capacity_bps(bandwidth_hz: float, snr_db: float) -> float:
    snr_linear = 10 ** (snr_db / 10.0)
    return bandwidth_hz * math.log2(1.0 + snr_linear)


def binary_string(bits: list[int] | np.ndarray) -> str:
    return "".join(str(int(bit)) for bit in bits)


def bits_to_int(bits: list[int] | np.ndarray) -> int:
    result = 0
    for bit in bits:
        result = (result << 1) | int(bit)
    return result


def int_to_bits(value: int, width: int) -> list[int]:
    return [(value >> shift) & 1 for shift in range(width - 1, -1, -1)]


def distribution_for(sequence: str) -> dict[str, float]:
    length = len(sequence)
    return {symbol: sequence.count(symbol) / length for symbol in SYMBOLS}


def make_huffman_codebook(probabilities: dict[str, float]) -> dict[str, str]:
    heap: list[tuple[float, str, Any]] = []
    for symbol, probability in probabilities.items():
        if probability > 0:
            heapq.heappush(heap, (probability, symbol, symbol))
    if not heap:
        raise ValueError("Cannot build a Huffman codebook for an empty source.")
    if len(heap) == 1:
        return {heap[0][2]: "0"}
    while len(heap) > 1:
        probability_a, order_a, node_a = heapq.heappop(heap)
        probability_b, order_b, node_b = heapq.heappop(heap)
        node = (node_a, node_b)
        heapq.heappush(
            heap,
            (probability_a + probability_b, min(order_a, order_b), node),
        )
    codebook: dict[str, str] = {}

    def walk(node: Any, prefix: str) -> None:
        if isinstance(node, str):
            codebook[node] = prefix or "0"
            return
        walk(node[0], prefix + "0")
        walk(node[1], prefix + "1")

    walk(heap[0][2], "")
    return codebook


def make_shannon_fano_codebook(
    probabilities: dict[str, float],
) -> dict[str, str]:
    items = sorted(
        ((symbol, probability) for symbol, probability in probabilities.items() if probability > 0),
        key=lambda item: (-item[1], item[0]),
    )
    if not items:
        raise ValueError("Cannot build a Shannon-Fano codebook for an empty source.")
    if len(items) == 1:
        return {items[0][0]: "0"}
    codebook: dict[str, str] = {}

    def split_and_assign(group: list[tuple[str, float]], prefix: str) -> None:
        if len(group) == 1:
            codebook[group[0][0]] = prefix or "0"
            return
        total = sum(probability for _, probability in group)
        running = 0.0
        split_index = 1
        best_difference = float("inf")
        for index in range(1, len(group)):
            running += group[index - 1][1]
            difference = abs(total - 2 * running)
            if difference < best_difference:
                best_difference = difference
                split_index = index
        split_and_assign(group[:split_index], prefix + "0")
        split_and_assign(group[split_index:], prefix + "1")

    split_and_assign(items, "")
    return codebook


def encode_symbols(sequence: str, codebook: dict[str, str]) -> str:
    try:
        return "".join(codebook[symbol] for symbol in sequence)
    except KeyError as error:
        raise ValueError(f"Codebook does not contain symbol {error.args[0]!r}.") from error


def decode_prefix_bits(bits: str, codebook: dict[str, str]) -> str:
    reverse = {code: symbol for symbol, code in codebook.items()}
    decoded: list[str] = []
    prefix = ""
    for bit in bits:
        prefix += bit
        if prefix in reverse:
            decoded.append(reverse[prefix])
            prefix = ""
    if prefix:
        raise ValueError("Encoded source ended with an incomplete prefix code.")
    return "".join(decoded)


def run_length_encode(
    sequence: str,
    symbol_ids: dict[str, int],
    symbol_width: int,
) -> tuple[str, list[tuple[str, int]], int]:
    if not sequence:
        return "", [], 0
    count_width = math.ceil(math.log2(len(sequence) + 1))
    runs: list[tuple[str, int]] = []
    for symbol in sequence:
        if runs and runs[-1][0] == symbol:
            previous_symbol, previous_count = runs[-1]
            runs[-1] = (previous_symbol, previous_count + 1)
        else:
            runs.append((symbol, 1))
    encoded = "".join(
                binary_string(int_to_bits(symbol_ids[symbol], symbol_width))
                + binary_string(int_to_bits(count, count_width))
        for symbol, count in runs
    )
    return encoded, runs, count_width


def run_length_decode(
    bits: str,
    id_symbols: dict[int, str],
    symbol_width: int,
    count_width: int,
) -> str:
    chunk_width = symbol_width + count_width
    if len(bits) % chunk_width:
        raise ValueError("RLE bitstream length is not a whole number of records.")
    decoded: list[str] = []
    for start in range(0, len(bits), chunk_width):
        symbol_id = bits_to_int([int(bit) for bit in bits[start : start + symbol_width]])
        count = bits_to_int(
            [int(bit) for bit in bits[start + symbol_width : start + chunk_width]]
        )
        if symbol_id not in id_symbols or count == 0:
            raise ValueError("RLE record contains an invalid symbol or run length.")
        decoded.append(id_symbols[symbol_id] * count)
    return "".join(decoded)


def pcm_encode(
    samples: np.ndarray,
    bits_per_sample: int,
    minimum: float,
    maximum: float,
) -> tuple[str, np.ndarray, float]:
    levels = 1 << bits_per_sample
    clipped = np.clip(samples, minimum, maximum)
    indices = np.floor((clipped - minimum) / (maximum - minimum) * levels).astype(int)
    indices = np.clip(indices, 0, levels - 1)
    reconstructed = minimum + (indices + 0.5) * (maximum - minimum) / levels
    encoded = "".join(
        binary_string(int_to_bits(int(index), bits_per_sample)) for index in indices
    )
    mse = float(np.mean((samples - reconstructed) ** 2))
    return encoded, reconstructed, mse


def parity(value: int) -> int:
    return value.bit_count() & 1


def bit_error_rate(reference: list[int] | np.ndarray, estimate: list[int] | np.ndarray) -> float:
    ref = np.asarray(reference, dtype=np.uint8)
    est = np.asarray(estimate, dtype=np.uint8)
    if len(ref) != len(est):
        raise ValueError(f"BER length mismatch: {len(ref)} reference bits, {len(est)} estimated bits.")
    return float(np.mean(ref != est)) if len(ref) else 0.0


def binary_symmetric_channel(
    bits: list[int] | np.ndarray,
    probability: float,
    rng: np.random.Generator,
) -> np.ndarray:
    source = np.asarray(bits, dtype=np.uint8)
    flips = (rng.random(len(source)) < probability).astype(np.uint8)
    return source ^ flips


def repetition_encode(bits: list[int] | np.ndarray, repetitions: int = 3) -> tuple[np.ndarray, dict[str, int]]:
    if repetitions < 3 or repetitions % 2 == 0:
        raise ValueError("Repetition factor must be an odd integer of at least three.")
    source = np.asarray(bits, dtype=np.uint8)
    return np.repeat(source, repetitions), {"original_length": len(source), "repetitions": repetitions}


def repetition_decode(bits: list[int] | np.ndarray, metadata: dict[str, int]) -> np.ndarray:
    repetitions = metadata["repetitions"]
    source = np.asarray(bits, dtype=np.uint8)
    expected = metadata["original_length"] * repetitions
    if len(source) != expected:
        raise ValueError(f"Repetition decoder expected {expected} bits, received {len(source)}.")
    groups = source.reshape(-1, repetitions)
    return (np.sum(groups, axis=1) > repetitions // 2).astype(np.uint8)


def hamming_encode(bits: list[int] | np.ndarray) -> tuple[np.ndarray, dict[str, int]]:
    source = np.asarray(bits, dtype=np.uint8)
    padding = (-len(source)) % 4
    padded = np.pad(source, (0, padding))
    encoded: list[int] = []
    for start in range(0, len(padded), 4):
        d0, d1, d2, d3 = map(int, padded[start : start + 4])
        p1 = d0 ^ d1 ^ d3
        p2 = d0 ^ d2 ^ d3
        p4 = d1 ^ d2 ^ d3
        encoded.extend((p1, p2, d0, p4, d1, d2, d3))
    return np.asarray(encoded, dtype=np.uint8), {
        "original_length": len(source),
        "padding": padding,
    }


def hamming_decode(
    bits: list[int] | np.ndarray, metadata: dict[str, int]
) -> tuple[np.ndarray, int]:
    source = np.asarray(bits, dtype=np.uint8)
    if len(source) % 7:
        raise ValueError("Hamming(7,4) input length must be divisible by seven.")
    decoded: list[int] = []
    corrected = 0
    for start in range(0, len(source), 7):
        code = source[start : start + 7].copy()
        c0, c1, c2, c3, c4, c5, c6 = map(int, code)
        syndrome_1 = c0 ^ c2 ^ c4 ^ c6
        syndrome_2 = c1 ^ c2 ^ c5 ^ c6
        syndrome_4 = c3 ^ c4 ^ c5 ^ c6
        error_position = syndrome_1 + 2 * syndrome_2 + 4 * syndrome_4
        if error_position:
            code[error_position - 1] ^= 1
            corrected += 1
        decoded.extend((int(code[2]), int(code[4]), int(code[5]), int(code[6])))
    return np.asarray(decoded[: metadata["original_length"]], dtype=np.uint8), corrected


CRC_POLYNOMIAL = (1, 0, 0, 1, 1)  # x^4 + x + 1


def crc_remainder(bits: list[int] | np.ndarray) -> list[int]:
    work = list(map(int, bits)) + [0] * (len(CRC_POLYNOMIAL) - 1)
    for index in range(len(bits)):
        if work[index]:
            for offset, polynomial_bit in enumerate(CRC_POLYNOMIAL):
                work[index + offset] ^= polynomial_bit
    return work[-(len(CRC_POLYNOMIAL) - 1) :]


def crc_encode(bits: list[int] | np.ndarray) -> tuple[np.ndarray, dict[str, int]]:
    source = np.asarray(bits, dtype=np.uint8)
    encoded = list(map(int, source)) + crc_remainder(source)
    return np.asarray(encoded, dtype=np.uint8), {"original_length": len(source)}


def crc_decode(
    bits: list[int] | np.ndarray, metadata: dict[str, int]
) -> tuple[np.ndarray, bool]:
    received = list(map(int, bits))
    if len(received) >= 4:
        expected_crc = crc_remainder(received[:-4])
        received_crc = received[-4:]
    else:
        expected_crc = [1, 1, 1, 1]
        received_crc = []
    valid = (
        len(received) == metadata["original_length"] + 4
        and received_crc == expected_crc
    )
    payload = received[: metadata["original_length"]]
    return np.asarray(payload, dtype=np.uint8), valid


def convolutional_encode(
    bits: list[int] | np.ndarray,
) -> tuple[np.ndarray, dict[str, int]]:
    source = np.asarray(bits, dtype=np.uint8)
    terminated = list(map(int, source)) + [0, 0]
    state = 0
    encoded: list[int] = []
    for bit in terminated:
        register = (bit << 2) | state
        encoded.extend((parity(register & 0b111), parity(register & 0b101)))
        state = ((state << 1) | bit) & 0b11
    return np.asarray(encoded, dtype=np.uint8), {"original_length": len(source), "tail_bits": 2}


def convolutional_decode(
    bits: list[int] | np.ndarray, metadata: dict[str, int]
) -> np.ndarray:
    received = np.asarray(bits, dtype=np.uint8)
    if len(received) % 2:
        raise ValueError("Convolutional decoder input must contain output-bit pairs.")
    steps = len(received) // 2
    infinity = 10**9
    metrics = [infinity] * 4
    metrics[0] = 0
    predecessors: list[list[int]] = []
    decisions: list[list[int]] = []
    for step in range(steps):
        observed = received[2 * step : 2 * step + 2]
        next_metrics = [infinity] * 4
        previous_states = [-1] * 4
        input_bits = [0] * 4
        for state in range(4):
            if metrics[state] == infinity:
                continue
            for bit in (0, 1):
                register = (bit << 2) | state
                expected = (parity(register & 0b111), parity(register & 0b101))
                next_state = ((state << 1) | bit) & 0b11
                distance = int(expected[0] != observed[0]) + int(expected[1] != observed[1])
                candidate = metrics[state] + distance
                if candidate < next_metrics[next_state]:
                    next_metrics[next_state] = candidate
                    previous_states[next_state] = state
                    input_bits[next_state] = bit
        metrics = next_metrics
        predecessors.append(previous_states)
        decisions.append(input_bits)
    state = 0
    decoded = [0] * steps
    for step in range(steps - 1, -1, -1):
        decoded[step] = decisions[step][state]
        state = predecessors[step][state]
        if state < 0:
            raise ValueError("Viterbi traceback encountered an unreachable state.")
    return np.asarray(decoded[: metadata["original_length"]], dtype=np.uint8)


def channel_encode(
    bits: list[int] | np.ndarray, method: str
) -> tuple[np.ndarray, dict[str, int]]:
    if method == "Repetition (3)":
        return repetition_encode(bits, 3)
    if method == "Hamming (7,4)":
        return hamming_encode(bits)
    if method == "CRC-4":
        return crc_encode(bits)
    if method == "Convolutional (7,5)":
        return convolutional_encode(bits)
    if method == "None":
        source = np.asarray(bits, dtype=np.uint8)
        return source.copy(), {"original_length": len(source)}
    raise ValueError(f"Unknown channel code: {method}")


def channel_decode(
    bits: list[int] | np.ndarray, method: str, metadata: dict[str, int]
) -> tuple[np.ndarray, dict[str, Any]]:
    if method == "Repetition (3)":
        return repetition_decode(bits, metadata), {}
    if method == "Hamming (7,4)":
        decoded, corrected = hamming_decode(bits, metadata)
        return decoded, {"corrected_codewords": corrected}
    if method == "CRC-4":
        decoded, valid = crc_decode(bits, metadata)
        return decoded, {"crc_valid": valid}
    if method == "Convolutional (7,5)":
        return convolutional_decode(bits, metadata), {}
    if method == "None":
        return np.asarray(bits, dtype=np.uint8)[: metadata["original_length"]], {}
    raise ValueError(f"Unknown channel code: {method}")


def modulate(bits: list[int] | np.ndarray, scheme: str) -> tuple[np.ndarray, dict[str, int]]:
    source = np.asarray(bits, dtype=np.uint8)
    if scheme == "BPSK":
        return (1.0 - 2.0 * source).astype(complex), {
            "original_length": len(source),
            "padding": 0,
            "bits_per_symbol": 1,
        }
    if scheme == "QPSK":
        padding = len(source) % 2
        padded = np.pad(source, (0, padding))
        pairs = padded.reshape(-1, 2).astype(float)
        symbols = ((1 - 2 * pairs[:, 0]) + 1j * (1 - 2 * pairs[:, 1])) / math.sqrt(2)
        return symbols.astype(complex), {
            "original_length": len(source),
            "padding": padding,
            "bits_per_symbol": 2,
        }
    raise ValueError(f"Unsupported modulation: {scheme}")


def demodulate(symbols: np.ndarray, scheme: str, metadata: dict[str, int]) -> np.ndarray:
    received = np.asarray(symbols)
    if scheme == "BPSK":
        bits = (received.real < 0).astype(np.uint8)
    elif scheme == "QPSK":
        pairs = np.column_stack((received.real < 0, received.imag < 0)).astype(np.uint8)
        bits = pairs.reshape(-1)
    else:
        raise ValueError(f"Unsupported modulation: {scheme}")
    return bits[: metadata["original_length"]]


def lowpass_symbol_channel(
    symbols: np.ndarray,
    cutoff_ratio: float,
    samples_per_symbol: int = 8,
    order: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not 0 < cutoff_ratio < 2:
        raise ValueError("Cutoff/symbol-rate ratio must be between 0 and 2.")
    waveform = np.repeat(np.asarray(symbols), samples_per_symbol)
    normalized_cutoff = cutoff_ratio / 4.0
    sos = signal.butter(order, normalized_cutoff, btype="lowpass", output="sos")
    filtered_waveform = signal.sosfiltfilt(sos, waveform)
    sample_indices = np.arange(len(symbols)) * samples_per_symbol + samples_per_symbol // 2
    filtered_symbols = filtered_waveform[sample_indices]
    rms = math.sqrt(float(np.mean(np.abs(filtered_symbols) ** 2)))
    if rms > 0:
        filtered_symbols = filtered_symbols / rms
    return filtered_symbols, waveform, filtered_waveform


def add_awgn(
    symbols: np.ndarray,
    ebn0_db: float,
    scheme: str,
    rng: np.random.Generator,
) -> np.ndarray:
    ebn0 = 10 ** (ebn0_db / 10.0)
    if scheme == "BPSK":
        noise_std = math.sqrt(1.0 / (2.0 * ebn0))
        noise = rng.normal(0.0, noise_std, len(symbols))
    else:
        noise_std = math.sqrt(1.0 / (4.0 * ebn0))
        noise = rng.normal(0.0, noise_std, len(symbols)) + 1j * rng.normal(
            0.0, noise_std, len(symbols)
        )
    return np.asarray(symbols) + noise


def pass_modulated_channel(
    symbols: np.ndarray,
    scheme: str,
    ebn0_db: float,
    channel_model: str,
    cutoff_ratio: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if channel_model == "AWGN only":
        channel_symbols = np.asarray(symbols, dtype=complex)
        tx_waveform = np.repeat(channel_symbols, 8)
        rx_waveform = tx_waveform.copy()
    elif channel_model == "AWGN + low-pass":
        channel_symbols, tx_waveform, rx_waveform = lowpass_symbol_channel(
            symbols, cutoff_ratio
        )
    else:
        raise ValueError(f"Unknown channel model: {channel_model}")
    received = add_awgn(channel_symbols, ebn0_db, scheme, rng)
    return received, tx_waveform, rx_waveform


def gaussian_colored_noise(
    size: int, color: str, rng: np.random.Generator
) -> np.ndarray:
    white = rng.normal(size=size)
    if color == "white":
        result = white
    elif color == "pink":
        spectrum = np.fft.rfft(white)
        frequencies = np.fft.rfftfreq(size)
        shaping = np.ones_like(frequencies)
        shaping[1:] = 1.0 / np.sqrt(frequencies[1:])
        result = np.fft.irfft(spectrum * shaping, n=size)
    else:
        raise ValueError(f"Unsupported noise color: {color}")
    result = result - np.mean(result)
    return result / (np.sqrt(np.mean(result**2)) or 1.0)


def amplitude_spectrum(samples: np.ndarray, sample_rate: float) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(samples)
    frequencies = np.fft.rfftfreq(len(values), d=1.0 / sample_rate)
    magnitude = np.abs(np.fft.rfft(values)) / max(1, len(values))
    return frequencies, 20 * np.log10(np.maximum(magnitude, 1e-12))


def generate_source_datasets() -> dict[str, str]:
    grouped = SOURCE_SEQUENCE
    shuffled_symbols = list(grouped)
    np.random.default_rng(RNG_SEED).shuffle(shuffled_symbols)
    return {"Grouped sensor states": grouped, "Shuffled same histogram": "".join(shuffled_symbols)}


def save_entropy_and_capacity() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    distributions = {
        "Monitoring baseline": [0.70, 0.20, 0.07, 0.03],
        "Highly skewed": [0.90, 0.05, 0.03, 0.02],
        "Uniform": [0.25, 0.25, 0.25, 0.25],
    }
    entropy_rows = []
    for name, probabilities in distributions.items():
        entropy_rows.append(
            {
                "distribution": name,
                "p_N": probabilities[0],
                "p_W": probabilities[1],
                "p_A": probabilities[2],
                "p_F": probabilities[3],
                "entropy_bits_per_symbol": entropy(probabilities),
                "maximum_entropy_bits_per_symbol": math.log2(len(probabilities)),
                "normalized_redundancy_percent": 100 * normalized_redundancy(probabilities),
            }
        )
    write_csv(
        OUTPUT_DIR / "entropy_probability_results.csv",
        list(entropy_rows[0].keys()),
        entropy_rows,
    )

    bandwidths = [5_000, 10_000, 20_000]
    snr_values = [-10.0, -0.93, 0.0, 4.0, 12.0, 20.0]
    capacity_rows = [
        {
            "bandwidth_hz": bandwidth,
            "snr_db": snr_db,
            "snr_linear": 10 ** (snr_db / 10.0),
            "capacity_bps": capacity_bps(bandwidth, snr_db),
            "capacity_kbps": capacity_bps(bandwidth, snr_db) / 1000.0,
        }
        for bandwidth in bandwidths
        for snr_db in snr_values
    ]
    write_csv(
        OUTPUT_DIR / "channel_capacity_results.csv",
        list(capacity_rows[0].keys()),
        capacity_rows,
    )

    figure, axes = plt.subplots(1, 2, figsize=(13, 5))
    positions = np.arange(len(entropy_rows))
    axes[0].bar(positions, [row["entropy_bits_per_symbol"] for row in entropy_rows], color="#168aad")
    axes[0].set_xticks(positions, [row["distribution"] for row in entropy_rows], rotation=15)
    axes[0].set_ylabel("Entropy (bits/symbol)")
    axes[0].set_ylim(0, 2.2)
    axes[0].set_title("Entropy and Source Probability")
    axes[0].axhline(2.0, color="black", linestyle="--", linewidth=1, label="Maximum = 2")
    axes[0].legend()
    for index, row in enumerate(entropy_rows):
        axes[0].text(index, row["entropy_bits_per_symbol"] + 0.04, f'{row["normalized_redundancy_percent"]:.1f}% redundant', ha="center", fontsize=8)
    for bandwidth in bandwidths:
        selected = [row for row in capacity_rows if row["bandwidth_hz"] == bandwidth]
        axes[1].plot(
            [row["snr_db"] for row in selected],
            [row["capacity_kbps"] for row in selected],
            marker="o",
            label=f"{bandwidth / 1000:g} kHz",
        )
    axes[1].set_xlabel("SNR (dB)")
    axes[1].set_ylabel("Shannon capacity (kb/s)")
    axes[1].set_title("Capacity versus SNR and Bandwidth")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(PLOT_DIR / "01_entropy_and_capacity.png", dpi=160)
    plt.close(figure)
    return entropy_rows, capacity_rows


def save_spectrum_analysis() -> list[dict[str, Any]]:
    sample_rate = 50_000.0
    duration = 0.2
    time = np.arange(int(sample_rate * duration)) / sample_rate
    tone_hz = 3_000.0
    signal_db = 0.0
    noise_levels_db = [-10.0, 0.0, 10.0]
    clean = math.sqrt(2.0) * (10 ** (signal_db / 20.0)) * np.sin(2 * np.pi * tone_hz * time)
    rng = np.random.default_rng(RNG_SEED + 13)
    noise_white = gaussian_colored_noise(len(time), "white", rng)
    noise_pink = gaussian_colored_noise(len(time), "pink", rng)

    rows: list[dict[str, Any]] = []
    figure, axes = plt.subplots(2, 2, figsize=(14, 9))
    view = time < 0.004
    axes[0, 0].plot(time[view] * 1000, clean[view], label="3 kHz signal", linewidth=1.5)
    axes[0, 0].set_title("Example Signal Waveform")
    axes[0, 0].set_xlabel("Time (ms)")
    axes[0, 0].set_ylabel("Amplitude")
    axes[0, 0].grid(True, alpha=0.3)
    for color, noise in (("white", noise_white), ("pink", noise_pink)):
        frequencies, noise_db_spectrum = amplitude_spectrum(noise, sample_rate)
        axes[0, 1].plot(frequencies / 1000, noise_db_spectrum, label=f"{color.title()} noise")
    axes[0, 1].set_xlim(0, 20)
    axes[0, 1].set_title("Noise Spectrum by Noise Color")
    axes[0, 1].set_xlabel("Frequency (kHz)")
    axes[0, 1].set_ylabel("Relative magnitude (dB)")
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend()

    combined_outputs = {}
    for cutoff_hz, color, noise in (
        (2_000.0, "#d1495b", noise_white),
        (14_000.0, "#00798c", noise_pink),
    ):
        filter_sos = signal.butter(4, cutoff_hz, btype="lowpass", fs=sample_rate, output="sos")
        noise_rms_target = 10 ** (noise_levels_db[0] / 20.0)
        scaled_noise = noise * noise_rms_target
        received = clean + scaled_noise
        filtered = signal.sosfiltfilt(filter_sos, received)
        frequencies, received_spectrum = amplitude_spectrum(received, sample_rate)
        _, filtered_spectrum = amplitude_spectrum(filtered, sample_rate)
        axes[1, 0].plot(frequencies / 1000, received_spectrum, alpha=0.65, label=f"Received, cutoff {cutoff_hz/1000:g} kHz")
        axes[1, 0].plot(frequencies / 1000, filtered_spectrum, linewidth=1.1, label=f"Filtered, cutoff {cutoff_hz/1000:g} kHz")
        frequencies_response, response = signal.sosfreqz(filter_sos, worN=1024, fs=sample_rate)
        axes[1, 1].plot(frequencies_response / 1000, 20 * np.log10(np.maximum(abs(response), 1e-6)), color=color, label=f"Cutoff {cutoff_hz/1000:g} kHz")
        combined_outputs[str(int(cutoff_hz))] = (received, filtered)
        for filter_order in (2, 4, 6):
            sos = signal.butter(filter_order, cutoff_hz, btype="lowpass", fs=sample_rate, output="sos")
            output = signal.sosfiltfilt(sos, received)
            signal_power = float(np.mean(clean**2))
            noise_power_before = float(np.mean((received - clean) ** 2))
            filtered_noise = signal.sosfiltfilt(sos, scaled_noise)
            filtered_signal = signal.sosfiltfilt(sos, clean)
            noise_power_after = float(np.mean(filtered_noise**2))
            signal_power_after = float(np.mean(filtered_signal**2))
            rows.append(
                {
                    "signal_level_db_rms": signal_db,
                    "noise_level_db_rms": noise_levels_db[0],
                    "noise_color": "white" if cutoff_hz == 2_000 else "pink",
                    "bandwidth_hz": 10_000,
                    "channel_cutoff_hz": cutoff_hz,
                    "filter_order": filter_order,
                    "input_snr_db": 10 * math.log10(signal_power / noise_power_before),
                    "filtered_signal_snr_db": 10 * math.log10(signal_power_after / max(noise_power_after, 1e-20)),
                    "filtered_output_rms": math.sqrt(float(np.mean(output**2))),
                }
            )
    axes[1, 0].set_xlim(0, 20)
    axes[1, 0].set_title("Received and Filtered Spectra")
    axes[1, 0].set_xlabel("Frequency (kHz)")
    axes[1, 0].set_ylabel("Relative magnitude (dB)")
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend(fontsize=8)
    axes[1, 1].set_xlim(0, 20)
    axes[1, 1].set_ylim(-80, 5)
    axes[1, 1].set_title("Low-Pass Channel Frequency Response")
    axes[1, 1].set_xlabel("Frequency (kHz)")
    axes[1, 1].set_ylabel("Gain (dB)")
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend()
    figure.tight_layout()
    figure.savefig(PLOT_DIR / "02_signal_noise_channel_spectra.png", dpi=160)
    plt.close(figure)
    write_csv(OUTPUT_DIR / "spectrum_filter_results.csv", list(rows[0].keys()), rows)

    signal_levels_db = (-10.0, 0.0, 10.0)
    noise_levels_db = (-20.0, -10.0, 0.0)
    level_rows: list[dict[str, Any]] = []
    snr_grid = np.zeros((len(signal_levels_db), len(noise_levels_db)))
    for signal_index, signal_level_db in enumerate(signal_levels_db):
        test_signal = math.sqrt(2.0) * (10 ** (signal_level_db / 20.0)) * np.sin(
            2 * np.pi * tone_hz * time
        )
        for noise_index, noise_level_db in enumerate(noise_levels_db):
            test_noise = gaussian_colored_noise(
                len(time),
                "white",
                np.random.default_rng(RNG_SEED + 700 + signal_index * 10 + noise_index),
            ) * (10 ** (noise_level_db / 20.0))
            measured_snr_db = 10 * math.log10(
                float(np.mean(test_signal**2)) / float(np.mean(test_noise**2))
            )
            snr_grid[signal_index, noise_index] = measured_snr_db
            level_rows.append(
                {
                    "signal_level_db_rms": signal_level_db,
                    "noise_level_db_rms": noise_level_db,
                    "measured_snr_db": measured_snr_db,
                    "channel_bandwidth_hz": 10_000,
                    "shannon_capacity_bps": capacity_bps(10_000, measured_snr_db),
                }
            )
    write_csv(
        OUTPUT_DIR / "signal_noise_level_results.csv",
        list(level_rows[0].keys()),
        level_rows,
    )
    figure, axis = plt.subplots(figsize=(8, 5))
    image = axis.imshow(snr_grid, cmap="viridis", aspect="auto")
    axis.set_xticks(np.arange(len(noise_levels_db)), [f"{value:g}" for value in noise_levels_db])
    axis.set_yticks(np.arange(len(signal_levels_db)), [f"{value:g}" for value in signal_levels_db])
    axis.set_xlabel("Noise level (dB RMS)")
    axis.set_ylabel("Signal level (dB RMS)")
    axis.set_title("Measured SNR as Signal and Noise Levels Vary")
    for row_index in range(len(signal_levels_db)):
        for column_index in range(len(noise_levels_db)):
            axis.text(
                column_index,
                row_index,
                f"{snr_grid[row_index, column_index]:.1f} dB",
                ha="center",
                va="center",
                color="white" if snr_grid[row_index, column_index] < np.mean(snr_grid) else "black",
            )
    figure.colorbar(image, ax=axis, label="Measured SNR (dB)")
    figure.tight_layout()
    figure.savefig(PLOT_DIR / "02a_signal_noise_level_sweep.png", dpi=160)
    plt.close(figure)
    return rows


def save_source_coding(
    datasets: dict[str, str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    comparison_rows: list[dict[str, Any]] = []
    codebook_rows: list[dict[str, Any]] = []
    stream_records: dict[str, Any] = {}
    temperatures_by_symbol = {
        "N": np.linspace(20.0, 24.9, SOURCE_COUNTS["N"]),
        "W": np.linspace(25.0, 29.9, SOURCE_COUNTS["W"]),
        "A": np.linspace(30.0, 34.9, SOURCE_COUNTS["A"]),
        "F": np.linspace(35.0, 39.9, SOURCE_COUNTS["F"]),
    }
    temperature_samples = np.concatenate(list(temperatures_by_symbol.values()))

    for dataset_name, sequence in datasets.items():
        counts = {symbol: sequence.count(symbol) for symbol in SYMBOLS}
        probabilities = {symbol: counts[symbol] / len(sequence) for symbol in SYMBOLS}
        huffman = make_huffman_codebook(probabilities)
        shannon_fano = make_shannon_fano_codebook(probabilities)
        fixed_stream = "".join(
            binary_string(int_to_bits(SOURCE_ID[symbol], SYMBOL_WIDTH)) for symbol in sequence
        )
        rle_stream, runs, count_width = run_length_encode(sequence, SOURCE_ID, SYMBOL_WIDTH)
        huffman_stream = encode_symbols(sequence, huffman)
        shannon_stream = encode_symbols(sequence, shannon_fano)
        fixed_reference = len(fixed_stream)
        records = [
            ("Fixed-width", fixed_stream, sequence, "Lossless fixed-width reference"),
            (
                "RLE",
                rle_stream,
                run_length_decode(rle_stream, {value: key for key, value in SOURCE_ID.items()}, SYMBOL_WIDTH, count_width),
                f"{len(runs)} runs; {SYMBOL_WIDTH}-bit symbol + {count_width}-bit run count",
            ),
            ("Huffman", huffman_stream, decode_prefix_bits(huffman_stream, huffman), "Lossless prefix code"),
            ("Shannon-Fano", shannon_stream, decode_prefix_bits(shannon_stream, shannon_fano), "Lossless prefix code"),
        ]
        for technique, stream, decoded, notes in records:
            if decoded != sequence:
                raise AssertionError(f"{technique} failed to reconstruct {dataset_name}.")
            comparison_rows.append(
                {
                    "dataset": dataset_name,
                    "source_symbols": len(sequence),
                    "alphabet_size": len(SYMBOLS),
                    "observed_entropy_bits_per_symbol": entropy(list(probabilities.values())),
                    "technique": technique,
                    "encoded_bits": len(stream),
                    "reference_bits": fixed_reference,
                    "average_bits_per_symbol": len(stream) / len(sequence),
                    "compression_ratio_reference_over_encoded": fixed_reference / len(stream),
                    "saving_percent_vs_reference": 100 * (1 - len(stream) / fixed_reference),
                    "decoding_exact": True,
                    "notes": notes,
                }
            )
            if dataset_name == "Grouped sensor states":
                stream_records[technique] = stream
        for symbol in SYMBOLS:
            codebook_rows.append(
                {
                    "dataset": dataset_name,
                    "symbol": symbol,
                    "meaning": SYMBOL_NAMES[symbol],
                    "count": counts[symbol],
                    "probability": probabilities[symbol],
                    "huffman_code": huffman[symbol],
                    "huffman_length": len(huffman[symbol]),
                    "shannon_fano_code": shannon_fano[symbol],
                    "shannon_fano_length": len(shannon_fano[symbol]),
                }
            )
        stream_records[f"{dataset_name} RLE runs"] = runs

    pcm_rows = []
    for bits_per_sample in (2, 4, 8):
        stream, reconstructed, mse = pcm_encode(
            temperature_samples, bits_per_sample, 20.0, 40.0
        )
        pcm_rows.append(
            {
                "dataset": "Temperature samples associated with state sequence",
                "source_samples": len(temperature_samples),
                "technique": f"PCM {bits_per_sample}-bit",
                "encoded_bits": len(stream),
                "bits_per_sample": bits_per_sample,
                "quantization_levels": 1 << bits_per_sample,
                "mean_squared_quantization_error_celsius_squared": mse,
                "decoding_exact": False,
                "notes": "Quantized reconstruction; higher bit depth reduces error but increases bitstream length.",
            }
        )
        stream_records[f"PCM {bits_per_sample}-bit preview"] = stream[:160]
    comparison_rows.extend(pcm_rows)
    write_csv(
        OUTPUT_DIR / "source_coding_comparison.csv",
        list(dict.fromkeys(key for row in comparison_rows for key in row)),
        comparison_rows,
    )
    write_csv(
        OUTPUT_DIR / "source_codebooks.csv",
        list(codebook_rows[0].keys()),
        codebook_rows,
    )

    stream_path = OUTPUT_DIR / "encoded_bitstreams.txt"
    with stream_path.open("w", encoding="utf-8") as file:
        file.write(f"Source length: {len(SOURCE_SEQUENCE)} states\n")
        file.write(f"Counts: {counts}\n")
        file.write(f"Grouped sequence (symbols): {SOURCE_SEQUENCE}\n")
        file.write(f"Shuffled sequence (symbols): {datasets['Shuffled same histogram']}\n\n")
        for name in ("Fixed-width", "RLE", "Huffman", "Shannon-Fano"):
            file.write(f"{name} bitstream ({len(stream_records[name])} bits):\n")
            file.write(stream_records[name] + "\n\n")
        file.write(f"Grouped sequence RLE runs: {stream_records['Grouped sensor states RLE runs']}\n")
        for bits_per_sample in (2, 4, 8):
            preview = stream_records[f"PCM {bits_per_sample}-bit preview"]
            file.write(f"PCM {bits_per_sample}-bit first 160 bits: {preview}\n")

    figure, axes = plt.subplots(1, 2, figsize=(13, 5))
    main_rows = [row for row in comparison_rows if row["dataset"] == "Grouped sensor states" and row["technique"] in ("Fixed-width", "RLE", "Huffman", "Shannon-Fano")]
    names = [row["technique"] for row in main_rows]
    values = [row["encoded_bits"] for row in main_rows]
    axes[0].bar(names, values, color=["#6c757d", "#e76f51", "#2a9d8f", "#457b9d"])
    axes[0].set_ylabel("Encoded length (bits)")
    axes[0].set_title("Source Coding: Grouped Sensor States")
    axes[0].tick_params(axis="x", rotation=12)
    for index, value in enumerate(values):
        axes[0].text(index, value + 3, str(value), ha="center")
    rle_rows = [
        next(row for row in comparison_rows if row["dataset"] == dataset and row["technique"] == "RLE")
        for dataset in datasets
    ]
    axes[1].bar(
        ["Grouped", "Shuffled\nsame counts"],
        [row["encoded_bits"] for row in rle_rows],
        color=["#2a9d8f", "#e76f51"],
    )
    axes[1].axhline(SOURCE_BITS, color="black", linestyle="--", label="Fixed-width reference")
    axes[1].set_ylabel("RLE encoded length (bits)")
    axes[1].set_title("RLE Depends on Symbol Order")
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(PLOT_DIR / "03_source_coding_comparison.png", dpi=160)
    plt.close(figure)
    return comparison_rows, codebook_rows, stream_records


def save_source_parameter_sweep(datasets: dict[str, str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    grouped = datasets["Grouped sensor states"]
    for length in (16, 32, 64, 100):
        sequence = grouped[:length]
        probabilities = {symbol: sequence.count(symbol) / length for symbol in SYMBOLS}
        fixed_bits = length * SYMBOL_WIDTH
        huffman = encode_symbols(sequence, make_huffman_codebook(probabilities))
        shannon_fano = encode_symbols(sequence, make_shannon_fano_codebook(probabilities))
        rle, runs, _ = run_length_encode(sequence, SOURCE_ID, SYMBOL_WIDTH)
        rows.extend(
            [
                {"parameter": "source_length", "setting": length, "technique": "Fixed-width", "encoded_bits": fixed_bits, "secondary_metric": length},
                {"parameter": "source_length", "setting": length, "technique": "Huffman", "encoded_bits": len(huffman), "secondary_metric": entropy(list(probabilities.values()))},
                {"parameter": "source_length", "setting": length, "technique": "Shannon-Fano", "encoded_bits": len(shannon_fano), "secondary_metric": entropy(list(probabilities.values()))},
                {"parameter": "source_length", "setting": length, "technique": "RLE", "encoded_bits": len(rle), "secondary_metric": len(runs)},
            ]
        )
    for alphabet_size in (2, 4, 8):
        alphabet = [str(index) for index in range(alphabet_size)]
        sequence = "".join(alphabet[index % alphabet_size] for index in range(100))
        counts = {symbol: sequence.count(symbol) for symbol in alphabet}
        probabilities = {symbol: count / len(sequence) for symbol, count in counts.items()}
        width = math.ceil(math.log2(alphabet_size))
        fixed_bits = len(sequence) * width
        huffman = encode_symbols(sequence, make_huffman_codebook(probabilities))
        shannon_fano = encode_symbols(sequence, make_shannon_fano_codebook(probabilities))
        rows.extend(
            [
                {"parameter": "alphabet_size", "setting": alphabet_size, "technique": "Fixed-width", "encoded_bits": fixed_bits, "secondary_metric": width},
                {"parameter": "alphabet_size", "setting": alphabet_size, "technique": "Huffman", "encoded_bits": len(huffman), "secondary_metric": entropy(list(probabilities.values()))},
                {"parameter": "alphabet_size", "setting": alphabet_size, "technique": "Shannon-Fano", "encoded_bits": len(shannon_fano), "secondary_metric": entropy(list(probabilities.values()))},
            ]
        )
    for bits_per_sample in (2, 4, 6, 8):
        _, _, mse = pcm_encode(
            np.concatenate(
                [
                    np.linspace(20.0, 24.9, SOURCE_COUNTS["N"]),
                    np.linspace(25.0, 29.9, SOURCE_COUNTS["W"]),
                    np.linspace(30.0, 34.9, SOURCE_COUNTS["A"]),
                    np.linspace(35.0, 39.9, SOURCE_COUNTS["F"]),
                ]
            ),
            bits_per_sample,
            20.0,
            40.0,
        )
        rows.append(
            {
                "parameter": "PCM_bits_per_sample",
                "setting": bits_per_sample,
                "technique": "PCM",
                "encoded_bits": 100 * bits_per_sample,
                "secondary_metric": mse,
            }
        )
    write_csv(
        OUTPUT_DIR / "source_parameter_sweep.csv",
        list(rows[0].keys()),
        rows,
    )
    return rows


def save_channel_coding_sweep() -> list[dict[str, Any]]:
    methods = ("Repetition (3)", "Hamming (7,4)", "CRC-4", "Convolutional (7,5)")
    probabilities = (0.0, 0.01, 0.05, 0.15, 0.25)
    information_length = 4096
    repeats = 4
    rows: list[dict[str, Any]] = []
    for probability_index, probability in enumerate(probabilities):
        uncoded_ber_values = []
        for repeat in range(repeats):
            source_rng = np.random.default_rng(RNG_SEED + 100 + repeat)
            information = source_rng.integers(0, 2, information_length, dtype=np.uint8)
            channel_rng = np.random.default_rng(RNG_SEED + 2000 + probability_index * 100 + repeat)
            received = binary_symmetric_channel(information, probability, channel_rng)
            uncoded_ber_values.append(bit_error_rate(information, received))
        baseline_ber = float(np.mean(uncoded_ber_values))
        for method_index, method in enumerate(methods):
            coded_ber_values = []
            decoded_ber_values = []
            lengths = []
            correction_counts = []
            crc_failures = 0
            for repeat in range(repeats):
                source_rng = np.random.default_rng(RNG_SEED + 100 + repeat)
                information = source_rng.integers(0, 2, information_length, dtype=np.uint8)
                coded, metadata = channel_encode(information, method)
                lengths.append(len(coded))
                channel_rng = np.random.default_rng(
                    RNG_SEED + 4000 + probability_index * 1000 + method_index * 100 + repeat
                )
                received = binary_symmetric_channel(coded, probability, channel_rng)
                coded_ber_values.append(bit_error_rate(coded, received))
                decoded, diagnostics = channel_decode(received, method, metadata)
                decoded_ber_values.append(bit_error_rate(information, decoded))
                correction_counts.append(diagnostics.get("corrected_codewords", 0))
                if diagnostics.get("crc_valid") is False:
                    crc_failures += 1
            rows.append(
                {
                    "channel_bit_flip_probability": probability,
                    "information_bits": information_length,
                    "technique": method,
                    "transmitted_bits_average": float(np.mean(lengths)),
                    "code_rate": information_length / float(np.mean(lengths)),
                    "uncoded_reference_ber": baseline_ber,
                    "coded_stream_ber_average": float(np.mean(coded_ber_values)),
                    "decoded_information_ber_average": float(np.mean(decoded_ber_values)),
                    "corrected_hamming_codewords_average": float(np.mean(correction_counts)),
                    "crc_failed_runs": crc_failures,
                    "random_repeats": repeats,
                }
            )
    write_csv(
        OUTPUT_DIR / "channel_coding_results.csv",
        list(rows[0].keys()),
        rows,
    )

    figure, axes = plt.subplots(figsize=(9, 6))
    for method in methods:
        selected = [row for row in rows if row["technique"] == method]
        axes.plot(
            [row["channel_bit_flip_probability"] for row in selected],
            [row["decoded_information_ber_average"] for row in selected],
            marker="o",
            label=method,
        )
    baseline = [
        next(row for row in rows if row["channel_bit_flip_probability"] == probability)
        for probability in probabilities
    ]
    axes.plot(
        probabilities,
        [row["uncoded_reference_ber"] for row in baseline],
        color="black",
        linestyle="--",
        marker="x",
        label="Uncoded reference",
    )
    axes.set_xlabel("Bit-flip probability")
    axes.set_ylabel("Decoded information BER")
    axes.set_title("Channel Coding Performance over a Binary Symmetric Channel")
    axes.grid(True, alpha=0.3)
    axes.legend()
    figure.tight_layout()
    figure.savefig(PLOT_DIR / "04_channel_coding_ber.png", dpi=160)
    plt.close(figure)
    return rows


def simulate_modulation_case(
    source_bits: np.ndarray,
    scheme: str,
    channel_code_name: str,
    ebn0_db: float,
    channel_model: str,
    cutoff_ratio: float,
    seed: int,
) -> dict[str, Any]:
    coded, metadata = channel_encode(source_bits, channel_code_name)
    symbols, modulation_metadata = modulate(coded, scheme)
    rng = np.random.default_rng(seed)
    received_symbols, _, _ = pass_modulated_channel(
        symbols, scheme, ebn0_db, channel_model, cutoff_ratio, rng
    )
    demodulated = demodulate(received_symbols, scheme, modulation_metadata)
    coded_ber = bit_error_rate(coded, demodulated)
    decoded, diagnostics = channel_decode(demodulated, channel_code_name, metadata)
    decoded_ber = bit_error_rate(source_bits, decoded)
    return {
        "scheme": scheme,
        "channel_code": channel_code_name,
        "ebn0_db": ebn0_db,
        "channel_model": channel_model,
        "cutoff_symbol_rate_ratio": cutoff_ratio if channel_model == "AWGN + low-pass" else "",
        "source_bits": len(source_bits),
        "channel_coded_bits": len(coded),
        "modulated_symbols": len(symbols),
        "bits_per_symbol": modulation_metadata["bits_per_symbol"],
        "channel_code_rate": len(source_bits) / len(coded),
        "coded_stream_ber": coded_ber,
        "decoded_source_ber": decoded_ber,
        "crc_valid": diagnostics.get("crc_valid", ""),
        "link_success": decoded_ber == 0.0,
        "_received_symbols": received_symbols,
        "_transmitted_symbols": symbols,
        "_tx_waveform": None,
        "_rx_waveform": None,
    }


def save_modulation_sweeps(
    datasets: dict[str, str],
    huffman_codebook: dict[str, str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    long_sequence = SOURCE_SEQUENCE * 30
    probabilities = {symbol: long_sequence.count(symbol) / len(long_sequence) for symbol in SYMBOLS}
    source_bits = np.fromiter(
        (int(bit) for bit in encode_symbols(long_sequence, huffman_codebook)),
        dtype=np.uint8,
    )
    ebn0_values = (-2.0, 0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0)
    rows: list[dict[str, Any]] = []
    seed_index = 0
    for channel_model in ("AWGN only", "AWGN + low-pass"):
        for scheme in ("BPSK", "QPSK"):
            for code in ("None", "Hamming (7,4)"):
                for ebn0_db in ebn0_values:
                    row = simulate_modulation_case(
                        source_bits,
                        scheme,
                        code,
                        ebn0_db,
                        channel_model,
                        1.5,
                        RNG_SEED + 10000 + seed_index,
                    )
                    rows.append({key: value for key, value in row.items() if not key.startswith("_")})
                    seed_index += 1
    write_csv(
        OUTPUT_DIR / "modulation_ber_results.csv",
        list(rows[0].keys()),
        rows,
    )

    cutoff_rows: list[dict[str, Any]] = []
    for ratio_index, cutoff_ratio in enumerate((0.25, 0.5, 1.5)):
        row = simulate_modulation_case(
            source_bits,
            "QPSK",
            "Hamming (7,4)",
            12.0,
            "AWGN + low-pass",
            cutoff_ratio,
            RNG_SEED + 20000 + ratio_index,
        )
        cutoff_rows.append({key: value for key, value in row.items() if not key.startswith("_")})
    write_csv(
        OUTPUT_DIR / "filtered_channel_parameter_results.csv",
        list(cutoff_rows[0].keys()),
        cutoff_rows,
    )

    figure, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True, sharey=True)
    for row_index, channel_model in enumerate(("AWGN only", "AWGN + low-pass")):
        for column_index, scheme in enumerate(("BPSK", "QPSK")):
            axis = axes[row_index, column_index]
            for code in ("None", "Hamming (7,4)"):
                selected = [
                    row
                    for row in rows
                    if row["channel_model"] == channel_model
                    and row["scheme"] == scheme
                    and row["channel_code"] == code
                ]
                axis.semilogy(
                    [row["ebn0_db"] for row in selected],
                    [max(row["decoded_source_ber"], 1 / len(source_bits)) for row in selected],
                    marker="o",
                    label=code,
                )
            axis.set_title(f"{scheme} | {channel_model}")
            axis.set_xlabel("Eb/N0 (dB)")
            axis.set_ylabel("Decoded source BER")
            axis.grid(True, which="both", alpha=0.3)
            axis.legend()
    figure.suptitle("BPSK/QPSK and Channel-Coding Performance")
    figure.tight_layout()
    figure.savefig(PLOT_DIR / "05_modulation_and_channel_code_ber.png", dpi=160)
    plt.close(figure)
    return rows, cutoff_rows


def save_end_to_end(
    huffman_codebook: dict[str, str],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    source_bits = np.fromiter(
        (int(bit) for bit in encode_symbols(SAMPLE_MESSAGE, huffman_codebook)),
        dtype=np.uint8,
    )
    settings = {
        "application": "Remote environmental monitoring status transmission",
        "source_sequence_length_states": len(SAMPLE_MESSAGE),
        "source_symbols": len(SYMBOLS),
        "source_fixed_width_payload_bits": SOURCE_BITS,
        "source_coding": "Huffman",
        "channel_coding": "Hamming (7,4)",
        "modulation": "QPSK",
        "channel_model": "AWGN + low-pass",
        "bandwidth_hz_for_capacity_analysis": 10_000,
        "received_snr_db_for_capacity_analysis": 12.0,
        "modulation_ebn0_db": 12.0,
        "cutoff_symbol_rate_ratio": 1.5,
        "symbol_rate_symbols_per_second": 1000,
        "random_seed": RNG_SEED + 30000,
    }
    channel_bits, channel_metadata = channel_encode(source_bits, "Hamming (7,4)")
    qpsk_symbols, qpsk_metadata = modulate(channel_bits, "QPSK")
    received_symbols, tx_waveform, rx_waveform = pass_modulated_channel(
        qpsk_symbols,
        "QPSK",
        settings["modulation_ebn0_db"],
        settings["channel_model"],
        settings["cutoff_symbol_rate_ratio"],
        np.random.default_rng(settings["random_seed"]),
    )
    received_bits = demodulate(received_symbols, "QPSK", qpsk_metadata)
    decoded_source_bits, diagnostics = channel_decode(
        received_bits, "Hamming (7,4)", channel_metadata
    )
    recovered_message = decode_prefix_bits(
        binary_string(decoded_source_bits), huffman_codebook
    )
    coded_ber = bit_error_rate(channel_bits, received_bits)
    source_ber = bit_error_rate(source_bits, decoded_source_bits)
    recovered_correctly = recovered_message == SAMPLE_MESSAGE
    if not recovered_correctly:
        raise AssertionError("End-to-end simulation failed to reconstruct the source message.")

    duration_seconds = len(qpsk_symbols) / settings["symbol_rate_symbols_per_second"]
    info_throughput = SOURCE_BITS / duration_seconds
    capacity = capacity_bps(
        settings["bandwidth_hz_for_capacity_analysis"],
        settings["received_snr_db_for_capacity_analysis"],
    )
    result = {
        **settings,
        "source_huffman_bits": len(source_bits),
        "channel_coded_bits": len(channel_bits),
        "qpsk_symbols": len(qpsk_symbols),
        "qpsk_bits_per_symbol": 2,
        "hamming_code_rate": len(source_bits) / len(channel_bits),
        "coded_stream_ber": coded_ber,
        "decoded_source_ber": source_ber,
        "hamming_codewords_corrected": diagnostics["corrected_codewords"],
        "recovered_message_matches": recovered_correctly,
        "capacity_bps_at_capacity_settings": capacity,
        "simulated_information_throughput_bps": info_throughput,
        "transmission_duration_seconds": duration_seconds,
        "source_message": SAMPLE_MESSAGE,
        "recovered_message": recovered_message,
    }
    write_csv(
        OUTPUT_DIR / "end_to_end_results.csv",
        list(result.keys()),
        [result],
    )

    modulation_rows = []
    for scheme in ("BPSK", "QPSK"):
        coded, metadata = channel_encode(source_bits, "Hamming (7,4)")
        symbols, mod_metadata = modulate(coded, scheme)
        rng = np.random.default_rng(RNG_SEED + 30010)
        rx, _, _ = pass_modulated_channel(
            symbols,
            scheme,
            12.0,
            "AWGN + low-pass",
            1.5,
            rng,
        )
        demodulated = demodulate(rx, scheme, mod_metadata)
        decoded, _ = channel_decode(demodulated, "Hamming (7,4)", metadata)
        recovered = decode_prefix_bits(binary_string(decoded), huffman_codebook)
        modulation_rows.append(
            {
                "scheme": scheme,
                "ebn0_db": 12.0,
                "channel_model": "AWGN + low-pass",
                "cutoff_symbol_rate_ratio": 1.5,
                "bits_per_symbol": mod_metadata["bits_per_symbol"],
                "transmitted_symbols": len(symbols),
                "coded_bit_ber": bit_error_rate(coded, demodulated),
                "decoded_source_ber": bit_error_rate(source_bits, decoded),
                "message_recovered": recovered == SAMPLE_MESSAGE,
                "information_throughput_bps": SOURCE_BITS / (
                    len(symbols) / settings["symbol_rate_symbols_per_second"]
                ),
            }
        )
    write_csv(
        OUTPUT_DIR / "bpsk_qpsk_end_to_end_comparison.csv",
        list(modulation_rows[0].keys()),
        modulation_rows,
    )

    figure, axes = plt.subplots(2, 2, figsize=(13, 9))
    sample_count = min(12 * 8, len(tx_waveform))
    sample_time_us = np.arange(sample_count) / (
        settings["symbol_rate_symbols_per_second"] * 8
    ) * 1e6
    axes[0, 0].plot(sample_time_us, np.real(tx_waveform[:sample_count]), label="Transmitted")
    axes[0, 0].plot(sample_time_us, np.real(rx_waveform[:sample_count]), label="After low-pass")
    axes[0, 0].set_title("QPSK Baseband Waveform")
    axes[0, 0].set_xlabel("Time (µs)")
    axes[0, 0].set_ylabel("In-phase amplitude")
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 1].scatter(received_symbols.real, received_symbols.imag, s=12, alpha=0.7)
    axes[0, 1].axhline(0, color="black", linewidth=0.7)
    axes[0, 1].axvline(0, color="black", linewidth=0.7)
    axes[0, 1].set_title("Received QPSK Constellation")
    axes[0, 1].set_xlabel("In-phase")
    axes[0, 1].set_ylabel("Quadrature")
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].axis("equal")

    coded_display = channel_bits[:80]
    received_display = received_bits[:80]
    axes[1, 0].step(np.arange(len(coded_display)), coded_display, where="mid", label="Transmitted coded bits")
    axes[1, 0].step(np.arange(len(received_display)), received_display + 1.3, where="mid", label="Received bits (offset)")
    axes[1, 0].set_title("First 80 Channel Bits")
    axes[1, 0].set_xlabel("Bit index")
    axes[1, 0].set_ylabel("Bit value (offset for visibility)")
    axes[1, 0].legend(fontsize=8)
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 1].axis("off")
    axes[1, 1].text(
        0.02,
        0.96,
        "\n".join(
            (
                "END-TO-END RESULTS",
                f"Original states: {len(SAMPLE_MESSAGE)}",
                f"Fixed-width source payload: {SOURCE_BITS} bits",
                f"Huffman source bits: {len(source_bits)}",
                f"Hamming-coded bits: {len(channel_bits)}",
                f"QPSK symbols: {len(qpsk_symbols)}",
                f"Eb/N0: {settings['modulation_ebn0_db']:.1f} dB",
                f"Cutoff/symbol-rate ratio: {settings['cutoff_symbol_rate_ratio']:.2f}",
                f"Coded BER: {coded_ber:.6f}",
                f"Decoded source BER: {source_ber:.6f}",
                f"Message recovered: {recovered_correctly}",
                f"Info throughput: {info_throughput:.1f} bit/s",
                f"Shannon capacity at 10 kHz, 12 dB: {capacity/1000:.2f} kb/s",
            )
        ),
        va="top",
        family="monospace",
        fontsize=10,
    )
    figure.suptitle("Remote Monitoring Message: Huffman → Hamming → QPSK → Channel → Decode")
    figure.tight_layout()
    figure.savefig(PLOT_DIR / "06_end_to_end_results.png", dpi=160)
    plt.close(figure)
    return result, modulation_rows


def write_report(
    entropy_rows: list[dict[str, Any]],
    capacity_rows: list[dict[str, Any]],
    comparison_rows: list[dict[str, Any]],
    codebook_rows: list[dict[str, Any]],
    channel_rows: list[dict[str, Any]],
    modulation_rows: list[dict[str, Any]],
    cutoff_rows: list[dict[str, Any]],
    end_to_end: dict[str, Any],
) -> None:
    grouped_rows = [
        row
        for row in comparison_rows
        if row["dataset"] == "Grouped sensor states"
    ]
    main_source_table = "\n".join(
        f"| {row['technique']} | {row['encoded_bits']} | {row['average_bits_per_symbol']:.3f} | "
        f"{row['compression_ratio_reference_over_encoded']:.2f}:1 | "
        f"{row['saving_percent_vs_reference']:.1f}% |"
        for row in grouped_rows
    )
    codebook_table = "\n".join(
        f"| {row['symbol']} ({row['meaning']}) | {row['probability']:.2f} | "
        f"{row['huffman_code']} | {row['shannon_fano_code']} |"
        for row in codebook_rows
        if row["dataset"] == "Grouped sensor states"
    )
    entropy_table = "\n".join(
        f"| {row['distribution']} | {row['p_N']:.2f}, {row['p_W']:.2f}, {row['p_A']:.2f}, {row['p_F']:.2f} | "
        f"{row['entropy_bits_per_symbol']:.4f} | {row['normalized_redundancy_percent']:.2f}% |"
        for row in entropy_rows
    )
    capacity_table = "\n".join(
        f"| {row['bandwidth_hz']/1000:g} | {row['snr_db']:.2f} | {row['capacity_kbps']:.3f} |"
        for row in capacity_rows
        if row["snr_db"] in (-0.93, 12.0)
    )
    channel_at_15 = [
        row for row in channel_rows if row["channel_bit_flip_probability"] == 0.15
    ]
    channel_table = "\n".join(
        f"| {row['technique']} | {row['transmitted_bits_average']:.0f} | {row['code_rate']:.3f} | "
        f"{row['uncoded_reference_ber']:.4f} | {row['decoded_information_ber_average']:.4f} |"
        for row in channel_at_15
    )
    modulation_table = "\n".join(
        f"| {row['scheme']} | {row['bits_per_symbol']} | {row['transmitted_symbols']} | "
        f"{row['coded_bit_ber']:.4f} | {row['decoded_source_ber']:.4f} | "
        f"{row['information_throughput_bps']:.1f} | {row['message_recovered']} |"
        for row in modulation_rows
    )
    grouped_rle = next(
        row for row in comparison_rows
        if row["dataset"] == "Grouped sensor states" and row["technique"] == "RLE"
    )
    shuffled_rle = next(
        row for row in comparison_rows
        if row["dataset"] == "Shuffled same histogram" and row["technique"] == "RLE"
    )
    pcm_rows = [row for row in comparison_rows if row["technique"].startswith("PCM")]
    pcm_table = "\n".join(
        f"| {row['technique']} | {row['encoded_bits']} | {row['quantization_levels']} | "
        f"{row['mean_squared_quantization_error_celsius_squared']:.5f} |"
        for row in pcm_rows
    )
    cutoff_table = "\n".join(
        f"| {row['cutoff_symbol_rate_ratio']:.2f} | {row['coded_stream_ber']:.4f} | "
        f"{row['decoded_source_ber']:.4f} | {row['link_success']} |"
        for row in cutoff_rows
    )
    report = f"""# Performance Task: Design and Analysis of a Remote Environmental Monitoring Link

## Objective

Design, simulate, and evaluate a wireless digital communication link that sends environmental-monitoring status symbols from a remote station to a control center. The study examines source entropy, source coding, channel capacity, error-control coding, modulation, channel conditions, and end-to-end message recovery.

## 1. Scenario, source, and requirements

The application is a remote environmental-monitoring system. Each sample is quantized to one of four status symbols: **N** (normal), **W** (warning), **A** (alert), or **F** (fault). The reproducible 100-symbol source uses counts N=70, W=20, A=7, F=3. The simulation tests both a grouped sequence (to model intervals of stable conditions) and a shuffled sequence with the same histogram (to isolate the effect of symbol order on RLE).

Design targets are: deliver at least 1,000 payload bit/s; recover the final status sequence exactly in the selected operating case; evaluate a nominal 10 kHz channel; and compare reliability under AWGN and a filtered baseband channel. These are design targets/settings, not results measured from a deployed radio.

The source-coding comparisons use the four categorical symbols. PCM is separately applied to 100 temperature samples in the 20–40 °C range because PCM represents quantized numeric samples rather than the categorical symbol labels.

## 2. Entropy and source redundancy

For four symbols, the maximum entropy is Hmax=log2(4)=2 bits/symbol. Entropy is calculated as H=-sum(p_i log2(p_i)); normalized redundancy is 1-H/Hmax.

| Distribution | P(N), P(W), P(A), P(F) | Entropy (bits/symbol) | Normalized redundancy |
|---|---|---:|---:|
{entropy_table}

The monitoring baseline has entropy {entropy_rows[0]['entropy_bits_per_symbol']:.4f} bits/symbol. The highly skewed distribution is more predictable and has higher redundancy. The uniform source reaches maximum entropy and offers no compression opportunity from unequal symbol probabilities alone.

## 3. Channel bandwidth and Shannon capacity

The Shannon capacity calculation uses C=B log2(1+SNR), with SNR converted from dB to a linear power ratio. The table shows the measured baseline (10 kHz, -0.93 dB) and the selected 12 dB design SNR across the evaluated bandwidths.

| Bandwidth (kHz) | SNR (dB) | Capacity (kb/s) |
|---:|---:|---:|
{capacity_table}

At 10 kHz and -0.93 dB, the formula gives {capacity_bps(10000, -0.93)/1000:.3f} kb/s. The lab document reports 8.532 kb/s for this case; the small difference is consistent with the displayed SNR being rounded to two decimal places. At the final design's 10 kHz and 12 dB capacity-analysis setting, capacity is {end_to_end['capacity_bps_at_capacity_settings']/1000:.3f} kb/s. The selected 1 kb/s payload target is below both theoretical capacities. Capacity is an upper bound and does not guarantee error-free delivery.

The spectrum experiment varies signal level (-10, 0, and 10 dB RMS), noise level (-20, -10, and 0 dB RMS), white versus pink noise, low-pass cutoff (2 kHz and 14 kHz), and filter order (2, 4, and 6). A lower cutoff removes more high-frequency content; a higher-order low-pass filter has a sharper transition. The resulting spectra, measured SNRs, and capacity estimates are in `signal_noise_level_results.csv`, `spectrum_filter_results.csv`, Figure 02, and Figure 02a.

## 4. Source-coding comparison

The grouped source contains {len(SOURCE_SEQUENCE)} states and has a {SOURCE_BITS}-bit fixed-width reference (2 bits/state). The following results are generated from the same sequence:

| Technique | Encoded bits | Average bits/state | Fixed-width ratio | Saving vs fixed |
|---|---:|---:|---:|---:|
{main_source_table}

The generated Huffman and Shannon–Fano codebooks are:

| Symbol | Probability | Huffman | Shannon–Fano |
|---|---:|---:|---:|
{codebook_table}

The grouped source yields {grouped_rle['encoded_bits']} RLE bits, while shuffling the same symbol counts yields {shuffled_rle['encoded_bits']} RLE bits. This demonstrates that RLE depends on consecutive runs, whereas Huffman and Shannon–Fano depend on symbol probabilities. The full bitstreams and additional sequence-length/alphabet-size comparisons are in `encoded_bitstreams.txt` and `source_parameter_sweep.csv`.

PCM results for the temperature samples are:

| PCM setting | Encoded bits | Quantization levels | Mean squared error (°C²) |
|---|---:|---:|---:|
{pcm_table}

Increasing PCM bit depth increases the bitstream length while reducing quantization error. PCM is therefore a fidelity-versus-rate trade-off, not a lossless compressor for the original analog temperature values.

## 5. Channel coding and error control

A binary symmetric channel independently flips bits with probability p. Four channel-coding methods are compared over the same 4,096-bit information length, with four reproducible random trials per probability. At p=0.15:

| Technique | Transmitted bits (average) | Code rate | Uncoded reference BER | Decoded information BER |
|---|---:|---:|---:|---:|
{channel_table}

Repetition coding uses majority voting but has high overhead. Hamming (7,4) corrects single-bit errors per codeword. Convolutional coding uses a rate-1/2, constraint-length-3 encoder with generator polynomials (7,5) and Viterbi decoding. CRC-4 uses polynomial x^4+x+1 to detect errors; it does not correct a corrupted payload, so a failed check requires retransmission or another recovery mechanism. Results at p=0, 0.01, 0.05, and 0.25 are recorded in `channel_coding_results.csv`.

In this particular p=0.15 sweep, repetition and Hamming reduce decoded BER relative to the uncoded reference, while CRC-4 flags all four corrupted trials and convolutional decoding does not improve the average BER. These are finite seeded simulation results for the selected hard-decision model; they should not be generalized to every code configuration or channel.

## 6. End-to-end digital communication

The processing sequence is:

`Monitoring states → Huffman encoding → Hamming (7,4) → BPSK/QPSK → AWGN or AWGN + low-pass → demodulation → channel decoding → Huffman decoding → recovered states`

The final configuration uses Huffman coding, Hamming (7,4), QPSK, a 1.5 cutoff-to-symbol-rate ratio, 12 dB Eb/N0, and a 1,000-symbol/s rate. The selected run carried {SOURCE_BITS} fixed-width payload bits as {end_to_end['source_huffman_bits']} Huffman bits, {end_to_end['channel_coded_bits']} channel-coded bits, and {end_to_end['qpsk_symbols']} QPSK symbols. It measured coded BER {end_to_end['coded_stream_ber']:.6f}, decoded source BER {end_to_end['decoded_source_ber']:.6f}, and exact message recovery: **{end_to_end['recovered_message_matches']}**. Effective original-payload throughput was {end_to_end['simulated_information_throughput_bps']:.1f} bit/s.

The matched BPSK/QPSK comparison at 12 dB is:

| Modulation | Bits/symbol | Symbols | Coded BER | Decoded source BER | Payload throughput (bit/s) | Recovered |
|---|---:|---:|---:|---:|---:|---|
{modulation_table}

At equal Eb/N0, ideal BPSK and Gray-coded QPSK have comparable bit-error performance; QPSK carries two bits per symbol and can therefore deliver more payload per symbol interval. In the selected run, QPSK meets the 1 kb/s target while BPSK does not. Finite simulation results may differ slightly. The measured BER curves compare uncoded and Hamming-coded transmission over AWGN-only and filtered channels at Eb/N0 values from -2 to 12 dB.

The low-pass cutoff investigation gives:

| Cutoff / symbol rate | Coded-stream BER | Decoded-source BER | Link success |
|---:|---:|---:|---|
{cutoff_table}

## 7. Parameter investigation and trade-offs

The generated parameter tables vary source probabilities, source length, alphabet size, PCM bits/sample, channel bit-flip probability, modulation, Eb/N0, and low-pass cutoff ratio. The most influential observed factors are:

1. **Probability distribution:** concentration on normal states lowers entropy and improves variable-length coding efficiency.
2. **Run structure:** grouped readings make RLE compact; shuffling the same counts can make RLE much larger.
3. **Channel errors:** increasing bit-flip probability raises BER; coding adds transmission overhead but can reduce decoded BER.
4. **Eb/N0 and modulation:** higher Eb/N0 improves symbol decisions. QPSK increases bits per symbol; the BER curves show its measured reliability under matched conditions.
5. **Filter cutoff:** a narrow low-pass response removes useful transitions and can introduce inter-symbol interference; the selected wider cutoff ratio is checked by the decoded BER and recovery flag.
6. **PCM resolution:** more bits/sample improve quantization accuracy but increase the data rate.

## 8. Final evaluation, recommendations, and conclusion

The selected Huffman–Hamming–QPSK design is appropriate for the generated status source because Huffman coding reduces the source representation, Hamming provides single-error correction, and QPSK improves spectral efficiency. The final script validates that the complete source sequence is recovered exactly under the stated operating settings. The design's theoretical capacity exceeds the target payload rate, while the achieved throughput and BER are measured separately in the end-to-end simulation.

For a practical deployment, use CRC in addition to error-correcting coding to detect residual errors, provide retransmission for failed checks, collect longer field traces to estimate realistic state probabilities, and test channel conditions that include fading and synchronization errors. The simulation is a reproducible teaching model, not a substitute for a calibrated radio link.

## Figures and generated deliverables

The `plots` folder contains entropy/capacity, signal/noise-level sweeps, signal/noise spectra, source-coding comparison, channel-coding BER, modulation BER, and end-to-end waveform/constellation figures. The CSV files contain the numeric results behind each figure; `source_codebooks.csv` and `encoded_bitstreams.txt` provide codewords and bitstream evidence. All stochastic simulations use fixed seeds for reproducibility.
"""
    (OUTPUT_DIR / "performance_task_report.md").write_text(report, encoding="utf-8")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    datasets = generate_source_datasets()

    entropy_rows, capacity_rows = save_entropy_and_capacity()
    spectrum_rows = save_spectrum_analysis()
    comparison_rows, codebook_rows, _ = save_source_coding(datasets)
    source_parameter_rows = save_source_parameter_sweep(datasets)
    channel_rows = save_channel_coding_sweep()
    modulation_rows, cutoff_rows = save_modulation_sweeps(
        datasets,
        make_huffman_codebook(distribution_for(SOURCE_SEQUENCE)),
    )
    end_to_end, bpsk_qpsk_rows = save_end_to_end(
        make_huffman_codebook(distribution_for(SOURCE_SEQUENCE))
    )
    write_report(
        entropy_rows,
        capacity_rows,
        comparison_rows,
        codebook_rows,
        channel_rows,
        bpsk_qpsk_rows,
        cutoff_rows,
        end_to_end,
    )
    traceability = [
        {"requirement": "Scenario and source probabilities", "evidence": "performance_task_report.md; entropy_probability_results.csv"},
        {"requirement": "Entropy, redundancy, spectra, channel response, capacity", "evidence": "entropy_probability_results.csv; channel_capacity_results.csv; signal_noise_level_results.csv; spectrum_filter_results.csv; plots/01_entropy_and_capacity.png; plots/02_signal_noise_channel_spectra.png; plots/02a_signal_noise_level_sweep.png"},
        {"requirement": "Three or more source-coding methods and codebooks", "evidence": "source_coding_comparison.csv; source_codebooks.csv; encoded_bitstreams.txt"},
        {"requirement": "Two or more channel-coding methods, BER, overhead", "evidence": "channel_coding_results.csv; plots/04_channel_coding_ber.png"},
        {"requirement": "End-to-end coding, modulation, channel, decoding and recovery", "evidence": "end_to_end_results.csv; bpsk_qpsk_end_to_end_comparison.csv; plots/06_end_to_end_results.png"},
        {"requirement": "At least four varied parameters", "evidence": "source_parameter_sweep.csv; channel_coding_results.csv; modulation_ber_results.csv; filtered_channel_parameter_results.csv"},
        {"requirement": "Final design, evaluation and recommendations", "evidence": "performance_task_report.md"},
        {"requirement": "Plots and simulation results", "evidence": "plots/*.png; CSV files"},
    ]
    write_csv(
        OUTPUT_DIR / "requirements_traceability.csv",
        list(traceability[0].keys()),
        traceability,
    )
    summary = {
        "output_directory": str(OUTPUT_DIR),
        "source_symbols": len(SOURCE_SEQUENCE),
        "source_symbol_counts": SOURCE_COUNTS,
        "source_fixed_width_bits": SOURCE_BITS,
        "end_to_end": end_to_end,
        "files": sorted(
            str(path.relative_to(OUTPUT_DIR))
            for path in OUTPUT_DIR.rglob("*")
            if path.is_file()
        ),
    }
    (OUTPUT_DIR / "run_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("Act 3 performance task generated.")
    print(f"Output directory: {OUTPUT_DIR}")
    print(
        f"End-to-end: recovered={end_to_end['recovered_message_matches']}, "
        f"decoded BER={end_to_end['decoded_source_ber']:.6f}, "
        f"throughput={end_to_end['simulated_information_throughput_bps']:.1f} bit/s"
    )
    print(f"Figures: {len(list(PLOT_DIR.glob('*.png')))}")
    print(f"Data/report files: {len(list(OUTPUT_DIR.glob('*')))} top-level items")


if __name__ == "__main__":
    main()
