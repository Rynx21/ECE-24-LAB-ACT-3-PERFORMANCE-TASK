# Performance Task: Design and Analysis of a Remote Environmental Monitoring Link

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
| Monitoring baseline | 0.70, 0.20, 0.07, 0.03 | 1.2449 | 37.75% |
| Highly skewed | 0.90, 0.05, 0.03, 0.02 | 0.6175 | 69.12% |
| Uniform | 0.25, 0.25, 0.25, 0.25 | 2.0000 | 0.00% |

The monitoring baseline has entropy 1.2449 bits/symbol. The highly skewed distribution is more predictable and has higher redundancy. The uniform source reaches maximum entropy and offers no compression opportunity from unequal symbol probabilities alone.

## 3. Channel bandwidth and Shannon capacity

The Shannon capacity calculation uses C=B log2(1+SNR), with SNR converted from dB to a linear power ratio. The table shows the measured baseline (10 kHz, -0.93 dB) and the selected 12 dB design SNR across the evaluated bandwidths.

| Bandwidth (kHz) | SNR (dB) | Capacity (kb/s) |
|---:|---:|---:|
| 5 | -0.93 | 4.269 |
| 5 | 12.00 | 20.373 |
| 10 | -0.93 | 8.538 |
| 10 | 12.00 | 40.746 |
| 20 | -0.93 | 17.076 |
| 20 | 12.00 | 81.492 |

At 10 kHz and -0.93 dB, the formula gives 8.538 kb/s. The lab document reports 8.532 kb/s for this case; the small difference is consistent with the displayed SNR being rounded to two decimal places. At the final design's 10 kHz and 12 dB capacity-analysis setting, capacity is 40.746 kb/s. The selected 1 kb/s payload target is below both theoretical capacities. Capacity is an upper bound and does not guarantee error-free delivery.

The spectrum experiment varies signal level (-10, 0, and 10 dB RMS), noise level (-20, -10, and 0 dB RMS), white versus pink noise, low-pass cutoff (2 kHz and 14 kHz), and filter order (2, 4, and 6). A lower cutoff removes more high-frequency content; a higher-order low-pass filter has a sharper transition. The resulting spectra, measured SNRs, and capacity estimates are in `signal_noise_level_results.csv`, `spectrum_filter_results.csv`, Figure 02, and Figure 02a.

## 4. Source-coding comparison

The grouped source contains 100 states and has a 200-bit fixed-width reference (2 bits/state). The following results are generated from the same sequence:

| Technique | Encoded bits | Average bits/state | Fixed-width ratio | Saving vs fixed |
|---|---:|---:|---:|---:|
| Fixed-width | 200 | 2.000 | 1.00:1 | 0.0% |
| RLE | 36 | 0.360 | 5.56:1 | 82.0% |
| Huffman | 140 | 1.400 | 1.43:1 | 30.0% |
| Shannon-Fano | 140 | 1.400 | 1.43:1 | 30.0% |

The generated Huffman and Shannon–Fano codebooks are:

| Symbol | Probability | Huffman | Shannon–Fano |
|---|---:|---:|---:|
| N (Normal) | 0.70 | 1 | 0 |
| W (Warning) | 0.20 | 01 | 10 |
| A (Alert) | 0.07 | 001 | 110 |
| F (Fault) | 0.03 | 000 | 111 |

The grouped source yields 36 RLE bits, while shuffling the same symbol counts yields 396 RLE bits. This demonstrates that RLE depends on consecutive runs, whereas Huffman and Shannon–Fano depend on symbol probabilities. The full bitstreams and additional sequence-length/alphabet-size comparisons are in `encoded_bitstreams.txt` and `source_parameter_sweep.csv`.

PCM results for the temperature samples are:

| PCM setting | Encoded bits | Quantization levels | Mean squared error (°C²) |
|---|---:|---:|---:|
| PCM 2-bit | 200 | 4 | 2.19276 |
| PCM 4-bit | 400 | 16 | 0.13986 |
| PCM 8-bit | 800 | 256 | 0.00054 |

Increasing PCM bit depth increases the bitstream length while reducing quantization error. PCM is therefore a fidelity-versus-rate trade-off, not a lossless compressor for the original analog temperature values.

## 5. Channel coding and error control

A binary symmetric channel independently flips bits with probability p. Four channel-coding methods are compared over the same 4,096-bit information length, with four reproducible random trials per probability. At p=0.15:

| Technique | Transmitted bits (average) | Code rate | Uncoded reference BER | Decoded information BER |
|---|---:|---:|---:|---:|
| Repetition (3) | 12288 | 0.333 | 0.1491 | 0.0608 |
| Hamming (7,4) | 7168 | 0.571 | 0.1491 | 0.1264 |
| CRC-4 | 4100 | 0.999 | 0.1491 | 0.1547 |
| Convolutional (7,5) | 8196 | 0.500 | 0.1491 | 0.1587 |

Repetition coding uses majority voting but has high overhead. Hamming (7,4) corrects single-bit errors per codeword. Convolutional coding uses a rate-1/2, constraint-length-3 encoder with generator polynomials (7,5) and Viterbi decoding. CRC-4 uses polynomial x^4+x+1 to detect errors; it does not correct a corrupted payload, so a failed check requires retransmission or another recovery mechanism. Results at p=0, 0.01, 0.05, and 0.25 are recorded in `channel_coding_results.csv`.

In this particular p=0.15 sweep, repetition and Hamming reduce decoded BER relative to the uncoded reference, while CRC-4 flags all four corrupted trials and convolutional decoding does not improve the average BER. These are finite seeded simulation results for the selected hard-decision model; they should not be generalized to every code configuration or channel.

## 6. End-to-end digital communication

The processing sequence is:

`Monitoring states → Huffman encoding → Hamming (7,4) → BPSK/QPSK → AWGN or AWGN + low-pass → demodulation → channel decoding → Huffman decoding → recovered states`

The final configuration uses Huffman coding, Hamming (7,4), QPSK, a 1.5 cutoff-to-symbol-rate ratio, 12 dB Eb/N0, and a 1,000-symbol/s rate. The selected run carried 200 fixed-width payload bits as 140 Huffman bits, 245 channel-coded bits, and 123 QPSK symbols. It measured coded BER 0.000000, decoded source BER 0.000000, and exact message recovery: **True**. Effective original-payload throughput was 1626.0 bit/s.

The matched BPSK/QPSK comparison at 12 dB is:

| Modulation | Bits/symbol | Symbols | Coded BER | Decoded source BER | Payload throughput (bit/s) | Recovered |
|---|---:|---:|---:|---:|---:|---|
| BPSK | 1 | 245 | 0.0000 | 0.0000 | 816.3 | True |
| QPSK | 2 | 123 | 0.0000 | 0.0000 | 1626.0 | True |

At equal Eb/N0, ideal BPSK and Gray-coded QPSK have comparable bit-error performance; QPSK carries two bits per symbol and can therefore deliver more payload per symbol interval. In the selected run, QPSK meets the 1 kb/s target while BPSK does not. Finite simulation results may differ slightly. The measured BER curves compare uncoded and Hamming-coded transmission over AWGN-only and filtered channels at Eb/N0 values from -2 to 12 dB.

The low-pass cutoff investigation gives:

| Cutoff / symbol rate | Coded-stream BER | Decoded-source BER | Link success |
|---:|---:|---:|---|
| 0.25 | 0.0454 | 0.0514 | False |
| 0.50 | 0.0000 | 0.0000 | True |
| 1.50 | 0.0000 | 0.0000 | True |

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
