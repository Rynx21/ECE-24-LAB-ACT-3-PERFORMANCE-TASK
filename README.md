# Act 3 Performance Task

This project contains a reproducible Python simulation and report for a digital
communication link that sends remote environmental-monitoring status values.
The source has 100 categorical samples: 70 normal (N), 20 warning (W), 7 alert
(A), and 3 fault (F).

## Run the simulation

From the project root, create and activate a virtual environment, install the
dependencies, and run the script:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-act3-performance.txt
python Act3_Performance_Task.py
```

The script uses fixed random seeds for repeatable results. It writes the report,
tables, bitstreams, summary, and plots to
[`Act3_Performance_Task_Results/`](Act3_Performance_Task_Results/).

## Simulation coverage

- Source entropy and redundancy, Shannon channel capacity, signal/noise spectra,
  signal and noise level sweeps, and filter response.
- Source-coding comparisons: run-length encoding (RLE), Huffman,
  Shannon-Fano, and PCM.
- Channel-coding/error-control comparisons: repetition, Hamming (7,4),
  CRC-4, and convolutional coding with Viterbi decoding.
- BPSK and QPSK transmission over AWGN and filtered channels, BER sweeps, and
  end-to-end decoding and message-recovery checks.
- Parameter sweeps and a requirements-to-results traceability table.

The final example configuration uses Huffman source coding, Hamming (7,4)
channel coding, QPSK, 12 dB Eb/N0, and a 1,000-symbol/s rate. The generated
report records the measured simulation results and explains the assumptions;
these results are not measurements from a deployed radio.

## Key outputs

- [Performance task report](Act3_Performance_Task_Results/performance_task_report.md)
- [Plots](Act3_Performance_Task_Results/plots/)
- CSV result tables, codebooks, and encoded bitstreams in
  `Act3_Performance_Task_Results/`
- [Requirements traceability](Act3_Performance_Task_Results/requirements_traceability.csv)
- [Run summary](Act3_Performance_Task_Results/run_summary.json)

To reproduce the outputs, run the script again with the required packages
installed. Existing files in the results directory may be overwritten.
