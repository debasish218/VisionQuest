# Evaluation

The benchmark uses four short clips and one shared question about handshakes. `dataset.json` records the source checksums, trim intervals, labels, attribution, and sparse hand-labelled person boxes. The script downloads originals and generates silent MP4 excerpts. The fourth case applies a visible occluder to the summit excerpt. Where footage or derivatives are shared, retain the source attribution and relevant footage license.

| Source | Attribution | License |
| --- | --- | --- |
| Handshake | Thomas Edison Company | Public domain. [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Handshake.webm) |
| HandWaveExample | NMu11er | CC BY-SA 4.0. [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:HandWaveExample.webm) |
| Bilaterale tra Matteo Renzi e Angela Merke | Palazzo Chigi | CC BY 3.0. [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Bilaterale_tra_Matteo_Renzi_e_Angela_Merke-G7_4-5_giugno_2014.webm) |

Ground-truth boundaries were annotated from source frames. The occlusion label describes the visible evidence, while the original unmasked interaction remains a positive example. These four cases provide a reproducible functional benchmark. Broader performance and generalization require additional independently labelled scenes, cameras, and interactions.

The runner reports exact status accuracy, positive-class precision, recall and F1, and false-positive and missed-positive rates. An abstention on a positive is a miss. An abstention on a negative is counted separately from both a true negative and a false positive. Temporal IoU assigns zero to missed ground-truth intervals. Start-time error is reported for overlapping matches. Tracking IDF1 uses the sparse annotated wave frames, an IoU threshold of 0.5, and global assignment of predicted and ground-truth identities.

Query wall time includes feature extraction when needed. The report also shows measured uncached preprocessing and computes query time excluding those runs. Dedicated backend profiles force recomputation on the same clips. A GPU-requested profile that reports CPU as the effective device is a CPU fallback. Resource metrics use API-process RSS and CPU time and may miss peaks between samples. Pass `--ollama-pid` to include the local Ollama server and its active inference runners. Combined RSS may count shared pages more than once. Cloud token and cost fields rely on provider metadata and the configured rates.

Use a fresh `data_dir` to reproduce a cold-cache run. Reusing a directory measures warm-cache query behavior, including cached provider responses. Within a multi-mode run, hybrid may reuse CV features already computed for the same case. Backend exports must exist for the chosen resolution before profiling them.

## CPU backend run

The [measured CPU report](measured-backends.json) profiles YOLO11n and ByteTrack at 640-pixel input on the Intel Core i5-1235U with four inference threads. Throughput includes decoding, model setup, inference, tracking and database writes. PyTorch uses a batch size of four. The exported backends use batch one.

| Requested backend | Frames processed per second across all four clips |
| --- | ---: |
| PyTorch CPU | 18.02 |
| ONNX Runtime CPU | 16.88 |
| OpenVINO CPU | 11.78 |

The OpenVINO GPU requests fell back to CPU. Actual integrated-GPU throughput is unmeasured. Sparse tracking IDF1 was 1.00 on the three annotated waving frames for all three CPU backends. The result applies to those frames only.

## Three-mode run

The [measured mode report](measured-modes.json) uses Python 3.11.18 and a local CPU-only Ollama 0.40.21 server. Each mode answered the same handshake question on the four clips. The local modes used Gemma 3 4B and the hybrid mode used Qwen3 4B for planning. The configured contact sheets contained up to five frames per window.

| Mode | Correct case labels | Mean end-to-end time | Mean temporal IoU on labelled positives |
| --- | ---: | ---: | ---: |
| Computer vision | 3 of 4 | 4.7 s | 0.29 |
| VLM | 3 of 4 | 55.3 s | 0.63 |
| Hybrid | 2 of 4 | 87.9 s | 0.29 |

CV missed the historical handshake. Both local model modes detected it and also asserted a handshake in the deliberately occluded case. Hybrid additionally misclassified the waving clip and spent 170.2 seconds evaluating its three retrieved candidates. That clip accounted for the largest measured combined application and Ollama RSS at 4.93 GiB. A point-only match on the historical clip gave hybrid a zero temporal IoU for that case despite a correct positive verdict.
