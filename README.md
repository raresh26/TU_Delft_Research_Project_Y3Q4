# Efficient Auditory Coding Under Reverberation

This repository contains the code used for [TU Delft CSE3000 Research Project](https://github.com/TU-Delft-CSE/Research-Project?tab=readme-ov-file) - Efficient Auditory Coding Under Reverberation.

The project compares auditory dictionaries trained on clean TIMIT speech with dictionaries trained on naturally reverberant TIMIT recordings. The experiments investigate whether reverberation changes the learned kernel structure, whether reverberant speech requires less sparse reconstructions, and whether reverberation-trained kernels improve reconstruction quality.

## Project overview

The project is organized around three research questions:

- **RQ1:** How do auditory kernels trained on clean speech differ from kernels trained on naturally reverberant speech?
- **RQ2:** How does reverberation affect the number of Matching Pursuit activations required to reconstruct speech?
- **RQ3:** How do clean-trained and reverberation-trained kernels differ in objective and subjective reconstruction quality?

The sparse representation is based on auditory kernels and Matching Pursuit. A speech signal is reconstructed as a sum of shifted and scaled kernels. The number of selected kernel activations is used as a sparsity measure, while reconstruction quality is evaluated using SRR, STOI, PESQ, and subjective WebMUSHRA-style listening ratings.

The following directories are intentionally excluded from version control:

```text
.venv/
data_set/
csv_files/
plots/
trained_kernels/
```

These folders contain local environments, datasets, generated metadata, reconstructed audio, trained dictionaries, plots, and intermediate or final result files.

## Data availability

The raw datasets and generated audio files are not included in the repository.

In particular:

- **TIMIT** is not included because it is a licensed corpus.
- **Naturally reverberant recordings** are not included because they are derived from TIMIT utterances.
- **Artificially reverberant audio**, **reconstructed audio**, and **subjective listening-test audio** are generated locally and are not tracked.
- **Trained kernels** are stored as `.jld2` files under `trained_kernels/` and are excluded from Git.
- **CSV outputs** and **plots** are generated locally under `csv_files/` and `plots/`.

To reproduce the experiments, the expected local data folders and path lists must be recreated manually.

## Main pipeline

The repository is not a single-command pipeline. The experiments are organized by research question.

### Preprocessing

The preprocessing scripts prepare clean and recorded speech metadata and align/crop recorded reverberant utterances.

Relevant scripts:

| Script | Purpose |
| --- | --- |
| `src/preprocessing/reverb_TIMIT_preprocessing.py` | Resamples TIMIT recordings to the target sampling rate. |
| `src/preprocessing/preprocess_recorded_data_training.py` | Aligns recorded reverberant speech to clean utterances, crops the active speech region, keeps the reverberant tail, removes DC offset, and peak-normalizes the result. |
| `src/preprocessing/process_csv_recordings.py` | Helper script for processing recording metadata CSV files. |
| `create_matched_training_subset.py` | Creates a matched clean/reverberant training subset, for example one clean utterance matched to a corresponding naturally reverberant recording. |

### RQ1: Learned dictionary comparison

RQ1 compares clean-trained and reverberation-trained dictionaries in terms of kernel duration, spectral centroid, spectral spread, and waveform similarity.


Expected inputs:

- clean-trained `.jld2` dictionary;
- reverberation-trained `.jld2` dictionary.

Typical outputs:

- dictionary visualizations;
- kernel duration histogram;
- spectral centroid/spread scatter plot;
- dictionary similarity heatmap;
- CSV summaries of kernel features and dictionary similarities.

### RQ2: Sparsity under reverberation

RQ2 evaluates how many Matching Pursuit activations are needed to reconstruct clean and naturally reverberant speech.

The RQ2 reconstruction conditions are:

- clean input reconstructed with `D_clean`;
- clean input reconstructed with `D_reverb`;
- naturally reverberant input reconstructed with `D_clean`;
- naturally reverberant input reconstructed with `D_reverb`.

Typical outputs:

- reconstruction CSV files;
- activation-rate statistics;
- SRR statistics;
- activation-rate boxplots;
- SRR-versus-activation-rate plots.

### RQ3: Objective reconstruction quality

RQ3 objective evaluation compares reconstruction quality across clean, naturally reverberant, and artificially reverberant speech.


Metrics:

- **SRR:** signal-to-residual ratio, measuring waveform reconstruction fidelity;
- **STOI:** objective intelligibility estimate relative to clean speech;
- **PESQ:** objective perceptual speech quality estimate relative to clean speech.

Typical outputs:

- reconstructed audio;
- reconstruction result CSV files;
- SRR/STOI/PESQ metric summaries;
- objective metric plots.

### RQ3: Subjective listening-test material and analysis

Typical outputs:

- loudness-normalized listening-test audio;
- listening-set index CSV;
- participant-level summary tables;
- subjective rating plots;
- planned pairwise statistical comparisons.

## Generated outputs

The main generated outputs are written to folders excluded from Git:

```text
csv_files/
plots/
data_set/
trained_kernels/
```

Typical generated files include:

- manifests for RQ2 and RQ3;
- reconstruction result CSV files;
- objective metric CSV files;
- subjective rating summaries;
- reconstructed audio files;
- figures used in the report and poster.

## Reproducibility notes

To reproduce the full project, the following local resources are required:

1. A local copy of the TIMIT corpus.
2. Metadata linking clean TIMIT utterances to naturally reverberant recordings.
3. Trained clean and reverberation dictionaries stored as `.jld2` files.
4. Locally generated CSV manifests and output folders.
5. For subjective evaluation, the WebMUSHRA result CSV file.

The scripts use fixed random seeds where relevant, for example when selecting subsets or training with matched settings. However, because the datasets and trained kernels are not included in the repository, the repository should be understood as containing the analysis and experiment code rather than a fully self-contained reproducibility package.

## Notes on trained dictionaries

The experiments use two types of dictionaries:

- `D_clean`: trained on clean TIMIT speech;
- `D_reverb`: trained on naturally reverberant TIMIT speech.

For RQ1 and RQ2, a matched 1000-utterance dictionary pair was used. For RQ3, a larger dictionary pair trained on approximately 4500 clean and 4500 naturally reverberant utterances was used.

## Responsible use and data handling

Because the project uses TIMIT and TIMIT-derived recordings, the raw speech data and generated audio are not redistributed in this repository. The repository is intended to document the code and analysis pipeline while avoiding redistribution of licensed or derived speech material.

The subjective listening-test scripts are intended for research use. Listening-test outputs should be handled according to the consent procedure and data-management rules used for the project.

## Author

Andrei-Rares Patrut  
BSc Computer Science and Engineering  
Delft University of Technology  
CSE3000 Research Project

## Citation

If you use this repository, please cite it as:

```bibtex
@software{patrut_reverberation_auditory_kernels_2026,
  author       = {Patrut, Andrei-Rares},
  title        = {Efficient Auditory Coding Under Reverberation: Effects of Reverberation on Sparse Auditory Kernels Reconstructions of Speech},
  month        = {June},
  year         = {2026},
  url          = {https://gitlab.tudelft.nl/your-username/rp_efficient_auditory_coding_reverberation},
  note         = {Research project code repository for sparse auditory-kernel analysis of clean and reverberant speech}
}