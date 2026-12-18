# Changelog

All notable changes to this project are documented in this file.

## [Unreleased]

- Apple silicon: `deformer-separate` uses the Apple GPU (MPS) when there is no CUDA device.
- `DeFormer.set_low_memory()` runs attention and MLP layers in blocks at inference; `Separator` turns
  it on for MPS and CPU, where one DeFormer-M window otherwise needs a ~39 GB attention table.
- `--mps-bf16` / `DeFormer.mps_bf16`: opt-in bf16 body on the Apple GPU.

## [1.0.0]

Open source release.

- DeFormer training (supervised pretraining and adversarial fine-tuning), evaluation and inference code.
- Checkpoints on Hugging Face: the paper model `deformer_paper.pt` and its adversarial fine-tune
  `deformer_paper_adv.pt`, DeFormer-S `deformer_s.pt` and DeFormer-M `deformer_m.pt`.
