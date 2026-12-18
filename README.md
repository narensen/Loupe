# The Loupe

The Loupe is a small convolutional mask head inserted into a timm Swin Transformer at the Stage-2 to Stage-3 boundary (28x28 tokens at 224 px). It predicts one sigmoid mask `M` and multiplies the Stage-2 features by it, trained with cross-entropy plus `lambda * mean(M)` (`lambda = 0.05` in v1) so the mask is pushed toward small regions.
The v1 model is `model.py` + `train.py`. The v2 code (`loupe_v2.py`, `train_v2.py`, `PROTOCOL.md`) adds ablation rows and a harness with a held-out validation split; no v2 results are committed.

## Architecture

```text
image 224x224
  -> patch embed -> Stage 1 (56x56) -> Stage 2 (28x28, C2 channels)
                                          |
                       LoupeModule: Conv3x3(C2 -> C2/4) -> ReLU -> Conv1x1 -> sigmoid = M (28x28x1)
                                          |
                              F2' = F2 * M      (element-wise, broadcast over channels)
                                          |
  -> Stage 3 (PatchMerging: concat 2x2 -> LayerNorm -> Linear) -> Stage 4 -> norm -> mean pool -> Linear(200)

loss = cross_entropy(logits, y) + 0.05 * mean(M)
```

| File | What it implements |
| --- | --- |
| [`model.py`](model.py) | v1 `SwinWithLoupe`: takes the Swin backbone apart, applies the mask after Stage 2, and calls `probe_transform` for inference-time probes. |
| [`train.py`](train.py) | v1 recipe: Lion, cosine schedule per epoch, RandAugment, batch 16, early stopping on loss; `data/test` is used as the validation loader. |
| [`loupe_v2.py`](loupe_v2.py) | v2 module: mask source (`s2`, `s1s2`, `s1`), multiplicative or residual gate, `premerge` or `postnorm` placement, optional CBAM head, optional learned alpha; `python loupe_v2.py` runs self-checks. |
| [`train_v2.py`](train_v2.py) | v2 harness: fixed split file, validation carved from train, checkpoint by validation accuracy, test evaluated only when `eval_test` is true, resume from `last.pth`, per-run records. |
| [`probe_v1.py`](probe_v1.py) | Inference-time probes of a trained v1 checkpoint (`none`, `no_erasure`, `no_contrast`, `gate_off`, `floor`) plus mask statistics. |
| [`PROTOCOL.md`](PROTOCOL.md) | Frozen v2 protocol (2026-10-13) and a table of where the v1 code differs from what arXiv v2 says. |

## Reported result

| Model | CUB-200-2011 accuracy |
| --- | --- |
| Swin-Base baseline | 85.40% |
| Swin-Loupe (v1) | 88.06% |

- **Baseline:** "identically-trained" Swin-Base, as stated in the previous README.
- **Hardware:** not recorded in the repo.
- **Seeds:** one run each; no seed is set in `train.py`.
- **Repro:** `python train.py` trains Swin-Loupe. There is no baseline training script in the repo, and no logs, checkpoints or result files are committed, so neither number can be checked from the repository.
- **Limitation:** `train.py` loads `data/test` as its validation set, and [`PROTOCOL.md`](PROTOCOL.md) records that v1 early-stopped on test loss and picked the checkpoint by highest test accuracy. The reported accuracy is therefore a test-set-selected number. v2 fixes this with `splits/cub_val_frac0.1_seed0.json` (600 validation images carved from the 5,994 training images).

<img width="600" height="486" alt="Mask contours from the v1 Swin-Loupe model" src="https://github.com/user-attachments/assets/df5bffef-f3fd-476e-b8af-b1eae645ec70" />

*Mask contours from the v1 Swin-Loupe model.*

## Quickstart

```bash
git clone https://github.com/narensen/Loupe && cd Loupe
pip install -r requirements.txt opencv-python      # pins torch 2.14.1, timm 1.0.30; visualize.py imports cv2
# CUB-200-2011 unpacked as ./CUB_200_2011, then:
python -c "from organize_files import organize_dataset; organize_dataset()"   # writes data/train, data/test
python train.py                                    # v1 Swin-Loupe, saves output/best_model.pth
```

v2 screen (needs a GPU for practical run times):

```bash
python loupe_v2.py                                                     # module self-checks, CPU is fine
python train_v2.py --config configs/screen_cub_swin_t.json --row baseline
python train_v2.py --config configs/screen_cub_swin_t.json --row A
python train_v2.py --config configs/screen_cub_swin_t.json --summarize results/screen_cub_swin_t
```

`loupe_colab.ipynb` runs the v2 Phase 1 screen on a Colab T4 and saves to Google Drive. Mask visualisation: `python visualize.py --weights output/best_model.pth --num_images 10` (writes `visualizations_contour/`).

## Core Guarantees & Known Limits

- **v2 keeps test out of selection.** Screens run with `eval_test: false`; test is evaluated at most once per final checkpoint. The split file is committed and the harness refuses to overwrite it.
- **v2 records provenance per run:** pretrained tag, timm/torch/Python versions, GPU, parameter overhead, sha256 of `loupe_v2.py` + `train_v2.py`, and GPU-hours.
- **The v1 `premerge` gate is partly cancelled by LayerNorm.** Stage 3 starts with PatchMerging, whose LayerNorm is scale-invariant, so a gate that is constant within a 2x2 merge group has almost no effect unless it is near zero. `loupe_v2.py` measures this: a uniform 0.3 gate before merging changes logits by 1.67e-4 relative, and a 2x2-constant gate in [0.3, 1] by 4.29e-05 (Swin-T, random init backbone, CPU run during this audit). The `postnorm` placement applies the gate after that LayerNorm.
- **Gate-off equals the backbone** in the v2 self-check for every ablation row (`gate_off==backbone True`).
- **Added parameters:** 83,041 for v1 on Swin-T (0.300%) and 0.170% on Swin-B, per `PROTOCOL.md`; the paper text's "< 0.1%" does not match.
- **CUB overlaps ImageNet,** as `PROTOCOL.md` notes. All rows share a backbone, so comparisons are controlled, but absolute accuracies inherit the overlap.

## Paper and citation

The README says the paper is "soon to be in arxiv"; the citation below lists IEEE INDICON 2025. No paper or preprint is linked in the repo.

```bibtex
@inproceedings{sengodan2025loupe,
  title={The Loupe: A Plug-and-Play Attention Module for Amplifying Discriminative Features in Vision Transformers},
  author={Sengodan, Naren},
  booktitle={Proceedings of the IEEE INDICON},
  year={2025}
}
```

## License

The README says MIT, but no `LICENSE` file is committed.
