# SyncOrd

This folder contains our implementation of the SyncOrd training pipeline and its six variants, on frozen backbone features.

| File | Content |
|---|---|
| `syncord.py` | The pipeline: encoder and classification phases, the plateau test, the rollback, the fallback, error-weighted encoder batches, the six variants (`VARIANTS`), the data split, and the evaluation. |
| `losses.py` | The classification loss (SLACE_prox) and the contrastive losses that SyncOrd trains the encoder with (SCOL, OCL, MMNP, ConOrd, and RnC). |
| `normalizers.json` | The fixed scales of the single-sync triggers for each dataset and backbone (`<dataset>@<backbone>`). |
| `requirements.txt` | The Python packages the code needs. |

## Pipeline

A small encoder (a two-layer MLP and a projection head) and a linear classifier are trained on frozen features. Training runs for 120 epochs and alternates two kinds of phases:

* In an **encoder phase**, only the encoder is trained, with the contrastive loss.
* In a **classification phase**, only the classifier is trained, with SLACE_prox.

A phase ends at the plateau of its signal, when the scaled change per epoch stays below ε for k consecutive epochs, or when the phase reaches its fallback length. The validation split is halved, and all signals and rollbacks read the first half.

At every switch, the encoder is rolled back to its highest validation ρ_emb so far. Multi-sync also rolls the classifier back to its best epoch on the current encoder, by validation AMAE, or by MAE on the balanced datasets (ICDAR-2021 and KonIQ-10k). In multi-sync, encoder batches are sampled with weight `1 + 4·|ŷ − y|/(K−1)` from the current classifier, and the last 10 epochs are always a classification phase. The reported model is the model at the end of training.

| Variant | Phases | Encoder trigger (ε, k) | Classification trigger (ε, k) | Fallback |
|---|---|---|---|---|
| `SW` Single-SyncOrd_W | One switch. | Weight trigger: change in spectral α (0.132, 2). | | The encoder phase lasts at most 90 epochs. |
| `SV` Single-SyncOrd_V | One switch. | Validation trigger: change in ρ_emb (0.047, 2). | | The encoder phase lasts at most 90 epochs. |
| `SF` Single-SyncOrd_F | One switch. | Fixed: the switch is at epoch 90. | | |
| `MW` Multi-SyncOrd_W | Alternating. | Weight trigger: change in spectral α (1.117, 5). | Weight trigger: change in spectral α (0.314, 4). | 30 epochs per phase at first, shrinking in later phases. |
| `MV` Multi-SyncOrd_V | Alternating. | Validation trigger: change in ρ_emb (0.374, 9). | Validation trigger: change in AMAE, or MAE on balanced data (0.812, 6). | 30 epochs per phase at first, shrinking in later phases. |
| `MF` Multi-SyncOrd_F | Alternating. | Fixed phases of 30 epochs, shrinking in later phases. | Fixed phases of 30 epochs, shrinking in later phases. | |

**Scaling of the trigger signal.** Single-sync divides the change by a fixed scale for each dataset and backbone (`normalizers.json`). Multi-sync divides it by the phase's own largest change over its epochs 2 to 5.

**Later phases.** In multi-sync, ε and k change with the phase index n (`eps_k` in `syncord.py`).

**Spectral α.** It is the mean Hill estimate of the power-law exponent of the eigenvalue spectrum of WᵀW (largest half), over the weight matrices of the module being trained.

## Usage

```bash
pip install -r requirements.txt
python syncord.py --features feats.npz --variant MW --loss scol --seed 42 --norm-key limuc@dinov2
```

`feats.npz` holds:
* `X` [n, d]: frozen backbone features, such as the DINOv2 CLS token.
* `y` [n]: integer grades 0..K−1.
* `group` [n] (optional): source IDs, such as patients, so that no source is in two splits.

The script uses a GPU when one is available and prints the test AMAE, MAE, accuracy, and ρ_emb of the final model, with the list of switches.

From Python:

```python
from syncord import train
res = train(X, y, K, variant="MV", loss="ocl", seed=42, norm=None)
```
