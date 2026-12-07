# Network design

Both submodels share one design and differ only in width and in encoder attention:

| | `compact` | `high` |
|---|---|---|
| free parameters | 228,081 | 822,219 |
| stored numbers (checkpoint) | 411,764 (1.7 MB) | 1,491,735 (6.0 MB) |
| compute per face (conv / linear / attention FLOPs) | 1.35 GFLOP | 3.15 GFLOP |
| encoder widths, levels 0-6 | 12, 16, 32, 48, 48, 48, 48 | 28, 40, 64, 112, 112, 112, 112 |
| sign-odd channels per level | 2, 2, 5, 8, 8, 8, 8 | 18, 20, 24, 32, 32, 32, 32 |
| encoder self-attention | levels 3-6, 4 heads | none |
| embedding width | 96 | 224 |
| decoder width | 91 | 122 |

"Free parameters" counts the network's actual degrees of freedom. The symmetric layers store an unconstrained tensor and
use only its symmetric part (below), so the checkpoint holds more numbers than that.

```
256x256 BGR + mask
  -> 12 input planes (per pixel)
  -> encoder: 7 levels, 128 -> 64 -> 32 -> 16 -> 8 -> 4 -> 2 px, each feeding the decoder at its size
  -> embedding: spatial means of levels 5 and 6 (4x4 and 2x2), concatenated
       -> orientation (8)       -> camera direction, roll, scale, offset, 1/distance
       -> head deformer (11)    -> 3D head = trained mean head + symmetric deformation -> projection -> xy_3d (61 x 2)
       -> visibility (61)
  -> decoder: 6 levels, 4 -> 8 -> ... -> 128 px, each with a skip connection from the encoder
       -> one 61-channel heatmap per level (spatial softmax) -> summed coarse to fine -> argmax -> xy_heatmap (61 x 2)
```

## Left/right mirror symmetry

The whole network is exactly equivariant under a horizontal flip of the crop: run on the mirrored image, every output is
the mirrored output (x -> 255 - x, `_l` and `_r` keypoints swapped, the camera direction's x component, the roll and
the x offset negated). This holds by construction for any weights, to float rounding.

Every feature channel has a declared behaviour under the flip:

- **even**: the map flips with the image (a symmetric feature: "there is an edge here");
- **sign-odd**: the map flips and changes sign (an x-like feature: "this edge leans left / right");
- **swap pair**: two channels trade places (only where channels name left and right things: keypoint heatmaps
  `eye_outer_l` / `eye_outer_r`, and the decoder's internal pairs).

Each weight tensor `V` is stored unconstrained and used as its projection onto the weights that respect these
behaviours, `W = (V + S_out flip(V) S_in) / 2`. `S_in` and `S_out` permute and sign the input and output channels per
their classes, and `flip` mirrors the kernel horizontally. So an even-to-even 3x3 kernel is a left/right-symmetric
kernel (6 free numbers instead of 9), an even-to-odd kernel is antisymmetric (3), and so on. Biases exist only on even
channels and pairs; a constant is even.

The constraint removes about 40 % of the free parameters at equal width with no loss of accuracy (`compact` against the
an otherwise identical unconstrained model: 228k vs 382k). It also makes the predictions for mirrored views of a face
exactly consistent.

## Input

The uint8 crop `(256, 256, 4)`, BGR plus a 0 / 255 person mask, is divided by 256. It becomes 12 planes per pixel: log
B, G, R (floored at 1/256), the mask, log of the channel mean, log of max - min, and sin / cos of one, two and four
times a hue angle. All 12 are even under the flip.

## Encoder (7 levels)

Each level `j` takes the previous level's output and does:

1. **3x3 conv** to `C` channels: `C - P` even ones (bias, then GELU) and `P` sign-odd ones (no bias, then tanh, an odd
   function, so the sign behaviour survives the activation).
2. **Self-attention** (`compact`, levels 3-6 only, on the 3x3 conv output before the downsampler: 32x32 positions at
   level 3 down to 4x4 at level 6): per position one linear map to q, k (24 channels each, 4 heads of 6) and v (48).
   In each head, half of q and k is even and half sign-odd, so q . k is flip-invariant. Softmax over positions; the
   attended v is **added** to the features. No positional encoding.
3. **Learned 2x downsampler**: a 4x4 conv at stride 2, padding 1 (see the compute section for how this relates to
   the form the models were trained with).
   - Levels 0-3: all `C` output channels come from it (`compact`: as 2 groups, so each output reads half the inputs).
   - Levels 4-6: it gives `C/2` channels and a 2x2 average pool of the first `C/2` feature channels gives the other
     half.
   - Its outputs have a bias on even channels and no activation.
4. **Normalisation + activation** (a mirror-safe GroupNorm(1)): even channels are centred and scaled by their own mean
   and variance over channels x pixels. Odd channels are scaled by their own RMS and not centred, because an odd
   channel's mean flips sign under the mirror. Then GELU on even channels and tanh on odd ones. No learned affine.

| level | input | output | `compact` C (odd) | `high` C (odd) | downsampler |
|---|---|---|---|---|---|
| 0 | 256² x 12 | 128² | 12 (2) | 28 (18) | 4x4 conv |
| 1 | 128² | 64² | 16 (2) | 40 (20) | 4x4 conv |
| 2 | 64² | 32² | 32 (5) | 64 (24) | 4x4 conv |
| 3 | 32² | 16² | 48 (8) + attention | 112 (32) | 4x4 conv |
| 4 | 16² | 8² | 48 (8) + attention | 112 (32) | half conv (4 / 16 odd), half avg pool |
| 5 | 8² | 4² | 48 (8) + attention | 112 (32) | same |
| 6 | 4² | 2² | 48 (8) + attention | 112 (32) | same |

The odd count is that of the 3x3 conv's features. A level's output layout follows its downsampler: levels 4-6 output
20 even + 4 odd conv channels plus 24 even pooled channels (`compact`; `high`: 40 + 16 + 56).

`high` has more sign-odd channels than `compact` by design: at equal cost, adding odd channels raised accuracy about
2.5 times as much as adding width or even channels.

## Embedding and geometry heads

The embedding is the spatial mean of level 5 (4x4) and of level 6 (2x2), concatenated: 96 (`compact`) or 224 (`high`)
numbers, with the levels' even / odd layout. There is no dense layer. All heads are mirror-constrained linear maps of
it.

- **Orientation**: linear (width -> width) + GELU, then linear -> 8 numbers:
  - camera direction (3, normalised to unit length; x is odd);
  - roll (odd);
  - offset (2, x 256 px; x is odd);
  - scale = 1.25 + 0.75 softsign(s), in (0.5, 2.0); 32 x scale = crop pixels per head unit;
  - 1/distance = 0.10 + 0.10 softsign(t), in (0, 0.2).
- **3D head**: a trained mean head plus a deformation, `head_mean + sum_k c_k B_k`. The 11 coefficients `c` are a
  linear map of the embedding, all even.
  - Rows `B`: 5 PCA-initialised rows, 3 hand-made mouth rows (jaw drop, lip opening, smile; their coefficients pass
    through an ELU) and 3 learned rows.
  - The mean head and every row are left/right symmetric by construction. They are stored in a compressed layout of 98
    free values per row: midline points have x = 0, `_r` points copy `_l` with x negated, and four pins fix the frame.
    The pins put nose_low at the origin and set brow_center.z = 0 and eye_outer.y = 1. Head units: the eyes' outer
    corners sit at y = 1.
  - The head is projected with a pinhole camera from the orientation, centred on (127.5, 128): `xy_3d`. It is defined
    for hidden points too.
- **Visibility**: linear map of [embedding x cam_dir.x, embedding x cam_dir.y, embedding x cam_dir.z, embedding] to 61
  values, then tanh x 0.5 + 0.5. The visibility of `eye_outer_l` on a face is that of `eye_outer_r` on its mirror.

## Decoder (6 levels)

The decoder starts from the embedding broadcast to 2x2. Each level `j` (output (4 << j) square) does:

1. **2x upsample + radial smoother**: nearest-neighbour doubling followed by a 3x3 smoother whose weights depend only
   on distance from the centre (3 shared weights). Implemented as one Triton kernel; a CPU fallback is included.
2. **Concatenate** the encoder level of the same resolution (level 5 - j).
3. **Body**: a mirror-constrained 3x3 conv gives 1/8 of the output channels and a per-pixel mirror-constrained linear
   map gives the rest. Then GroupNorm(1) and GELU. The width is 91 (`compact`) / 122 (`high`) on levels 0-4, about a
   third of it in swap pairs and the rest even, and 61 on the last level.
4. **Heatmaps**: levels 0-4 map their features per pixel to 61 keypoint channels + GELU. The last level's 61 outputs
   are already the keypoint channels: the conv part takes 8 midline keypoints, the linear part the other 53, and they
   are put back in keypoint order. Every level's 61 maps go through a spatial softmax.

| level | resolution | concatenated encoder level | `compact` in -> out | `high` in -> out |
|---|---|---|---|---|
| 0 | 4² | 5 | 96 + 48 -> 91 | 224 + 112 -> 122 |
| 1 | 8² | 4 | 91 + 48 -> 91 | 122 + 112 -> 122 |
| 2 | 16² | 3 | 91 + 48 -> 91 | 122 + 112 -> 122 |
| 3 | 32² | 2 | 91 + 32 -> 91 | 122 + 64 -> 122 |
| 4 | 64² | 1 | 91 + 16 -> 91 | 122 + 40 -> 122 |
| 5 | 128² | 0 | 91 + 12 -> 61 | 122 + 28 -> 61 |

## From heatmaps to positions

The six softmax pyramids are summed coarse to fine, each upsampled 2x by pixel repetition before the next is added. Then
the 128x128 argmax is taken (`decode_heatmaps`). By default it is refined to the vertex of a parabola through the peak
and its neighbours on each axis. Cell i maps to crop pixel x = 0.5 + 2i, y = 1 + 2i. With that convention and the
projection centre (127.5, 128), a flip of the crop is x -> 255 - x for every output, matching the training labels.

## Parameter and compute budget

Free parameters (stored numbers in brackets):

| part | `compact` | `high` |
|---|---|---|
| encoder levels 0-2 | 10,298 (30,518) | 69,908 (139,964) |
| encoder level 3 | 20,144 (55,472) | 133,920 (265,376) |
| encoder levels 4-6 | 72,948 (131,796) | 335,208 (640,104) |
| of which attention (levels 3-6) | 11,520 (18,816) | -- |
| decoder bodies | 84,114 (130,099) | 187,711 (298,205) |
| decoder heatmap maps (levels 0-4) | 17,285 (28,060) | 23,115 (37,515) |
| orientation head | 7,701 (10,088) | 38,326 (52,200) |
| head deformer + mean head and rows | 2,155 (2,243) | 3,299 (3,651) |
| visibility head | 13,433 (23,485) | 30,729 (54,717) |
| upsampler | 3 | 3 |

Compute at batch 1 (conv, linear and attention FLOPs from `torch.utils.flop_counter`): 1.35 GFLOP (`compact`, encoder
0.65 + decoder 0.70) and 3.15 GFLOP (`high`, 2.00 + 1.15).
- The largest single costs are the first encoder level (0.25 / 0.81 GFLOP) and the last decoder level, at 128x128
  (0.42 / 0.61).
- **Downsampler, as trained vs as run here.** The models were trained with every level's downsampler evaluated at full
  resolution and then subsampled: `conv2d(y, W, padding="same")[:, :, ::2, ::2]`. PyTorch's 'same' pads an even
  kernel 1 before and 2 after, so the kept output o reads input rows 2o - 1 .. 2o + 2. That is exactly
  `conv2d(y, W, stride=2, padding=1)`, which the package uses instead.
  - The downsampler costs a quarter as much; total compute 1.84 -> 1.35 GFLOP (`compact`) and 5.77 -> 3.15 GFLOP (`high`).
  - The outputs agree with the trained form to float rounding, since the summation order differs: heatmaps 1e-4,
    xy_3d < 1e-3 px, no keypoint moved by half a pixel over 64 faces.
- **Wall time** on a 7900 XTX (float32, frozen as `load_model` returns it): 9.0 / 8.3 ms per call at batch 1, 15.0 /
  14.6 ms at batch 16, 48.6 / 48.8 ms at batch 64 (`compact` / `high`).
  - At small batches the time is set by kernel launches more than by FLOPs.
  - Recomputing the symmetric projection of every weight on each call, as during training, costs about half
    of them: unfrozen, batch 1 takes 21.6 / 20.8 ms. `FaceKeypointer.freeze` computes the projections once; the outputs
    are bit-identical.

## Training (for reference; not part of the package)

Both models were trained from scratch for 1500 epochs (cosine schedule) on 2127 hand-labelled face crops, with random
crop / rotation / scale / shift and horizontal-flip augmentation and synthetic occlusion.
- **Losses:** heatmap, orientation, 3D-projection and visibility losses against labels derived from per-subject 3D head
  fits.
- **Test set:** 267 held-out faces, whose accuracy figures are in README.md.
