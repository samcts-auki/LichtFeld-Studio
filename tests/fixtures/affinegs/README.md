# AffineGS CPU objective parity

`oracle.inc` contains the inputs, three weighted terms and every element of `d(sum)/dz` and `d(sum)/dn` from **the original upstream function**, not finite differences of the port. `tests/python/generate_affinegs_oracle.py` checks the source SHA-256 before calling it and `torch.autograd.grad` on CPU. See [the pinned loss](https://github.com/eldentse/AffineGS/blob/0989802ccc2f0addaa612a525d7add4a7f703935/dn_splatter/disparity_normal_loss.py); weights come from `dn_config.py`, inputs from `dn_model.py`. Native tests run offline without PyTorch or OpenCV. To regenerate, supply that source file locally and use the command in the generator docstring (requires torch, numpy, cv2.ximgproc and matplotlib).

Standalone ARM64 host build from the repository root (GoogleTest installed on the include/library paths):

```sh
g++ -std=c++20 -O2 -Wall -Wextra -Werror -Isrc tests/test_affinegs_objective.cpp -lgtest_main -lgtest -pthread -o "$TMPDIR/affinegs-test"
"$TMPDIR/affinegs-test"
```

Measured on two nondegenerate CPU fixtures (Torch 2.8.0a0+34c6371d24.nv25.08, OpenCV 4.6.0):

| Fixture | Upstream depth, normal, aligned L1 (weighted) | Largest absolute term difference | Max abs Z gradient difference | Max abs normal gradient difference |
|---|---|---:|---:|---:|
| 6×5, radius 800, eps 1 | .105208218, .241172105, .147473559 | 3.0e-8 | 1.20e-7 | 1.44e-6 |
| 7×6, radius 1, eps .0001 | .107274823, .121839091, .178164199 | 1.65e-7 | 1.12e-7 | 2.27e-6 |

## Caller contract

- Supply expected camera Z (not accumulated depth); propagate `grad_z` through any caller-side division by alpha. Supply signed, normalized, OpenCV camera-space normals in planar CHW order (+X right, +Y down, +Z forward), not world normals or display RGB. Apply the frame/normalization Jacobian in the caller. Intrinsics refer to this raster; the kernel adds the half-pixel centre offset.
- `disparity01` is **already normalized**, not metric depth or an already render-range-remapped target. For upstream `.npy` priors, pass the stored values through, including zeros. To adapt a raw positive inverse-depth prior, follow `dn_splatter/generate_disparsity.py`: take the linear 1st/99th percentiles on positive supported disparity, clip, then min–max normalize (range denominator +1e-8). Preserve the validity mask separately. For PNGs with reserved code 0, mark holes **before** normalization/resampling; the smallest valid normalized disparity may also be zero. Do not percentile-normalize an already processed upstream prior a second time.
- Missing prior/depth is NaN, not a made-up target. The native extension excludes unsupported pixels from statistics, stencils and the fit. No valid render range returns shaped zero gradients; a singular reconstructed-depth fit drops only L1. Nonfinite normals skip the normal term at those pixels. These are native policies, not parity claims for upstream undefined inputs.
- `loss = depth_loss + normal_loss + l1_loss` already includes weights `.1/.08/.4`. Any optional overall multiplier must scale the value and both gradient buffers equally. Guided/both only; no training, raster backward, GPU or full-app build is exercised by these tests.
