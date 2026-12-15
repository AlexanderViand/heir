# Cyclops max pool end-to-end test

This test compiles four models with HEIR and runs them on Cyclops: two 1-D max
pools and two 2-D max pools.

`max_pool.mlir` is a ceil-mode `MaxPool1d(8)` over 4 channels of 61 values in
`[-3, 5]`, in the form that torch-mlir produces: a `-inf` pad, then
`linalg.pooling_ncw_max`. It checks these steps together:

- `--linalg-canonicalizations` replaces the `-inf` pad with the domain's lower
  bound.
- HEIR passes `value_bound = 5` to Cyclops' `MaxPool`, and does not normalize
  the input.
- The level plan: `Preprocess` compiles the pool once and asserts its output
  level, and Cyclops checks the input level on each evaluation.
- The key plan of the pool, from Cyclops' CPU planner.

`aligned_max_pool.mlir` has the shape of
`tests/Transforms/convert_to_ciphertext_semantics/max_pool.mlir`: a
`MaxPool1d(2)` over 4 channels of 8 values in `[0, 1]`, compiled for 64 slots.
Its windows tile the channels, and its row-major input repeats the data in slots
32..63, where no window reads. Cyclops' plan has one gather stage, with no
moves: it scales the values into the comparison domain and clears those slots.
The league bootstraps with the 256-slot transform, because 64 slots are fewer
than 256.

For each model, the client decrypts the result and compares it with a cleartext
max pool. The test accepts an error of `0.01 * 2 * value_bound`: Cyclops' own
MaxPool tolerance (0.01 in its comparison domain), in the units of the model.
That is 0.1 for `max_pool.mlir` and 0.02 for `aligned_max_pool.mlir`. The last
window of each channel holds only values near the lower bound, so a wrong
padding value gives a wrong maximum.

The 2-D models lower to one `kernel.max_pool_2d`, which calls Cyclops'
`MaxPool2d` on the dense layout:

- `max_pool_2d.mlir` is a `MaxPool2d(2)` over 4 channels of 8x8 values in
  `[-3, 5]`, compiled for 256 slots, which the input fills.
- `max_pool_2d_padded.mlir` is ResNet's `MaxPool2d(3, stride=2, padding=1)` over
  the same input, in the form that torch-mlir produces: a `-inf` pad, then
  `linalg.pooling_nchw_max`. Its windows overlap. `kernel.max_pool_2d` takes the
  `-inf` pad as its own padding, and Cyclops pads with `-value_bound`. Thus the
  ciphertext holds the 8x8 images in 256 slots, and HEIR adds no layout
  conversion.

Their client, `client_main_2d.cpp`, encrypts uniform values and compares the
result with a cleartext `MaxPool2d`, with the same tolerance, 0.1. The server is
the same as for the 1-D models.

## Requirements

- A CUDA GPU for the server. The client needs no GPU.
- A checkout of Cyclops main at 6caea7b8 or later. That commit adds the
  MaxPool2d functions of the planner's C API, and the `*_circuit_required_keys`
  key functions that HEIR calls for each pool. An older Cyclops has no pool that
  HEIR can plan keys for. `MAX_POOL_MODELS` selects the models to run, for
  example `MAX_POOL_MODELS="max_pool aligned_max_pool"`. Cyclops clears the pool
  input slots that no window reads. HEIR can give the pool a row-major input,
  which repeats the data in those slots. heir-opt does not link the planner: it
  loads `libcyclops_planner` from the library path. The script builds the
  planner from the checkout and gives it to heir-opt.
- CMake 3.30 or later, Ninja, Clang with a C++20 standard library, and
  libtommath.

A ciphertext of fewer than 256 slots bootstraps with the 256-slot transform, and
Cyclops' key planner plans the keys of that transform.

## Run

```sh
bazel build //tools:heir-opt //tools:heir-translate
tests/Examples/cyclops/max_pool/run_max_pool_e2e.sh \
  /path/to/cyclops bazel-bin/tools /path/with/space/heir-max-pool
```

The script configures and builds the client and the server separately, because
the CPU and GPU runtimes define the same Cyclops symbols. Each side has one
executable for each model, for example `aligned_max_pool_server`. For each
model, the script starts the client and the server, which exchange the keys, the
encrypted input and the encrypted result as files in `BUILD_DIR/exchange/MODEL`.
The evaluation keys take up to about 4.3 GB on disk, so select a `BUILD_DIR`
with space. The script deletes them after each model. The exit status is 1 when
the comparison of a model fails. `MAX_POOL_E2E_TIMEOUT_S` sets how long each
side waits for a file (default 3600 seconds).

## Known issues

- HEIR lowers each max pool to one Cyclops call on one ciphertext, so the input
  of the pool must fit in one ciphertext. HEIR does not split a larger input
  over several ciphertexts yet, so for example ResNet-18's stem pool
  (64x112x112) does not compile. Cyclops' `MaxPoolTiles` and `MaxPool2dTiles`
  give such a split, with whole channels in each tile.
- The server builds for `CUDA_ARCHITECTURES` (default `native`). With several
  GPUs in the host, `native` also targets the others, and the link fails when a
  Cyclops dependency (cuPQC) does not support one of them, for example sm_75.
  Then set `CUDA_ARCHITECTURES` to the architecture of the GPU that runs the
  server, for example `120`.
- CUDA numbers the GPUs fastest first by default. To select a GPU by its
  `nvidia-smi` index, set `CUDA_DEVICE_ORDER=PCI_BUS_ID` together with
  `CUDA_VISIBLE_DEVICES`. On a GPU with 4 GB, the server runs out of memory.
- The script uses `CC` and `CXX` (default `clang` and `clang++`) also as the
  CUDA host compiler. CUDA 13.2 rejects Clang 22 and later. Then set, for
  example, `CC=gcc-15 CXX=g++-15`.
- The server prints "WARN: Rescale is not adequate for in-place operations" for
  each in-place `Rescale` in the generated code. Cyclops rescales into a
  temporary in that case, so the result is correct.

On 2026-10-05, this test passed on an RTX 5090 with a worst error of 0.00035.
The client and the server each took about 80 seconds, and the client used 17 GB
of memory.

On 2026-10-09, it passed on an RTX 5090 with a worst error of 0.00022, against
Cyclops 0e5dde7b with the patch for R2 and R6, built with gcc-15.

On 2026-11-13, against Cyclops 26b6f443 with the C API and the R6 fix (branch
`mdgrs/maxpool-c-api`), it passed 11 of 12 runs on an RTX 5090. The worst error
of the passing runs was 0.00048. The first run failed: all 32 maxima were wrong,
with errors up to 25. The logs of that run and of a passing run are the same. In
a debug run, the input to the Cyclops `MaxPool` call was correct. The cause of
the failure is not known.

On 2026-12-07, against Cyclops maxpool at a476a522, it passed on an RTX 5090
with a worst error of 0.00088, built with gcc-15. The server reported 229
evaluation keys with 9.86 GiB of key material. After the change to a compact
pool input, with zeros after the data, it passed with a worst error of 0.0012.

On 2026-12-08, against Cyclops maxpool at 28637007 (the tree that Cyclops main
has at f8b6b7b8), it passed on an RTX 5090 with a worst error of 0.0016, built
with gcc-15. The server reported 229 evaluation keys with 9.86 GiB of key
material.

<!-- mdformat global-off -->
