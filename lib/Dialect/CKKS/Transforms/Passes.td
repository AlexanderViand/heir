#ifndef LIB_DIALECT_CKKS_TRANSFORMS_PASSES_TD_
#define LIB_DIALECT_CKKS_TRANSFORMS_PASSES_TD_

include "mlir/Pass/PassBase.td"

def DecomposeRelinearize : Pass<"ckks-decompose-relinearize"> {
  let summary = "Decomposes ckks:relinearize into ckks:keyswitchinner and addition";
  let description = [{
  (* example filepath=tests/Dialect/CKKS/Transforms/decompose_relinearize.mlir *)
  }];
  let dependentDialects = ["mlir::heir::ckks::CKKSDialect"];
}

def CKKSToLWE : Pass<"ckks-to-lwe"> {
  let summary = "Lower `ckks` to `lwe` dialect.";

  let description = [{
    This pass lowers the `ckks` dialect to `lwe` dialect.
    Note that some scheme specific ops (e.g., rescale) that
    have no direct analogue in the `lwe` dialect are left unchanged.
    TODO (#1193): support both "common" and "full" lwe lowering
  }];

  let dependentDialects = [
    "mlir::heir::ckks::CKKSDialect",
    "mlir::heir::lwe::LWEDialect",
    "mlir::tensor::TensorDialect",
  ];
}

def OutputRingSwitch : Pass<"ckks-output-ring-switch", "::mlir::ModuleOp"> {
  let summary = "Return entry results in the smallest ring their layout allows.";

  let description = [{
    Shrinks the ciphertexts an entry function returns, so the client downloads
    less. For each entry result that has a `client.decrypt` helper, the pass
    reads the result's `tensor_ext.original_type` layout and finds the
    smallest power-of-two period `T` with which the layout repeats across the
    `L` slots the client decodes. A ring of degree `M = N / 2^k` holds `M / 2`
    slots, and `ckks.ring_switch` averages the input's slots `M / 2` apart,
    which leaves a layout of period `T <= M / 2` intact. The layout describes
    only the decoded slots, so the pass switches a result only when the module
    encodes exactly `L` slots (`scheme.requested_slot_count`), whose encoding
    repeats them across the ring.

    The result is first reduced to level 0 and then switched to the smallest
    degree `M` that

    * is at least `2 * T`,
    * is at least `N / 16` (one key switch spans at most a factor of 16),
    * is at least `2^min-log-degree`, and
    * has a level-0 ring-switch key that Cyclops accepts: the key is encrypted
      under the smaller ring's secret, so its modulus must fit that secret's
      security budget. The pass asks the Cyclops planner
      (`cyclops_min_ring_switch_log_degree`) for this bound, so it needs
      `libcyclops_planner` on the library path.

    Results whose smallest such ring is not smaller than `N` are left
    unchanged. The switch goes into the function that holds the entry's
    `server.evaluate` role (after `split-preprocessing`, the one the entry
    calls), and the functions returning its result are retyped with it, as
    is the decrypt helper. A tensor of ciphertexts is switched element by
    element. The pass records the ring of each result in the
    `scheme.output_rings` module attribute.

    Only the Cheddar backend with the Cyclops runtime lowers
    `ckks.ring_switch`; `scheme-to-cheddar` runs this pass with
    `output-ring-switch=true`, after `lwe-add-debug-port`, so that debug
    checkpoints stay in the scheme's ring.
  }];

  let options = [
    Option<"minLogDegree", "min-log-degree", "int64_t", /*default=*/"0",
           "Never switch to a ring of degree below 2^min-log-degree">,
  ];

  let dependentDialects = [
    "mlir::arith::ArithDialect",
    "mlir::heir::cheddar::CheddarDialect",
    "mlir::heir::ckks::CKKSDialect",
    "mlir::heir::lwe::LWEDialect",
    "mlir::tensor::TensorDialect",
  ];
}

#endif  // LIB_DIALECT_CKKS_TRANSFORMS_PASSES_TD_
