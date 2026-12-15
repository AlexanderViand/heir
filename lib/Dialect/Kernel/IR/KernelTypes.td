#ifndef LIB_DIALECT_KERNEL_IR_KERNELTYPES_TD_
#define LIB_DIALECT_KERNEL_IR_KERNELTYPES_TD_

include "KernelDialect.td"

include "lib/Dialect/HEIRInterfaces.td"
include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/DialectBase.td"

class Kernel_Type<string name, string typeMnemonic, list<Trait> traits = []>
    : TypeDef<Kernel_Dialect, name, traits> {
  let mnemonic = typeMnemonic;
}

def Kernel_PreparedLinearTransform : Kernel_Type<"PreparedLinearTransform",
    "prepared_linear_transform", [PlaintextTypeInterface]> {
  let summary = "A linear transform prepared for evaluation by a backend";
  let description = [{
    The result of `kernel.prepare_linear_transform`: the transform's diagonals
    encoded into backend plaintexts, ready to be applied to a ciphertext with
    `kernel.apply_linear_transform`.

    The type carries the static parameters the preparation bakes in, so two
    apply sites with different requirements cannot silently share one prepared
    transform, and a verifier can require the prepared parameters to match the
    apply site's ciphertext:

    - `level`: the modulus level the diagonals are encoded at, which must equal
      the level of the ciphertext the transform is applied to. (The encoding
      scale is the backend's scale for this level, so it is not a separate
      parameter.)
    - `slots`: the ciphertext slot count the transform is encoded for.
    - `log_bsgs_ratio`: the log2 baby-step/giant-step ratio used to split the
      transform's rotations.

    The type implements PlaintextTypeInterface: a prepared transform is
    cleartext data (encoded plaintexts and metadata), so preprocessing
    dataflow analyses treat it like any other encoded plaintext.
  }];

  let parameters = (ins
    "int64_t":$level,
    "int64_t":$slots,
    "int64_t":$log_bsgs_ratio
  );
  let assemblyFormat = "`<` `level` `=` $level `,` `slots` `=` $slots `,` `log_bsgs_ratio` `=` $log_bsgs_ratio `>`";
}

def Kernel_PreparedMaxPool : Kernel_Type<"PreparedMaxPool",
    "prepared_max_pool", [PlaintextTypeInterface]> {
  let summary = "A max pool prepared for evaluation by a backend";
  let description = [{
    The result of `kernel.prepare_max_pool`: a backend max pool compiled for
    one input level, ready to be applied to a ciphertext with
    `kernel.apply_max_pool`.

    - `level`: the input level the pool is compiled for, which must equal the
      level of the ciphertext it is applied to.
    - `levels_to_drop`: the levels between the input and the output.

    The type implements PlaintextTypeInterface: a prepared max pool holds only
    cleartext data (encoded selection matrices and metadata), so
    split-preprocessing moves its preparation out of the evaluation function.
  }];

  let parameters = (ins
    "int64_t":$level,
    "int64_t":$levels_to_drop
  );
  let assemblyFormat = "`<` `level` `=` $level `,` `levels_to_drop` `=` $levels_to_drop `>`";
}

def Kernel_PreparedMaxPool2d : Kernel_Type<"PreparedMaxPool2d",
    "prepared_max_pool_2d", [PlaintextTypeInterface]> {
  let summary = "A 2-D max pool prepared for evaluation by a backend";
  let description = [{
    The result of `kernel.prepare_max_pool_2d`, with the parameters of
    `!kernel.prepared_max_pool`. It is a separate type because the backend
    object differs: Cyclops' `MaxPool2d<word>` instead of `MaxPool<word>`.
  }];

  let parameters = (ins
    "int64_t":$level,
    "int64_t":$levels_to_drop
  );
  let assemblyFormat = "`<` `level` `=` $level `,` `levels_to_drop` `=` $levels_to_drop `>`";
}

#endif  // LIB_DIALECT_KERNEL_IR_KERNELTYPES_TD_
