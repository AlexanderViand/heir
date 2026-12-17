#ifndef LIB_DIALECT_CHEDDAR_IR_CHEDDARTYPES_H_
#define LIB_DIALECT_CHEDDAR_IR_CHEDDARTYPES_H_

// IWYU pragma: begin_keep
#include "lib/Dialect/Cheddar/IR/CheddarDialect.h"
#include "lib/Dialect/HEIRInterfaces.h"
#include "mlir/include/mlir/IR/OpImplementation.h"  // from @llvm-project
// IWYU pragma: end_keep

#define GET_TYPEDEF_CLASSES
#include "lib/Dialect/Cheddar/IR/CheddarTypes.h.inc"

namespace mlir {
namespace heir {
namespace cheddar {

// Argument attribute naming the kind of a lowered support argument (a context,
// encoder, key, ...). Its value is the support type's mnemonic, so later
// stages read the role off the argument instead of recovering it from the
// type, or after EmitC conversion from a C++ type name.
constexpr ::llvm::StringLiteral kSupportArgAttrName = "cheddar.support";

// The support kind of `type`, or empty when it is not a support type.
::llvm::StringRef getSupportKind(::mlir::Type type);

// The support kind of the resource directory a preprocessing function loads
// from (see preprocessing-thread-resource-dir).
constexpr ::llvm::StringLiteral kResourceDirSupportKind = "resource_dir";

// Argument attributes on the facades cheddar-build-entry-interface generates:
// the entry argument a data argument is fed from, and the data arguments that
// hold preprocessed values. A facade's first argument is the context its
// caller owns.
constexpr ::llvm::StringLiteral kEntryInputArgAttrName = "cheddar.entry_input";
constexpr ::llvm::StringLiteral kPreparedArgAttrName = "cheddar.prepared";

// Attributes cheddar-configure-crypto-context records on the Cyclops client
// setup function for the compiled evaluation-key request. A bootstrapping
// program also carries its `#cheddar.bootstrap_config` there, under
// kBootstrapConfigAttrName (see CheddarAttributes.h).
constexpr ::llvm::StringLiteral kRotationKeysAttrName = "cheddar.rotation_keys";
// The levels the program relinearizes at; the Cyclops client resolves each
// to the default multiplication key when the ring holds one, and to a
// level-specific key otherwise.
constexpr ::llvm::StringLiteral kMultiplicationKeysAttrName =
    "cheddar.multiplication_keys";
constexpr ::llvm::StringLiteral kBootstrapSlotsAttrName =
    "cheddar.bootstrap_slots";
constexpr ::llvm::StringLiteral kLinearTransformKeysAttrName =
    "cheddar.linear_transform_keys";
// One dictionary for each distinct prepared max pool: the attributes of its
// prepare op, and the field kMaxPoolKindFieldName, which tells which op.
constexpr ::llvm::StringLiteral kMaxPoolKeysAttrName = "cheddar.max_pool_keys";
constexpr ::llvm::StringLiteral kMaxPoolKindFieldName = "kind";
// The kinds: cheddar.prepare_max_pool and cheddar.prepare_max_pool_2d.
constexpr ::llvm::StringLiteral kMaxPoolKind = "max_pool";
constexpr ::llvm::StringLiteral kMaxPool2dKind = "max_pool_2d";

// What cheddar-plan-evaluation-keys leaves in place of the attributes above:
// the resolved key list, as flat (family, rot_idx, level, key_mode,
// required_num_aux) tuples.
constexpr ::llvm::StringLiteral kEvaluationKeysAttrName =
    "cheddar.evaluation_keys";

// The log2 degrees of the output rings cheddar.ring_switch moves results to;
// the Cyclops client prepares a ring-switch key into each.
constexpr ::llvm::StringLiteral kOutputRingLogDegreesAttrName =
    "cheddar.output_ring_log_degrees";

}  // namespace cheddar
}  // namespace heir
}  // namespace mlir

#endif  // LIB_DIALECT_CHEDDAR_IR_CHEDDARTYPES_H_
