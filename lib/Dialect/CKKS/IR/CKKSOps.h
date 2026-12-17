#ifndef LIB_DIALECT_CKKS_IR_CKKSOPS_H_
#define LIB_DIALECT_CKKS_IR_CKKSOPS_H_

#include <cstdint>

// IWYU pragma: begin_keep
#include "lib/Dialect/HEIRInterfaces.h"
#include "lib/Dialect/LWE/IR/LWETraits.h"
#include "lib/Dialect/RNS/IR/RNSTypes.h"
#include "mlir/include/mlir/IR/BuiltinOps.h"    // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypes.h"  // from @llvm-project
#include "mlir/include/mlir/IR/Dialect.h"       // from @llvm-project
#include "mlir/include/mlir/Interfaces/InferTypeOpInterface.h"  // from @llvm-project
// IWYU pragma: end_keep

#define GET_OP_CLASSES
#include "lib/Dialect/CKKS/IR/CKKSOps.h.inc"

namespace mlir {
namespace heir {
namespace ckks {

// The widest degree ratio, as log2, that one ckks.ring_switch spans: one
// Cyclops ring-switch key (EvkMap::kMaxRingSwitchLogRatio).
inline constexpr int64_t kMaxRingSwitchLogRatio = 4;

}  // namespace ckks
}  // namespace heir
}  // namespace mlir

#endif  // LIB_DIALECT_CKKS_IR_CKKSOPS_H_
