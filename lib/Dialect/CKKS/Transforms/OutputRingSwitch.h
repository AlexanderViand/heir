#ifndef LIB_DIALECT_CKKS_TRANSFORMS_OUTPUTRINGSWITCH_H_
#define LIB_DIALECT_CKKS_TRANSFORMS_OUTPUTRINGSWITCH_H_

// IWYU pragma: begin_keep
#include "lib/Dialect/CKKS/IR/CKKSDialect.h"
#include "mlir/include/mlir/Pass/Pass.h"  // from @llvm-project
// IWYU pragma: end_keep

namespace mlir {
namespace heir {
namespace ckks {

#define GEN_PASS_DECL_OUTPUTRINGSWITCH
#include "lib/Dialect/CKKS/Transforms/Passes.h.inc"

}  // namespace ckks
}  // namespace heir
}  // namespace mlir

#endif  // LIB_DIALECT_CKKS_TRANSFORMS_OUTPUTRINGSWITCH_H_
