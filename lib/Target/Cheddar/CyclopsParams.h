#ifndef LIB_TARGET_CHEDDAR_CYCLOPSPARAMS_H_
#define LIB_TARGET_CHEDDAR_CYCLOPSPARAMS_H_

#include <memory>

#include "cyclops_planner.h"  // from @heir//bazel/cyclops:planner
#include "lib/Dialect/Cheddar/IR/CheddarAttributes.h"
#include "lib/Target/Cheddar/CyclopsPlanner.h"
#include "llvm/include/llvm/ADT/STLFunctionalExtras.h"  // from @llvm-project
#include "llvm/include/llvm/ADT/StringRef.h"            // from @llvm-project

namespace mlir {
namespace heir {
namespace cheddar {

using CyclopsParams =
    std::unique_ptr<cyclops_params, decltype(&cyclops_params_free)>;

// The planner's copy of the Cyclops Parameter the emitted client constructs
// for `parameterSet`. Returns null after passing the planner's message to
// `report` on failure.
CyclopsParams createCyclopsParams(
    const CyclopsPlanner& api, ParameterSetAttr parameterSet,
    llvm::function_ref<void(llvm::StringRef)> report);

}  // namespace cheddar
}  // namespace heir
}  // namespace mlir

#endif  // LIB_TARGET_CHEDDAR_CYCLOPSPARAMS_H_
