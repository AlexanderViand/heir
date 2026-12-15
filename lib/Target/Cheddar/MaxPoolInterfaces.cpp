#include "lib/Target/Cheddar/MaxPoolInterfaces.h"

#include <cstdint>
#include <optional>
#include <string>

#include "lib/Dialect/HEIRInterfaces.h"
#include "lib/Dialect/Kernel/IR/KernelDialect.h"
#include "lib/Dialect/Kernel/IR/KernelOps.h"
#include "lib/Dialect/ModuleAttributes.h"
#include "lib/Dialect/TensorExt/IR/TensorExtDialect.h"
#include "lib/Target/Cheddar/CyclopsPlanner.h"
#include "lib/Target/Cheddar/MaxPoolPlan.h"
#include "lib/Utils/MaxPoolUtils.h"
#include "llvm/include/llvm/ADT/Twine.h"                 // from @llvm-project
#include "llvm/include/llvm/Support/ErrorHandling.h"     // from @llvm-project
#include "mlir/include/mlir/Dialect/Linalg/IR/Linalg.h"  // from @llvm-project
#include "mlir/include/mlir/IR/DialectRegistry.h"        // from @llvm-project
#include "mlir/include/mlir/IR/MLIRContext.h"            // from @llvm-project
#include "mlir/include/mlir/IR/Operation.h"              // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"              // from @llvm-project

namespace mlir {
namespace heir {
namespace cheddar {

namespace {

// The level plan of a max pool from Cyclops' planner, which heir-opt loads at
// run time, or why there is none.
struct LevelPlan {
  std::optional<MaxPoolRequirements> requirements;
  // Why there is no plan.
  std::string error;
  // The planner library has no functions for this pool. That is a problem of
  // the environment, not of the op.
  bool plannerMissing = false;
};

LevelPlan getLevelPlan(const MaxPoolShape& shape) {
  LevelPlan plan;
  plan.plannerMissing = !getCyclopsPlanner().maxPoolError.empty();
  plan.requirements = getMaxPoolRequirements(shape, &plan.error);
  return plan;
}

LevelPlan getLevelPlan(const MaxPool2dShape& shape) {
  LevelPlan plan;
  plan.plannerMissing = !getCyclopsPlanner().maxPool2dError.empty();
  plan.requirements = getMaxPool2dRequirements(shape, &plan.error);
  return plan;
}

// The verifier of kernel.max_pool accepts only shapes that the planner
// accepts, but the verifier of kernel.max_pool_2d does not: whether a 2-D
// shape has a plan depends on the planner's search. A pass reports such a
// shape here. A missing planner library is not an error of the op, so the
// level queries report it.
LogicalResult verifyLevelPlan(Operation* op, const LevelPlan& plan) {
  if (plan.requirements || plan.plannerMissing) return success();
  return op->emitOpError() << "has no Cyclops max pool plan: " << plan.error;
}

// The level queries cannot report an error, so a pool without a plan stops
// heir-opt with a message instead of a wrong level plan. The passes call
// verifyLevelModel first, so this happens only when the planner library is
// missing, or when a pass does not call verifyLevelModel.
MaxPoolRequirements requireLevelPlan(Operation* op, const LevelPlan& plan) {
  if (!plan.requirements)
    llvm::report_fatal_error(llvm::Twine("no Cyclops max pool plan for ") +
                                 op->getName().getStringRef() + ": " +
                                 plan.error,
                             /*gen_crash_diag=*/false);
  return *plan.requirements;
}

MaxPoolShape getKernelShape(kernel::MaxPoolOp op) {
  return {static_cast<int64_t>(op.getNumSlots()),
          static_cast<int64_t>(op.getInputLength()),
          static_cast<int64_t>(op.getWindowSize()),
          static_cast<int64_t>(op.getStride()),
          static_cast<int64_t>(op.getDilation()),
          op.getCeilMode(),
          op.getValueBound().convertToDouble()};
}

MaxPool2dShape getKernelShape(kernel::MaxPool2dOp op) { return op.getShape(); }

// For kernel.max_pool and kernel.max_pool_2d.
template <typename OpTy>
LevelPlan getKernelLevelPlan(Operation* op) {
  return getLevelPlan(getKernelShape(cast<OpTy>(op)));
}

template <typename OpTy>
struct KernelMaxPoolReducesLevelModel
    : public ReducesLevelOpInterface::ExternalModel<
          KernelMaxPoolReducesLevelModel<OpTy>, OpTy> {
  int getLevelsToDrop(Operation* op) const {
    return requireLevelPlan(op, getKernelLevelPlan<OpTy>(op)).levelDrop;
  }

  int getRequiredInputLevels(Operation* op) const {
    return requireLevelPlan(op, getKernelLevelPlan<OpTy>(op)).minimumInputLevel;
  }

  SmallVector<OpOperand*> getOperandsToReduce(
      Operation* op, const DataFlowSolver* solver) const {
    return {&op->getOpOperand(0)};
  }

  LogicalResult verifyLevelModel(Operation* op) const {
    return verifyLevelPlan(op, getKernelLevelPlan<OpTy>(op));
  }
};

template <typename OpTy>
struct KernelMaxPoolBootstrapsInternallyModel
    : public BootstrapsInternallyOpInterface::ExternalModel<
          KernelMaxPoolBootstrapsInternallyModel<OpTy>, OpTy> {
  int getMinimumBootstrapEndLevel(Operation* op) const {
    return requireLevelPlan(op, getKernelLevelPlan<OpTy>(op))
        .minimumBootstrapEndLevel;
  }
};

FailureOr<SupportedMaxPool> getSupported(linalg::PoolingNcwMaxOp op,
                                         std::string& reason) {
  return getSupportedMaxPool(op, reason);
}

FailureOr<SupportedMaxPool2d> getSupported(linalg::PoolingNchwMaxOp op,
                                           std::string& reason) {
  return getSupportedMaxPool2d(op, reason);
}

// A linalg max pool lowers to a kernel max pool, whose level cost depends on
// the slot count. The pool's result layout is compact, so it does not give the
// slot count: layout propagation records it on the module, and every
// ciphertext has that many slots. Returns std::nullopt before layout
// propagation, which gives the op its layout and the module its slot count.
template <typename OpTy>
std::optional<LevelPlan> getLinalgLevelPlan(Operation* op) {
  if (!op->hasAttr(tensor_ext::TensorExtDialect::kLayoutAttrName))
    return std::nullopt;
  std::string reason;
  auto pool = getSupported(cast<OpTy>(op), reason);
  if (failed(pool))
    return LevelPlan{std::nullopt,
                     "cannot lower to an FHE max pool: " + reason};
  int64_t numSlots = getLayoutSlotCount(op, /*minSlotCount=*/0);
  if (numSlots <= 0)
    return LevelPlan{
        std::nullopt,
        (llvm::Twine("the level plan of a max pool with a layout needs the "
                     "module attribute ") +
         kLayoutSlotCountAttrName)
            .str()};
  return getLevelPlan(pool->getKernelShape(numSlots));
}

// For linalg.pooling_ncw_max and linalg.pooling_nchw_max.
template <typename OpTy>
struct LinalgMaxPoolReducesLevelModel
    : public ReducesLevelOpInterface::ExternalModel<
          LinalgMaxPoolReducesLevelModel<OpTy>, OpTy> {
  // Before layout propagation, count one level, as for the other linalg ops.
  int getLevelsToDrop(Operation* op) const {
    std::optional<LevelPlan> plan = getLinalgLevelPlan<OpTy>(op);
    return plan ? requireLevelPlan(op, *plan).levelDrop : 1;
  }

  int getRequiredInputLevels(Operation* op) const {
    std::optional<LevelPlan> plan = getLinalgLevelPlan<OpTy>(op);
    return plan ? requireLevelPlan(op, *plan).minimumInputLevel : 1;
  }

  SmallVector<OpOperand*> getOperandsToReduce(
      Operation* op, const DataFlowSolver* solver) const {
    return {&op->getOpOperand(0)};
  }

  LogicalResult verifyLevelModel(Operation* op) const {
    std::optional<LevelPlan> plan = getLinalgLevelPlan<OpTy>(op);
    return plan ? verifyLevelPlan(op, *plan) : success();
  }
};

}  // namespace

void registerMaxPoolInterfaceExternalModels(DialectRegistry& registry) {
  registry.addExtension(+[](MLIRContext* ctx, kernel::KernelDialect* dialect) {
    kernel::MaxPoolOp::attachInterface<
        KernelMaxPoolReducesLevelModel<kernel::MaxPoolOp>,
        KernelMaxPoolBootstrapsInternallyModel<kernel::MaxPoolOp>>(*ctx);
    kernel::MaxPool2dOp::attachInterface<
        KernelMaxPoolReducesLevelModel<kernel::MaxPool2dOp>,
        KernelMaxPoolBootstrapsInternallyModel<kernel::MaxPool2dOp>>(*ctx);
  });
  registry.addExtension(+[](MLIRContext* ctx, linalg::LinalgDialect* dialect) {
    linalg::PoolingNcwMaxOp::attachInterface<
        LinalgMaxPoolReducesLevelModel<linalg::PoolingNcwMaxOp>>(*ctx);
    linalg::PoolingNchwMaxOp::attachInterface<
        LinalgMaxPoolReducesLevelModel<linalg::PoolingNchwMaxOp>>(*ctx);
  });
}

}  // namespace cheddar
}  // namespace heir
}  // namespace mlir
