#include "lib/Dialect/Kernel/Transforms/PrepareMaxPools.h"

#include <cstdint>

#include "lib/Dialect/HEIRInterfaces.h"
#include "lib/Dialect/Kernel/IR/KernelOps.h"
#include "lib/Dialect/Kernel/IR/KernelTypes.h"
#include "lib/Dialect/LWE/IR/LWETypes.h"
#include "lib/Dialect/ModuleAttributes.h"
#include "lib/Target/CompilationTarget/CompilationTarget.h"
#include "mlir/include/mlir/IR/Builders.h"            // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinOps.h"          // from @llvm-project
#include "mlir/include/mlir/IR/TypeUtilities.h"       // from @llvm-project
#include "mlir/include/mlir/IR/Visitors.h"            // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"           // from @llvm-project
#include "mlir/include/mlir/Support/LogicalResult.h"  // from @llvm-project

namespace mlir {
namespace heir {
namespace kernel {

#define GEN_PASS_DEF_PREPAREMAXPOOLS
#include "lib/Dialect/Kernel/Transforms/Passes.h.inc"

namespace {

// The prepare op of a kernel.max_pool or a kernel.max_pool_2d.
Operation* createPrepare(OpBuilder& builder, MaxPoolOp op, int64_t inputLevel,
                         int64_t levelsToDrop) {
  auto preparedType =
      PreparedMaxPoolType::get(op.getContext(), inputLevel, levelsToDrop);
  return PrepareMaxPoolOp::create(
      builder, op.getLoc(), preparedType, op.getNumSlotsAttr(),
      op.getInputLengthAttr(), op.getWindowSizeAttr(), op.getStrideAttr(),
      op.getDilationAttr(), op.getCeilModeAttr(), op.getValueBoundAttr());
}

Operation* createPrepare(OpBuilder& builder, MaxPool2dOp op, int64_t inputLevel,
                         int64_t levelsToDrop) {
  auto preparedType =
      PreparedMaxPool2dType::get(op.getContext(), inputLevel, levelsToDrop);
  return PrepareMaxPool2dOp::create(
      builder, op.getLoc(), preparedType, op.getNumSlotsAttr(),
      op.getChannelsAttr(), op.getHeightAttr(), op.getWidthAttr(),
      op.getKernelHeightAttr(), op.getKernelWidthAttr(), op.getStrideAttr(),
      op.getPaddingAttr(), op.getDilationAttr(), op.getValueBoundAttr());
}

// Splits one kernel.max_pool or kernel.max_pool_2d into a prepare and an
// apply. The levels come from the LWE types, and must agree with the pool's
// level model.
template <typename OpTy>
LogicalResult prepareMaxPool(OpTy op) {
  auto inputType = dyn_cast<lwe::LWECiphertextType>(
      getElementTypeOrSelf(op.getInput().getType()));
  auto outputType = dyn_cast<lwe::LWECiphertextType>(
      getElementTypeOrSelf(op.getOutput().getType()));
  if (!inputType || !outputType)
    return op.emitOpError("must pool an LWE ciphertext; run secret-to-ckks");
  if (!inputType.getModulusChain() || !outputType.getModulusChain())
    return op.emitOpError(
        "has no input or output modulus chain; run CKKS level analysis first");
  int64_t inputLevel = inputType.getModulusChain().getCurrent();
  int64_t outputLevel = outputType.getModulusChain().getCurrent();

  // The Cheddar target attaches the level model, which comes from the Cyclops
  // planner (lib/Target/Cheddar/MaxPoolInterfaces.h). The Kernel dialect
  // promises the interface, so a cast without the model stops a debug build:
  // check for the model first.
  if (!op->getName().template hasInterface<ReducesLevelOpInterface>())
    return op.emitOpError(
        "has no level model; register the Cheddar max pool interfaces");
  auto levelModel = cast<ReducesLevelOpInterface>(op.getOperation());
  if (failed(levelModel.verifyLevelModel())) return failure();
  int64_t levelsToDrop = levelModel.getLevelsToDrop();
  int64_t requiredInputLevels = levelModel.getRequiredInputLevels();
  if (inputLevel < requiredInputLevels)
    return op.emitOpError() << "requires an input level of at least "
                            << requiredInputLevels << " but got " << inputLevel;
  if (outputLevel != inputLevel - levelsToDrop)
    return op.emitOpError()
           << "drops " << levelsToDrop << " levels; expected output level "
           << inputLevel - levelsToDrop << " but got " << outputLevel;

  OpBuilder builder(op);
  Operation* prepare = createPrepare(builder, op, inputLevel, levelsToDrop);
  auto apply =
      ApplyMaxPoolOp::create(builder, op.getLoc(), op.getOutput().getType(),
                             op.getInput(), prepare->getResult(0));
  // Analysis attributes (mgmt levels, debug names) describe the ciphertext
  // computation, so they move to the apply.
  apply->setDiscardableAttrs(op->getDiscardableAttrDictionary());
  op.getOutput().replaceAllUsesWith(apply.getOutput());
  op.erase();
  return success();
}

struct PrepareMaxPools : impl::PrepareMaxPoolsBase<PrepareMaxPools> {
  using PrepareMaxPoolsBase::PrepareMaxPoolsBase;

  void runOnOperation() override {
    ModuleOp module = getOperation();
    FailureOr<CompilationTarget> target = getTargetConfig(module);
    if (failed(target) || !target->has_kernel_max_pool) return;
    if (!moduleIsCKKS(module)) return;

    WalkResult result = module->walk([&](Operation* op) {
      LogicalResult prepared = success();
      if (auto pool = dyn_cast<MaxPoolOp>(op))
        prepared = prepareMaxPool(pool);
      else if (auto pool2d = dyn_cast<MaxPool2dOp>(op))
        prepared = prepareMaxPool(pool2d);
      return failed(prepared) ? WalkResult::interrupt() : WalkResult::advance();
    });
    if (result.wasInterrupted()) signalPassFailure();
  }
};

}  // namespace

}  // namespace kernel
}  // namespace heir
}  // namespace mlir
