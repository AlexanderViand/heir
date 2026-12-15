#include "lib/Transforms/LayoutPropagation/LayoutPropagation.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <utility>

#include "lib/Analysis/SecretnessAnalysis/SecretnessAnalysis.h"
#include "lib/Dialect/HEIRInterfaces.h"
#include "lib/Dialect/ModuleAttributes.h"
#include "lib/Dialect/Secret/IR/SecretAttributes.h"
#include "lib/Dialect/Secret/IR/SecretDialect.h"
#include "lib/Dialect/Secret/IR/SecretOps.h"
#include "lib/Dialect/Secret/IR/SecretTypes.h"
#include "lib/Dialect/TensorExt/IR/TensorExtAttributes.h"
#include "lib/Dialect/TensorExt/IR/TensorExtDialect.h"
#include "lib/Dialect/TensorExt/IR/TensorExtOps.h"
#include "lib/Dialect/TensorExt/Transforms/Patterns.h"
#include "lib/Kernel/KernelName.h"
#include "lib/Target/CompilationTarget/CompilationTarget.h"
#include "lib/Transforms/LayoutPropagation/Utils.h"
#include "lib/Utils/AttributeUtils.h"
#include "lib/Utils/Layout/Convolution.h"
#include "lib/Utils/Layout/Hoisting.h"
#include "lib/Utils/Layout/InsertIntoZeros.h"
#include "lib/Utils/Layout/IslConversion.h"
#include "lib/Utils/Layout/Utils.h"
#include "lib/Utils/MaxPoolUtils.h"
#include "llvm/include/llvm/ADT/STLExtras.h"               // from @llvm-project
#include "llvm/include/llvm/ADT/STLFunctionalExtras.h"     // from @llvm-project
#include "llvm/include/llvm/ADT/ScopeExit.h"               // from @llvm-project
#include "llvm/include/llvm/ADT/SmallVector.h"             // from @llvm-project
#include "llvm/include/llvm/ADT/SmallVectorExtras.h"       // from @llvm-project
#include "llvm/include/llvm/ADT/TypeSwitch.h"              // from @llvm-project
#include "llvm/include/llvm/Support/Debug.h"               // from @llvm-project
#include "llvm/include/llvm/Support/ErrorHandling.h"       // from @llvm-project
#include "llvm/include/llvm/Support/FormatVariadic.h"      // from @llvm-project
#include "llvm/include/llvm/Support/MathExtras.h"          // from @llvm-project
#include "mlir/include/mlir/Analysis/DataFlow/Utils.h"     // from @llvm-project
#include "mlir/include/mlir/Analysis/DataFlowFramework.h"  // from @llvm-project
#include "mlir/include/mlir/Analysis/Presburger/IntegerRelation.h"  // from @llvm-project
#include "mlir/include/mlir/Analysis/Presburger/PresburgerSpace.h"  // from @llvm-project
#include "mlir/include/mlir/AsmParser/AsmParser.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Affine/Analysis/AffineStructures.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Affine/IR/AffineOps.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Arith/IR/Arith.h"    // from @llvm-project
#include "mlir/include/mlir/Dialect/Func/IR/FuncOps.h"   // from @llvm-project
#include "mlir/include/mlir/Dialect/Linalg/IR/Linalg.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Linalg/IR/LinalgInterfaces.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Tensor/IR/Tensor.h"  // from @llvm-project
#include "mlir/include/mlir/IR/AffineExpr.h"             // from @llvm-project
#include "mlir/include/mlir/IR/AffineMap.h"              // from @llvm-project
#include "mlir/include/mlir/IR/Builders.h"               // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinAttributes.h"      // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinOps.h"             // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypeInterfaces.h"  // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypes.h"           // from @llvm-project
#include "mlir/include/mlir/IR/Diagnostics.h"            // from @llvm-project
#include "mlir/include/mlir/IR/Operation.h"              // from @llvm-project
#include "mlir/include/mlir/IR/OwningOpRef.h"            // from @llvm-project
#include "mlir/include/mlir/IR/PatternMatch.h"           // from @llvm-project
#include "mlir/include/mlir/IR/Types.h"                  // from @llvm-project
#include "mlir/include/mlir/IR/Value.h"                  // from @llvm-project
#include "mlir/include/mlir/IR/Visitors.h"               // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"              // from @llvm-project
#include "mlir/include/mlir/Support/WalkResult.h"        // from @llvm-project
#include "mlir/include/mlir/Transforms/GreedyPatternRewriteDriver.h"  // from @llvm-project

#define DEBUG_TYPE "layout-propagation"

namespace mlir {
namespace heir {

using linalg::BatchMatmulOp;
using linalg::BroadcastOp;
using linalg::Conv1DNcwFcwOp;
using linalg::Conv1DOp;
using linalg::Conv2DNchwFchwOp;
using linalg::Conv2DOp;
using linalg::DotOp;
using linalg::MatmulOp;
using linalg::MatvecOp;
using linalg::PoolingNchwMaxOp;
using linalg::PoolingNcwMaxOp;
using linalg::ReduceOp;
using linalg::TransposeOp;
using linalg::VecmatOp;
using presburger::IntegerRelation;
using secret::GenericOp;
using secret::SecretType;
using secret::YieldOp;
using tensor::CollapseShapeOp;
using tensor::ExpandShapeOp;
using tensor::InsertOp;
using tensor_ext::AssignLayoutOp;
using tensor_ext::ConvertLayoutOp;
using tensor_ext::LayoutAttr;

#define GEN_PASS_DEF_LAYOUTPROPAGATION
#include "lib/Transforms/LayoutPropagation/LayoutPropagation.h.inc"

namespace {

// The result of a compatibility check for the layouts of an op's operands (cf.
// hasCompatibleArgumentLayouts). If the check fails, the presence of a
// diagnostic signals that the failure is unrecoverable and should cause the
// pass to fail. If the diagnostic is nullopt, then the failure can be
// recovered by rectifyIncompatibleOperandLayouts.
struct CompatibilityResult {
  bool compatible;
  std::optional<InFlightDiagnostic> diag;
};

void visitDebugInfo(Operation* op, DataFlowSolver* solver) {
  LLVM_DEBUG({
    llvm::dbgs() << "Visiting: " << op->getName() << "\n";
    llvm::dbgs() << "Operand secretness:\n";
    for (OpOperand& opOperand : op->getOpOperands()) {
      bool secretness = isSecret(opOperand.get(), solver);
      llvm::dbgs() << "- Operand " << opOperand.getOperandNumber() << ": "
                   << secretness << "\n";
    }
  });
}

void debugAssignLayout(Value value, Attribute layout) {
  LLVM_DEBUG(llvm::dbgs() << "Assigning layout " << layout << " to value "
                          << value << "\n");
}

std::pair<Value, LayoutAttr> convertToLayout(
    MLIRContext* ctx, mlir::IRRewriter& builder, Operation* op, Value value,
    LayoutAttr oldLayout, const IntegerRelation& newRelation,
    ArrayRef<int64_t> domainSchedule = {}) {
  builder.setInsertionPoint(op);
  LayoutAttr layoutAttr = LayoutAttr::getFromIntegerRelation(ctx, newRelation);
  ConvertLayoutOp convertLayoutOp = ConvertLayoutOp::create(
      builder, op->getLoc(), value, oldLayout, layoutAttr,
      builder.getDenseI64ArrayAttr(domainSchedule));
  convertLayoutOp->setAttr(tensor_ext::TensorExtDialect::kLayoutAttrName,
                           layoutAttr);
  Value toReplace = convertLayoutOp.getResult();
  builder.replaceUsesWithIf(value, toReplace, [&](OpOperand& operand) {
    return operand.getOwner() == op;
  });
  return std::make_pair(toReplace, layoutAttr);
}

// The outcome of folding a zero `tensor.pad` on the spatial dims into a conv's
// own `padding` parameter.
struct FoldedConvPadding {
  // What the Toeplitz matrix must be built against.
  ConvMatrixOperand matrixOperand;
  // The layout the padded operand must already carry for the fold to be valid.
  IntegerRelation targetRelation;
};

// Try to fold a zero `tensor.pad` on the spatial dims of a conv's `data`
// operand into the conv's own `padding` parameter.
//
// `matrixDataType` is the padded operand shape the Toeplitz matrix would
// otherwise be built against: the op's data type for a 1-D conv, or the FHE
// input shape recorded in the kernel info for a 2-D conv. It must be rank 3
// (N, C, W) or rank 4 (N, C, H, W), both with N=1.
//
// Returns nullopt when the pattern does not apply, in which case the caller
// keeps the unfolded path.
std::optional<FoldedConvPadding> tryFoldPadIntoConvPadding(
    Value data, RankedTensorType matrixDataType, LayoutAttr dataLayout,
    int64_t ciphertextSize,
    llvm::function_ref<IntegerRelation(RankedTensorType)> unpaddedLayout =
        nullptr) {
  int64_t rank = matrixDataType.getRank();
  if ((rank != 3 && rank != 4) || matrixDataType.getDimSize(0) != 1) {
    return std::nullopt;
  }
  // For a 2-D conv `matrixDataType` comes from the kernel info rather than from
  // `data` itself, and the kernel info is copied verbatim across rank-changing
  // ops, so its rank is not guaranteed to match the operand's layout. Comparing
  // relations over different spaces is meaningless (and asserts), so bail out.
  if (dataLayout.getIntegerRelation().getNumDomainVars() !=
      static_cast<unsigned>(rank)) {
    return std::nullopt;
  }
  // Dims 0 and 1 are (N, C); everything after them is spatial.
  size_t numSpatialDims = rank - 2;

  // DropUnitDims rewrites a rank-3 pad into
  // collapse_shape -> tensor.pad (rank 2) -> expand_shape, so peel any
  // reshape/cast chain to find the pad.
  Value cursor = data;
  tensor::PadOp padOp;
  while (Operation* def = cursor.getDefiningOp()) {
    if (auto p = dyn_cast<tensor::PadOp>(def)) {
      padOp = p;
      break;
    }
    if (isa<tensor::ExpandShapeOp, tensor::CollapseShapeOp, tensor::CastOp>(
            def)) {
      cursor = def->getOperand(0);
      continue;
    }
    break;
  }
  if (!padOp) return std::nullopt;

  Value padValue = padOp.getConstantPaddingValue();
  if (!padValue || !isZeroScalarOrSplat(padValue)) return std::nullopt;

  // A conv's `padding` parameter is a single symmetric value shared by every
  // spatial dim, so only a pad that is symmetric, equal across the spatial
  // dims, and absent on the leading dims is expressible as one, and only when
  // the bounds are static. The pad may have dropped leading unit dims.
  if (!padOp.getLow().empty() || !padOp.getHigh().empty()) return std::nullopt;
  ArrayRef<int64_t> low = padOp.getStaticLow();
  ArrayRef<int64_t> high = padOp.getStaticHigh();
  if (low.size() < numSpatialDims || low.size() != high.size()) {
    return std::nullopt;
  }
  int64_t p = low[low.size() - numSpatialDims];
  if (p <= 0) return std::nullopt;
  for (size_t i = 0; i < low.size(); ++i) {
    int64_t expectedPad = (low.size() - i <= numSpatialDims) ? p : 0;
    if (low[i] != expectedPad || high[i] != expectedPad) return std::nullopt;
  }

  // The reshape chain above means the pad's spatial dims are not guaranteed to
  // be this conv operand's spatial dims, so validate before building a type
  // from them.
  std::optional<ConvMatrixOperand> matrixOperand =
      foldConvSpatialPadding(matrixDataType, p);
  if (!matrixOperand) return std::nullopt;

  // The layout we expect on the padded value: the unpadded layout (row-major
  // unless `unpaddedLayout` says otherwise) with each spatial index shifted by
  // `p`. If the actual layout is anything else (a conversion intervened, a
  // different producer layout, reshapes that did not cancel) do not fold.
  IntegerRelation expected =
      unpaddedLayout
          ? unpaddedLayout(matrixOperand->dataType)
          : getRowMajorLayoutRelation(matrixOperand->dataType, ciphertextSize);
  unsigned domainOffset =
      expected.getVarKindOffset(presburger::VarKind::Domain);
  for (int64_t dim = 2; dim < rank; ++dim) {
    expected = shiftVar(expected, domainOffset + dim, p);
  }
  if (!isRelationEqual(dataLayout.getIntegerRelation(), expected)) {
    LLVM_DEBUG(llvm::dbgs()
               << "conv found a pad of " << p
               << " but the operand layout does not match the shifted "
                  "unpadded layout; not folding\n");
    return std::nullopt;
  }

  LLVM_DEBUG(llvm::dbgs() << "conv folding tensor.pad of " << p
                          << " into the conv padding parameter\n");
  return FoldedConvPadding{*matrixOperand, expected};
}

// Return a copy of the kernel info associated with the value, with the new
// result shape. If the value does not have a kernel info, return an empty
// Attribute. Use it only for a result whose layout is the value's layout
// (reshaped, sliced or padded): the gap factor describes that layout, so a
// result with a new layout takes makeUngappedKernelInfoAttr instead.
Attribute layoutPreservingKernelInfo(Value value,
                                     ArrayRef<int64_t> resultShape) {
  auto kernelInfo = findAttributeAssociatedWith(value, kKernelInfoAttrName);
  if (succeeded(kernelInfo)) {
    auto info = getKernelInfo(kernelInfo.value()).value();
    info.resultShape = llvm::to_vector(resultShape);
    return makeKernelInfoAttr(value.getContext(), info);
  }
  return Attribute{};
}

Attribute makeUngappedKernelInfoAttr(MLIRContext* ctx,
                                     ArrayRef<int64_t> resultShape) {
  return makeKernelInfoAttr(
      ctx,
      KernelInfo{.resultShape = llvm::to_vector(resultShape), .gapFactor = 1});
}

// Return the kernel info of the first operand that has one, unchanged, for an
// op whose results keep that operand's layout. If no operand has one, return
// an empty Attribute.
Attribute findOperandKernelInfo(Operation* op) {
  for (Value operand : op->getOperands()) {
    auto info = findAttributeAssociatedWith(operand, kKernelInfoAttrName);
    if (succeeded(info)) return info.value();
  }
  return Attribute{};
}

}  // namespace

struct LayoutPropagation : impl::LayoutPropagationBase<LayoutPropagation> {
  using LayoutPropagationBase::LayoutPropagationBase;

  // Top level visit method handling common logic and dispatching to specific
  // visitOperation overloads.
  LogicalResult visitOperation(Operation* op);

  // Op-specific transfer functions
  LogicalResult visitOperation(CollapseShapeOp op);
  LogicalResult visitOperation(ExpandShapeOp op);
  LogicalResult visitOperation(BroadcastOp op);
  LogicalResult visitOperation(TransposeOp op);
  LogicalResult visitOperation(GenericOp op);
  LogicalResult visitOperation(ReduceOp op);
  LogicalResult visitOperation(Conv1DOp op);
  LogicalResult visitOperation(Conv1DNcwFcwOp op);
  LogicalResult visitOperation(Conv2DOp op);
  LogicalResult visitOperation(Conv2DNchwFchwOp op);
  LogicalResult visitOperation(VecmatOp op);
  LogicalResult visitOperation(MatvecOp op);
  LogicalResult visitOperation(MatmulOp op);
  LogicalResult visitOperation(PoolingNcwMaxOp op);
  LogicalResult visitOperation(PoolingNchwMaxOp op);
  LogicalResult visitOperation(BatchMatmulOp op);
  LogicalResult visitOperation(DotOp op);
  LogicalResult visitOperation(YieldOp op);
  LogicalResult visitOperation(affine::AffineForOp op);
  LogicalResult visitOperation(func::FuncOp op);
  LogicalResult visitOperation(func::ReturnOp op);
  LogicalResult visitOperation(tensor::ExtractOp op);
  LogicalResult visitOperation(tensor::InsertOp op);
  LogicalResult visitOperation(tensor::InsertSliceOp op);
  LogicalResult visitPartialInsertIntoZeros(tensor::InsertSliceOp op);
  LogicalResult visitOperation(tensor::ExtractSliceOp op);
  LogicalResult visitOperation(tensor::PadOp op);

  // Determine if the operation arguments have compatible layouts for the
  // given op. If the check fails, the CompatibilityResult::compatible field
  // is false. If there is also a diagnostic populated in the result, the
  // failure is unrecoverable.
  CompatibilityResult hasCompatibleArgumentLayouts(Operation* op);

  // Op-specific compatibility functions
  CompatibilityResult hasCompatibleArgumentLayouts(DotOp op);
  CompatibilityResult hasCompatibleArgumentLayouts(Conv1DOp op);
  CompatibilityResult hasCompatibleArgumentLayouts(Conv1DNcwFcwOp op);
  CompatibilityResult hasCompatibleArgumentLayouts(Conv2DOp op);
  CompatibilityResult hasCompatibleArgumentLayouts(Conv2DNchwFchwOp op);
  CompatibilityResult hasCompatibleArgumentLayouts(ReduceOp op);
  CompatibilityResult hasCompatibleArgumentLayouts(VecmatOp op);
  CompatibilityResult hasCompatibleArgumentLayouts(MatvecOp op);
  CompatibilityResult hasCompatibleArgumentLayouts(MatmulOp op);
  CompatibilityResult hasCompatibleArgumentLayouts(BatchMatmulOp op);
  CompatibilityResult hasCompatibleArgumentLayouts(tensor::InsertSliceOp op);

  // Insert conversion ops to rectify incompatible operand layouts
  void rectifyIncompatibleOperandLayouts(Operation* op);

  // Op-specific overrides
  void rectifyIncompatibleOperandLayouts(DotOp op);
  void rectifyIncompatibleOperandLayouts(ReduceOp op);
  void rectifyIncompatibleOperandLayouts(tensor::InsertOp op);
  void rectifyIncompatibleOperandLayouts(tensor::InsertSliceOp op);

  // Return the default layout for a given type
  FailureOr<LayoutAttr> defaultLayoutForType(Type type);
  FailureOr<LayoutAttr> defaultLayoutForScalarType(Type type);

  // Create an assign_layout op for the given value, and return the resulting
  // op. The given builder should have its insertion point set before calling.
  FailureOr<AssignLayoutOp> assignDefaultLayoutForOpOperand(
      Operation* op, Value operand, IRRewriter& builder);

  // The conv/matvec kernels add the init (bias) operand directly to the
  // kernel output, which is packed per the op's result layout — for strided
  // convs a pixel-shuffled "gap" layout, NOT the row-major layout the init
  // gets by default. Force the init operand's layout to match the result
  // layout (a free re-packing for the usual plaintext-constant bias).
  LogicalResult alignInitWithResultLayout(Operation* op, Value init,
                                          Attribute resultLayoutAttr);

  // Helper to pass layouts through generic ops
  void passLayoutThroughOp(Operation* op);

  // Add an op attribute denoting the layouts of the op results. Assumes the
  // assignedLayouts map contains the layout for the result SSA values already.
  // Without `kernelInfoAttr`, each tensor result gets an ungapped kernel info:
  // an op that keeps an operand's layout must pass that operand's kernel info.
  void setResultLayoutAttr(Operation* op, Attribute kernelInfoAttr = {});

  // Fails when `op`'s kernel, whose packing spans `slots` values per
  // ciphertext, needs more than minSlotCount slots. The failure is silent and
  // records the power of two that fits in requiredSlotCount, for
  // runOnOperation to retry with, unless `slots` exceeds the slots of the
  // backend's largest ring, which is a compile error.
  LogicalResult requireSlots(Operation* op, int64_t slots);

  // Assigns layouts to the whole IR, packing them for minSlotCount slots.
  LogicalResult propagate();

  void runOnOperation() override;

  LayoutAttr getComposedLayoutAttr(Value v) {
    Attribute attr = assignedLayouts.at(v);
    if (auto layoutAttr = dyn_cast<LayoutAttr>(attr)) {
      return layoutAttr;
    }
    if (auto arrayAttr = dyn_cast<ArrayAttr>(attr)) {
      auto layoutAttrs = arrayAttr.getAsRange<LayoutAttr>();
      auto it = layoutAttrs.begin();
      presburger::IntegerRelation composedRel = (*it).getIntegerRelation();
      ++it;
      for (; it != layoutAttrs.end(); ++it) {
        composedRel.compose((*it).getIntegerRelation());
      }
      return LayoutAttr::getFromIntegerRelation(&getContext(), composedRel);
    }
    llvm_unreachable("unexpected attribute type in assignedLayouts");
  }

  DenseMap<Value, Attribute> assignedLayouts;
  DataFlowSolver* solver;
  // The backend's largest ring degree, and the slots its ciphertexts hold. 0
  // when the module names no backend or the backend sets no limit.
  int64_t maxRingDegree = 0;
  int64_t maxSlotCount = 0;
  int64_t requiredSlotCount = 0;
};

FailureOr<AssignLayoutOp> LayoutPropagation::assignDefaultLayoutForOpOperand(
    Operation* op, Value operand, IRRewriter& builder) {
  FailureOr<LayoutAttr> layout = failure();
  auto existingLayout = findAttributeAssociatedWith(
      operand, tensor_ext::TensorExtDialect::kLayoutAttrName);
  if (succeeded(existingLayout)) {
    if (auto layoutAttr = dyn_cast<LayoutAttr>(*existingLayout)) {
      layout = layoutAttr;
    }
  }

  if (failed(layout)) {
    layout = defaultLayoutForType(operand.getType());
  }
  if (failed(layout)) {
    return failure();
  }
  LayoutAttr layoutAttr = layout.value();
  AssignLayoutOp assignLayoutOp =
      AssignLayoutOp::create(builder, op->getLoc(), operand, layoutAttr);
  setAttributeAssociatedWith(assignLayoutOp.getResult(),
                             tensor_ext::TensorExtDialect::kLayoutAttrName,
                             layoutAttr);
  Value toReplace = assignLayoutOp.getResult();
  // This may create duplicate layout assignment ops, and we expect CSE
  // to later clean them up. Otherwise we risk replacing a use of the
  // cleartext value in some other context.
  builder.replaceUsesWithIf(operand, toReplace, [&](OpOperand& otherOperand) {
    return otherOperand.getOwner() == op;
  });
  debugAssignLayout(toReplace, layoutAttr);
  assignedLayouts.insert({toReplace, layoutAttr});

  return assignLayoutOp;
}

LogicalResult LayoutPropagation::visitOperation(Operation* op) {
  visitDebugInfo(op, solver);

  if (!isa<func::FuncOp, func::ReturnOp, GenericOp, YieldOp, AssignLayoutOp>(
          op) &&
      !isSecret(op->getOperands(), solver) &&
      !isSecret(op->getResults(), solver)) {
    LLVM_DEBUG(llvm::dbgs()
               << "Skipping op " << op->getName()
               << " because its operands and results are non-secret, or it is "
                  "in a special allowlist of ops to ignore\n");
    return success();
  }

  // If an operand has no layout, it may for example be produced as a plaintext
  // constant, such as a zero-valued tensor for the initializer of a reduction.
  // In this case, we insert a layout assignment.
  for (OpOperand& opOperand : op->getOpOperands()) {
    Value operand = opOperand.get();
    if (!assignedLayouts.contains(operand)) {
      // Some operations may function properly with operands that have no
      // layout, e.g., a tensor_ext.rotate op doesn't need a layout for the
      // shift operand, and a tensor.insert op has a kernel that can work with a
      // cleartext scalar operand (and is, in fact, more efficient than when the
      // scalar operand is packed).
      if (auto layoutReqIface =
              dyn_cast<OperandLayoutRequirementOpInterface>(op)) {
        bool secretness = isSecret(opOperand.get(), solver);
        if (!layoutReqIface.operandRequiresLayout(opOperand.getOperandNumber(),
                                                  secretness)) {
          LLVM_DEBUG(
              llvm::dbgs()
              << "OperandLayoutRequirementOpInterface ensures us that operand "
              << opOperand.getOperandNumber() << " of op " << op->getName()
              << " does not need a layout.\n");
          continue;
        }
      }

      LLVM_DEBUG(llvm::dbgs() << "operand has no layout: " << operand << "\n");
      mlir::IRRewriter builder(&getContext());
      builder.setInsertionPoint(op);
      if (failed(assignDefaultLayoutForOpOperand(op, operand, builder)))
        return op->emitError()
               << "Failed to assign default layout to operand " << operand;
    }
  }

  auto [compatible, diag] = hasCompatibleArgumentLayouts(op);
  if (!compatible) {
    LLVM_DEBUG(llvm::dbgs() << "Argument layouts for " << op->getName()
                            << " are incompatible\n");
    if (diag.has_value()) {
      // An InFlightDiagnostic casts to a failure()
      return diag.value();
    }
    rectifyIncompatibleOperandLayouts(op);
  }

  return TypeSwitch<Operation*, LogicalResult>(op)
      // func ops
      .Case<func::FuncOp, func::ReturnOp>(
          [&](auto op) { return visitOperation(op); })
      // secret ops
      .Case<GenericOp, YieldOp>([&](auto op) { return visitOperation(op); })
      // linalg ops
      .Case<DotOp, MatvecOp, VecmatOp, ReduceOp, BroadcastOp, TransposeOp,
            MatmulOp, BatchMatmulOp, Conv1DOp, Conv1DNcwFcwOp, Conv2DOp,
            Conv2DNchwFchwOp, PoolingNcwMaxOp, PoolingNchwMaxOp>(
          [&](auto op) { return visitOperation(op); })
      // affine ops
      .Case<affine::AffineForOp>([&](auto op) { return visitOperation(op); })
      // tensor ops
      .Case<tensor::ExtractOp, tensor::InsertOp, tensor::InsertSliceOp,
            tensor::ExtractSliceOp, tensor::PadOp, CollapseShapeOp,
            ExpandShapeOp>([&](auto op) { return visitOperation(op); })
      // AddI, AddF, mgmt.* all pass the layout through unchanged.
      .Default([&](Operation* op) {
        passLayoutThroughOp(op);
        return success();
      });
}

LogicalResult LayoutPropagation::visitOperation(func::FuncOp op) {
  // Set a default value for each secret argument
  for (Value arg : op.getArguments()) {
    if (!isSecret(arg, solver)) {
      // Cleartext arguments don't get layouts, they are later given
      // assign_layout ops and materialized to plaintexts server-side.
      continue;
    }
    FailureOr<LayoutAttr> layout = failure();
    auto existingLayout = findAttributeAssociatedWith(
        arg, tensor_ext::TensorExtDialect::kLayoutAttrName);
    if (succeeded(existingLayout)) {
      if (auto layoutAttr = dyn_cast<LayoutAttr>(*existingLayout)) {
        layout = layoutAttr;
      }
    }
    if (failed(layout)) {
      layout = defaultLayoutForType(arg.getType());
    }
    if (failed(layout)) {
      return op->emitOpError()
             << "Failed to assign default layout to func argument " << arg;
    }
    debugAssignLayout(arg, layout.value());
    assignedLayouts.insert({arg, layout.value()});
    setAttributeAssociatedWith(
        arg, tensor_ext::TensorExtDialect::kLayoutAttrName, layout.value());

    // Set a default kernel info for each secret argument.
    if (auto tensorType = dyn_cast<RankedTensorType>(
            cast<SecretType>(arg.getType()).getValueType())) {
      setAttributeAssociatedWith(
          arg, kKernelInfoAttrName,
          makeUngappedKernelInfoAttr(arg.getContext(), tensorType.getShape()));
    }
  }

  // Func result attrs are handled by the ReturnOp
  return success();
}

LogicalResult LayoutPropagation::visitOperation(func::ReturnOp op) {
  func::FuncOp func = op->getParentOfType<func::FuncOp>();
  for (OpOperand& operand : op->getOpOperands()) {
    if (!assignedLayouts.contains(operand.get())) {
      if (isSecret(operand.get(), solver)) {
        return op->emitError("secret return value has no assigned layout");
      }

      // It needs no layout.
      continue;
    }
    Attribute layout = assignedLayouts.at(operand.get());
    func.setResultAttr(operand.getOperandNumber(),
                       tensor_ext::TensorExtDialect::kLayoutAttrName, layout);
  }
  return success();
}

LogicalResult LayoutPropagation::visitOperation(GenericOp op) {
  // Every block argument has the same layout as its corresponding operand.
  for (OpOperand& operand : op->getOpOperands()) {
    if (!assignedLayouts.contains(operand.get())) {
      // Assume it is not a tensor type and doesn't need a layout.
      continue;
    }
    Attribute layout = assignedLayouts.at(operand.get());
    BlockArgument blockArg =
        op.getRegion().getArgument(operand.getOperandNumber());
    assignedLayouts.insert({blockArg, layout});
    setAttributeAssociatedWith(
        blockArg, tensor_ext::TensorExtDialect::kLayoutAttrName, layout);
    debugAssignLayout(blockArg, layout);
    // Pass through kernel info
    auto kernelInfo =
        findAttributeAssociatedWith(operand.get(), kKernelInfoAttrName);
    if (succeeded(kernelInfo)) {
      setAttributeAssociatedWith(blockArg, kKernelInfoAttrName,
                                 kernelInfo.value());
    }
  }
  // The layout of the result of the generic op is handled when the YieldOp is
  // visited.
  return success();
}

LogicalResult LayoutPropagation::visitOperation(YieldOp op) {
  // The results of the generic op has the same layouts as the yielded values
  GenericOp generic = op->getParentOfType<GenericOp>();
  for (OpOperand& operand : op->getOpOperands()) {
    Type operandType = operand.get().getType();
    if (!assignedLayouts.contains(operand.get())) {
      // If it's a tensor type, it may be something like a tensor.empty()
      // that would not be assigned a layout earlier in the walk, because
      // it does not depend on any secret information. In this case, use the
      // default layout.
      LLVM_DEBUG(llvm::dbgs() << "No layout assigned to operand "
                              << operand.get() << ", using default layout\n");
      if (isa<RankedTensorType>(operandType)) {
        FailureOr<LayoutAttr> layout = defaultLayoutForType(operandType);
        if (failed(layout)) {
          return failure();
        }
        LayoutAttr layoutAttr = layout.value();
        debugAssignLayout(operand.get(), layoutAttr);
        assignedLayouts.insert({operand.get(), layoutAttr});
      } else {
        // Assume it is not a tensor type and doesn't need a layout.
        continue;
      }
    }
    Attribute layout = assignedLayouts.at(operand.get());
    Value result = generic.getResult(operand.getOperandNumber());
    assignedLayouts.insert({result, layout});
    debugAssignLayout(result, layout);
    setAttributeAssociatedWith(
        result, tensor_ext::TensorExtDialect::kLayoutAttrName, layout);
  }
  return success();
}

LogicalResult LayoutPropagation::visitOperation(CollapseShapeOp op) {
  // Reassociate the dimensions to collapse. For e.g. if we collapse d0 x d1 x
  // d2 to d' then we need to construct the row-major relation from (d0, d1, d2)
  // -> d'. Then the relation on the collapsed tensor will be the composition
  // from d' -> (d0, d1, d2) -> (ct, slot).
  auto rowMajorRelation = getCollapsedRelation(
      op.getSrcType(), op.getResultType(), op.getReassociationIndices());

  auto tensor = op.getSrc();
  LayoutAttr inputLayout = getComposedLayoutAttr(tensor);
  IntegerRelation relation = inputLayout.getIntegerRelation();

  relation.applyDomain(rowMajorRelation);
  MLIRContext* ctx = &getContext();
  LayoutAttr resultLayoutAttr =
      LayoutAttr::getFromIntegerRelation(ctx, relation);
  Attribute kernelInfoAttr =
      layoutPreservingKernelInfo(tensor, op.getResultType().getShape());

  assignedLayouts.insert({op.getResult(), resultLayoutAttr});
  setResultLayoutAttr(op, kernelInfoAttr);
  debugAssignLayout(op.getResult(), resultLayoutAttr);
  return success();
}

LogicalResult LayoutPropagation::visitOperation(ExpandShapeOp op) {
  // Only support rank-reduced types for now, i.e., where the expanded shape
  // only adds static dimensions of size 1.
  SliceVerificationResult res =
      isRankReducedType(op.getResultType(), op.getSrcType());
  if (res != SliceVerificationResult::Success)
    return op->emitError(
        "Only rank-reduced types are supported for ExpandShapeOp");

  auto tensor = op.getSrc();
  LayoutAttr inputLayout = getComposedLayoutAttr(tensor);
  IntegerRelation relation = inputLayout.getIntegerRelation();
  IntegerRelation expandedRelation = expandDimensions(
      relation, op.getResultType(), op.getReassociationIndices());

  MLIRContext* ctx = &getContext();
  LayoutAttr resultLayoutAttr =
      LayoutAttr::getFromIntegerRelation(ctx, expandedRelation);
  Attribute kernelInfoAttr =
      layoutPreservingKernelInfo(tensor, op.getResultType().getShape());

  assignedLayouts.insert({op.getResult(), resultLayoutAttr});
  setResultLayoutAttr(op, kernelInfoAttr);
  debugAssignLayout(op.getResult(), resultLayoutAttr);
  return success();
}

LogicalResult LayoutPropagation::visitOperation(VecmatOp op) {
  auto vecmatOp = cast<linalg::ContractionOpInterface>(*op);
  auto vec = vecmatOp.lhs();
  auto vecType = cast<RankedTensorType>(vec.getType());
  auto matrix = vecmatOp.rhs();
  if (!isSecret(vec, solver) || isSecret(matrix, solver)) {
    return failure();
  }

  MLIRContext* ctx = &getContext();
  mlir::IRRewriter builder(ctx);

  // Each ciphertext holds the whole vector, or a whole diagonal of the matrix.
  ArrayRef<int64_t> matrixShape =
      cast<RankedTensorType>(matrix.getType()).getShape();
  if (failed(requireSlots(op, std::max(matrixShape[0], matrixShape[1])))) {
    return failure();
  }

  // Assign a row major layout to the input vec.
  LayoutAttr vecLayout = getComposedLayoutAttr(vec);
  if (!isRelationRowMajor(vecType, minSlotCount,
                          vecLayout.getIntegerRelation())) {
    // Insert a layout conversion op to make the vec layout row major
    auto [toReplace, newVecLayoutAttr] =
        convertToLayout(ctx, builder, op, vec, vecLayout,
                        getRowMajorLayoutRelation(vecType, minSlotCount));
    debugAssignLayout(toReplace, newVecLayoutAttr);
    assignedLayouts.insert({toReplace, newVecLayoutAttr});
    vec = toReplace;
  }

  // Assign or change the filter matrix to a diagonal layout. For a vecmat
  // operation, we need the diagonals to be extracted from the transpose.
  // So we get the regular diagonal layout for the transpose matrix type, and
  // then swap the dimensions.
  auto matrixType = cast<RankedTensorType>(matrix.getType());
  auto matrixTransposeType = RankedTensorType::get(
      {matrixType.getDimSize(1), matrixType.getDimSize(0)},
      matrixType.getElementType());
  LayoutAttr matrixLayout = getComposedLayoutAttr(matrix);
  IntegerRelation matrixLayoutRelation = matrixLayout.getIntegerRelation();
  auto domainOffset = matrixLayout.getIntegerRelation().getVarKindOffset(
      presburger::VarKind::Domain);
  auto clonedMatrixRelation = matrixLayoutRelation.clone();
  clonedMatrixRelation->swapVar(domainOffset, domainOffset + 1);
  if (!isRelationSquatDiagonal(matrixTransposeType, minSlotCount,
                               *clonedMatrixRelation)) {
    // Insert a layout conversion op to make the matrix layout squat diagonal
    auto [toReplace, newMatrixLayoutAttr] = convertToLayout(
        ctx, builder, op, matrix, matrixLayout,
        getDiagonalLayoutRelation(matrixTransposeType, minSlotCount));
    debugAssignLayout(toReplace, newMatrixLayoutAttr);
    assignedLayouts.insert({toReplace, newMatrixLayoutAttr});
    matrix = toReplace;
  }

  // The output is a row-major vector, so it is not gapped.
  auto result = vecmatOp->getResult(0);
  RankedTensorType outputType = cast<RankedTensorType>(result.getType());
  IntegerRelation outputLayoutResult =
      getRowMajorLayoutRelation(outputType, minSlotCount);
  LayoutAttr outputLayoutAttr =
      LayoutAttr::getFromIntegerRelation(ctx, outputLayoutResult);
  Attribute kernelInfoAttr =
      makeUngappedKernelInfoAttr(ctx, outputType.getShape());

  assignedLayouts.insert({result, outputLayoutAttr});
  setResultLayoutAttr(op, kernelInfoAttr);
  debugAssignLayout(result, outputLayoutAttr);

  auto kernelAttr =
      secret::KernelAttr::get(ctx, KernelName::VecmatDiagonal, /*force=*/false);
  op->setAttr(secret::SecretDialect::kKernelAttrName, kernelAttr);

  return success();
}

LogicalResult LayoutPropagation::visitOperation(BroadcastOp op) {
  auto input = op.getInput();
  LayoutAttr inputLayout = getComposedLayoutAttr(input);
  Value result = op->getResult(0);
  auto inputType = cast<RankedTensorType>(input.getType());
  auto resultType = cast<RankedTensorType>(result.getType());
  MLIRContext* ctx = &getContext();

  // If the input is in cyclic layout and the result can be packed in a
  // cyclic layout, the result is assigned the cyclic layout (which
  // lowers to zero-cost). Otherwise, if a user combines the result with a
  // secret value of the same type that already has a layout (e.g., a
  // squeeze-excite scale multiplied into a feature map), use that layout so
  // the user needs no conversion. Layouts are assigned in program order, so
  // this applies only when the sibling is defined before the broadcast;
  // otherwise, assign the row-major default layout. A new layout is not
  // gapped. A borrowed one takes the sibling's kernel info too, because the
  // elementwise user inherits kernel info from its first operand, which in
  // torch's operand order is the broadcast.
  LayoutAttr resultLayoutAttr;
  Attribute kernelInfoAttr =
      makeUngappedKernelInfoAttr(ctx, resultType.getShape());
  IntegerRelation cyclicResultRel =
      getCyclicLayoutRelation(resultType, minSlotCount);
  Value sibling;
  for (Operation* user : result.getUsers()) {
    for (Value operand : user->getOperands()) {
      if (operand != result && operand.getType() == resultType &&
          assignedLayouts.contains(operand) && isSecret(operand, solver)) {
        sibling = operand;
        break;
      }
    }
    if (sibling) break;
  }
  if (isRelationCyclic(inputType, minSlotCount,
                       inputLayout.getIntegerRelation()) &&
      isRelationCyclic(resultType, minSlotCount, cyclicResultRel)) {
    resultLayoutAttr = LayoutAttr::getFromIntegerRelation(ctx, cyclicResultRel);
  } else if (sibling) {
    resultLayoutAttr = getComposedLayoutAttr(sibling);
    auto siblingKernelInfo =
        findAttributeAssociatedWith(sibling, kKernelInfoAttrName);
    if (succeeded(siblingKernelInfo)) kernelInfoAttr = *siblingKernelInfo;
  } else {
    resultLayoutAttr = LayoutAttr::getFromIntegerRelation(
        ctx, getRowMajorLayoutRelation(resultType, minSlotCount));
  }

  assignedLayouts.insert({result, resultLayoutAttr});
  setResultLayoutAttr(op, kernelInfoAttr);
  debugAssignLayout(result, resultLayoutAttr);
  return success();
}

LogicalResult LayoutPropagation::visitOperation(TransposeOp op) {
  // The result layout is the input relation with its domain variables
  // permuted: result index (j_0, ..., j_r) reads the slot of input index
  // (j_perm[0], ..., j_perm[r]), so the packed data is unchanged and the
  // transpose materializes as a retype. Consumers needing a materialized
  // layout get a convert_layout from the ordinary rectification path.
  auto input = op.getInput();
  LayoutAttr inputLayout = getComposedLayoutAttr(input);
  IntegerRelation relation = getTransposedRelation(
      inputLayout.getIntegerRelation(), op.getPermutation());

  Value result = op->getResult(0);
  auto resultType = cast<RankedTensorType>(result.getType());
  MLIRContext* ctx = &getContext();
  LayoutAttr resultLayoutAttr =
      LayoutAttr::getFromIntegerRelation(ctx, relation);
  Attribute kernelInfoAttr =
      layoutPreservingKernelInfo(input, resultType.getShape());
  assignedLayouts.insert({result, resultLayoutAttr});
  setResultLayoutAttr(op, kernelInfoAttr);
  debugAssignLayout(result, resultLayoutAttr);
  return success();
}

LogicalResult LayoutPropagation::visitOperation(MatvecOp op) {
  auto matvecOp = cast<linalg::ContractionOpInterface>(*op);
  auto matrix = matvecOp.lhs();
  auto matrixType = cast<RankedTensorType>(matrix.getType());

  // TODO(#1597): a layout optimizer should really be selecting the diagonal
  // layout instead of this pass.

  // Each ciphertext holds a whole diagonal of the matrix.
  if (failed(requireSlots(
          op, std::max(matrixType.getDimSize(0), matrixType.getDimSize(1))))) {
    return failure();
  }

  LayoutAttr matrixLayout = getComposedLayoutAttr(matrix);
  // The Halevi-Shoup kernel (all we support at this time) requires one
  // ciphertext per matrix row.
  if (!isRelationSquatDiagonal(matrixType, minSlotCount,
                               matrixLayout.getIntegerRelation())) {
    // Insert a layout conversion op to make the matrix layout squat diagonal
    MLIRContext* ctx = &getContext();
    mlir::IRRewriter builder(ctx);
    auto [toReplace, newMatrixLayoutAttr] =
        convertToLayout(ctx, builder, op, matrix, matrixLayout,
                        getDiagonalLayoutRelation(matrixType, minSlotCount));
    debugAssignLayout(toReplace, newMatrixLayoutAttr);
    assignedLayouts.insert({toReplace, newMatrixLayoutAttr});
    matrix = toReplace;
  }

  // We also require the input to be row-major.
  auto vector = matvecOp.rhs();
  auto vectorType = cast<RankedTensorType>(vector.getType());
  LayoutAttr vectorLayout = getComposedLayoutAttr(vector);
  if (!isRelationRowMajor(vectorType, minSlotCount,
                          vectorLayout.getIntegerRelation())) {
    // Insert a layout conversion op to make the matrix layout squat diagonal
    MLIRContext* ctx = &getContext();
    mlir::IRRewriter builder(ctx);
    auto [toReplace, newVectorLayoutAttr] =
        convertToLayout(ctx, builder, op, vector, vectorLayout,
                        getRowMajorLayoutRelation(vectorType, minSlotCount));
    debugAssignLayout(toReplace, newVectorLayoutAttr);
    assignedLayouts.insert({toReplace, newVectorLayoutAttr});
    vector = toReplace;
  }

  // Always one result, and for the kernels we have right now it's always a
  // row-major replicated vector. Since the matrix may be rectangular, the
  // output layout may have different alignment from the input layout.
  auto result = matvecOp->getResult(0);
  RankedTensorType outputType = cast<RankedTensorType>(result.getType());
  FailureOr<LayoutAttr> outputLayoutResult = defaultLayoutForType(outputType);
  if (failed(outputLayoutResult)) {
    return failure();
  }
  LayoutAttr resultLayout = outputLayoutResult.value();
  // The matrix is usually a plaintext without kernel info, and the vector's may
  // describe a gapped layout the kernel does not produce.
  Attribute kernelInfoAttr =
      makeUngappedKernelInfoAttr(&getContext(), outputType.getShape());

  assignedLayouts.insert({result, resultLayout});
  setResultLayoutAttr(op, kernelInfoAttr);
  debugAssignLayout(result, resultLayout);

  // Add secret.kernel attribute for MatvecDiagonal
  MLIRContext* ctx = &getContext();
  auto kernelAttr =
      secret::KernelAttr::get(ctx, KernelName::MatvecDiagonal, /*force=*/false);
  op->setAttr(secret::SecretDialect::kKernelAttrName, kernelAttr);

  return success();
}

LogicalResult LayoutPropagation::visitOperation(DotOp op) {
  LLVM_DEBUG(llvm::dbgs() << "visitOperation(DotOp): " << op << "\n");
  Value result = op.getResult(0);
  FailureOr<LayoutAttr> layout = defaultLayoutForType(result.getType());
  if (failed(layout)) {
    return failure();
  }
  // The result has the default layout, so it is not gapped.
  Attribute kernelInfoAttr = makeUngappedKernelInfoAttr(
      &getContext(), cast<RankedTensorType>(result.getType()).getShape());
  assignedLayouts.insert({result, layout.value()});
  setResultLayoutAttr(op, kernelInfoAttr);
  debugAssignLayout(result, layout.value());

  // Add secret.kernel attribute for Dot
  MLIRContext* ctx = &getContext();
  auto kernelAttr =
      secret::KernelAttr::get(ctx, KernelName::Dot, /*force=*/false);
  op->setAttr(secret::SecretDialect::kKernelAttrName, kernelAttr);

  return success();
}

LogicalResult LayoutPropagation::alignInitWithResultLayout(
    Operation* op, Value init, Attribute resultLayoutAttr) {
  MLIRContext* ctx = &getContext();
  LayoutAttr targetLayout;
  if (auto arrayAttr = dyn_cast<ArrayAttr>(resultLayoutAttr)) {
    targetLayout = LayoutAttr::composeLayouts(arrayAttr, ctx);
  } else {
    targetLayout = dyn_cast<LayoutAttr>(resultLayoutAttr);
  }
  if (!targetLayout) {
    return op->emitError() << "expected a layout for the op result";
  }

  if (!assignedLayouts.contains(init)) {
    return op->emitError() << "init operand has no assigned layout";
  }
  LayoutAttr initLayout = getComposedLayoutAttr(init);
  if (initLayout == targetLayout ||
      isRelationEqual(initLayout.getIntegerRelation(),
                      targetLayout.getIntegerRelation())) {
    return success();
  }

  LLVM_DEBUG(llvm::dbgs() << "init layout does not match the kernel's result "
                             "layout, inserting layout conversion.\n");
  mlir::IRRewriter builder(ctx);
  auto [toReplace, newInitLayoutAttr] = convertToLayout(
      ctx, builder, op, init, initLayout, targetLayout.getIntegerRelation());
  debugAssignLayout(toReplace, newInitLayoutAttr);
  assignedLayouts.insert({toReplace, newInitLayoutAttr});
  return success();
}

LogicalResult LayoutPropagation::visitOperation(Conv1DOp op) {
  LLVM_DEBUG(llvm::dbgs() << "Specializing visitor on Conv1DOp\n");
  Value data = op.getInputs().front();
  Value filter = op.getInputs().back();
  auto dataType = cast<RankedTensorType>(data.getType());
  auto filterType = cast<RankedTensorType>(filter.getType());

  // Flattened data must fit into the ciphertext size.
  if (failed(requireSlots(op, dataType.getNumElements()))) {
    return failure();
  }

  MLIRContext* ctx = &getContext();
  mlir::IRRewriter builder(ctx);

  // TODO(#1597): a layout optimizer should really be selecting the
  // layout instead of this pass.
  LayoutAttr dataLayout = getComposedLayoutAttr(data);
  if (!isRelationRowMajor(dataType, minSlotCount,
                          dataLayout.getIntegerRelation())) {
    LLVM_DEBUG(llvm::dbgs() << "conv_1d data input is not row major, inserting "
                               "layout conversion.\n");
    auto [toReplace, newDataLayoutAttr] =
        convertToLayout(ctx, builder, op, data, dataLayout,
                        getRowMajorLayoutRelation(dataType, minSlotCount));
    debugAssignLayout(toReplace, newDataLayoutAttr);
    assignedLayouts.insert({toReplace, newDataLayoutAttr});
  }

  // The kernel for this operation requires expanding the conv filter matrix
  // into a larger matrix and then diagonalizing.
  LayoutAttr filterLayout = getComposedLayoutAttr(filter);
  if (!isRelationConvFilterDiagonalized(filterType, dataType, /*padding=*/0,
                                        minSlotCount,
                                        filterLayout.getIntegerRelation())) {
    LLVM_DEBUG(llvm::dbgs() << "conv_1d filter input is not diagonalized, "
                               "inserting layout conversion.\n");
    // Insert a layout conversion op to make the matrix layout expanded and
    // squat diagonal
    auto convRelation = getConvFilterDiagonalizedRelation(
        filterType, dataType, /*padding=*/0, minSlotCount);
    if (failed(convRelation)) {
      return failure();
    }
    auto [toReplace, newFilterLayoutAttr] = convertToLayout(
        ctx, builder, op, filter, filterLayout, convRelation.value());
    debugAssignLayout(toReplace, newFilterLayoutAttr);
    assignedLayouts.insert({toReplace, newFilterLayoutAttr});
  }
  // Always one result, and for the kernels we have right now it's always a
  // row-major replicated vector. Since the
  // output matrix will have different shape than the input, assign the new
  // layout.
  auto result = op->getResult(0);
  RankedTensorType outputType = cast<RankedTensorType>(result.getType());
  FailureOr<LayoutAttr> outputLayoutResult = defaultLayoutForType(outputType);
  if (failed(outputLayoutResult)) {
    return failure();
  }
  LayoutAttr resultLayout = outputLayoutResult.value();
  // The kernel reads row-major data, so the result is not gapped.
  Attribute kernelInfoAttr =
      makeUngappedKernelInfoAttr(ctx, outputType.getShape());

  assignedLayouts.insert({result, resultLayout});
  setResultLayoutAttr(op, kernelInfoAttr);
  auto kernelAttr =
      secret::KernelAttr::get(ctx, KernelName::MatvecDiagonal, /*force=*/false);
  op->setAttr(secret::SecretDialect::kKernelAttrName, kernelAttr);

  return alignInitWithResultLayout(op, op.getOutputs().front(), resultLayout);
}

LogicalResult LayoutPropagation::visitOperation(Conv2DOp op) {
  LLVM_DEBUG(llvm::dbgs() << "Specializing visitor on Conv2DOp\n");
  Value data = op.getInputs().front();
  Value filter = op.getInputs().back();
  auto dataType = cast<RankedTensorType>(data.getType());
  auto filterType = cast<RankedTensorType>(filter.getType());

  // Flattened data must fit into the ciphertext size.
  if (failed(requireSlots(op, dataType.getNumElements()))) {
    return failure();
  }

  MLIRContext* ctx = &getContext();
  mlir::IRRewriter builder(ctx);

  // TODO(#1597): a layout optimizer should really be selecting the
  // layout instead of this pass.
  LayoutAttr dataLayout = getComposedLayoutAttr(data);
  if (!isRelationRowMajor(dataType, minSlotCount,
                          dataLayout.getIntegerRelation())) {
    LLVM_DEBUG(llvm::dbgs() << "conv_2d data input is not row major, inserting "
                               "layout conversion.\n");
    auto [toReplace, newDataLayoutAttr] =
        convertToLayout(ctx, builder, op, data, dataLayout,
                        getRowMajorLayoutRelation(dataType, minSlotCount));
    debugAssignLayout(toReplace, newDataLayoutAttr);
    assignedLayouts.insert({toReplace, newDataLayoutAttr});
  }

  // The kernel for this operation requires expanding the conv filter matrix
  // into a larger matrix and then diagonalizing.
  LayoutAttr filterLayout = getComposedLayoutAttr(filter);
  if (!isRelationConvFilterDiagonalized(filterType, dataType, /*padding=*/0,
                                        minSlotCount,
                                        filterLayout.getIntegerRelation())) {
    LLVM_DEBUG(llvm::dbgs() << "conv_2d filter input is not diagonalized, "
                               "inserting layout conversion.\n");
    // Insert a layout conversion op to make the matrix layout expanded and
    // squat diagonal
    auto convRelation = getConvFilterDiagonalizedRelation(
        filterType, dataType, /*padding=*/0, minSlotCount);
    if (failed(convRelation)) {
      return failure();
    }
    auto [toReplace, newFilterLayoutAttr] = convertToLayout(
        ctx, builder, op, filter, filterLayout, convRelation.value());
    debugAssignLayout(toReplace, newFilterLayoutAttr);
    assignedLayouts.insert({toReplace, newFilterLayoutAttr});
  }
  // Always one result, and for the kernels we have right now it's always a
  // row-major replicated vector. Since the
  // output matrix will have different shape than the input, assign the new
  // layout.
  auto result = op->getResult(0);
  RankedTensorType outputType = cast<RankedTensorType>(result.getType());
  FailureOr<LayoutAttr> outputLayoutResult = defaultLayoutForType(outputType);
  if (failed(outputLayoutResult)) {
    return failure();
  }
  LayoutAttr resultLayout = outputLayoutResult.value();
  // The kernel reads row-major data, so the result is not gapped.
  Attribute kernelInfoAttr =
      makeUngappedKernelInfoAttr(ctx, outputType.getShape());

  assignedLayouts.insert({result, resultLayout});
  setResultLayoutAttr(op, kernelInfoAttr);
  auto kernelAttr =
      secret::KernelAttr::get(ctx, KernelName::MatvecDiagonal, /*force=*/false);
  op->setAttr(secret::SecretDialect::kKernelAttrName, kernelAttr);

  return alignInitWithResultLayout(op, op.getOutputs().front(), resultLayout);
}

LogicalResult LayoutPropagation::visitOperation(Conv1DNcwFcwOp op) {
  LLVM_DEBUG(llvm::dbgs() << "Specializing visitor on Conv1DNcwFcwOp\n");
  Value data = op.getInputs().front();
  Value filter = op.getInputs().back();
  auto dataType = cast<RankedTensorType>(data.getType());
  auto filterType = cast<RankedTensorType>(filter.getType());
  RankedTensorType outputType =
      cast<RankedTensorType>(op.getResult(0).getType());

  bool interchangeRows = true;

  int64_t stride = op.getStrides().getValues<int64_t>().begin()[0];

  MLIRContext* ctx = &getContext();
  mlir::IRRewriter builder(ctx);

  // Ensure data is in gapped row-major layout with current inputGap.
  // We expect 3-D tensor (N, C, W) but only support N=1.
  if (dataType.getRank() != 3 || dataType.getDimSize(0) != 1) {
    return op->emitOpError() << "Expected 3-D data tensor (N=1, C, W)";
  }

  LayoutAttr dataLayout = getComposedLayoutAttr(data);

  ConvMatrixOperand matrixOperand{dataType};
  IntegerRelation targetDataRelation =
      getRowMajorLayoutRelation(dataType, minSlotCount);
  // A fold only succeeds once `data` is proven to already carry the target
  // relation, so only the unfolded path can still need a conversion.
  bool dataLayoutMatchesTarget = false;
  if (auto folded =
          tryFoldPadIntoConvPadding(data, dataType, dataLayout, minSlotCount)) {
    matrixOperand = folded->matrixOperand;
    targetDataRelation = folded->targetRelation;
    dataLayoutMatchesTarget = true;
  }

  if (!dataLayoutMatchesTarget &&
      !isRelationEqual(dataLayout.getIntegerRelation(), targetDataRelation)) {
    LLVM_DEBUG(llvm::dbgs() << "conv_1d data input is not row major, "
                               "inserting layout conversion.\n");
    auto [toReplace, newDataLayoutAttr] =
        convertToLayout(ctx, builder, op, data, dataLayout, targetDataRelation);
    debugAssignLayout(toReplace, newDataLayoutAttr);
    assignedLayouts.insert({toReplace, newDataLayoutAttr});
  }

  // Each ciphertext holds a whole diagonal of the expanded filter matrix.
  RankedTensorType expandedFilterType = get1dConvCwFcwFilterExpandedType(
      filterType, matrixOperand.dataType, stride, matrixOperand.padding,
      interchangeRows);
  if (failed(requireSlots(op, std::max(expandedFilterType.getDimSize(0),
                                       expandedFilterType.getDimSize(1))))) {
    return failure();
  }

  // The kernel for this operation requires expanding the conv filter matrix
  // into a larger matrix and then diagonalizing.
  LayoutAttr filterLayout = getComposedLayoutAttr(filter);
  auto convRelation = get1dConvCwFcwFilterDiagonalizedRelation(
      filterType, matrixOperand.dataType, stride, matrixOperand.padding,
      minSlotCount, /*interchangeRows=*/interchangeRows);
  if (failed(convRelation)) {
    return failure();
  }
  if (!isRelationEqual(filterLayout.getIntegerRelation(),
                       convRelation.value())) {
    LLVM_DEBUG(llvm::dbgs() << "conv_1d filter input is not diagonalized, "
                               "inserting layout conversion.\n");

    // Insert a layout conversion op to make the matrix layout expanded and
    // squat diagonal. The added domain schedule ensures ISL can efficiently
    // generate a loop nest implementing the layout. However, the choice of
    // which domain indices to include is arbitrary (so long as ISL remains
    // fast).
    auto [toReplace, newFilterLayoutAttr] = convertToLayout(
        ctx, builder, op, filter, filterLayout, convRelation.value(),
        /*domainSchedule=*/{0, 1});
    debugAssignLayout(toReplace, newFilterLayoutAttr);
    assignedLayouts.insert({toReplace, newFilterLayoutAttr});
  }

  // Always one result. For a gapped output, the result will also have a
  // row-shuffled gap. Future users may need to insert a layout conversion.
  auto result = op->getResult(0);
  presburger::IntegerRelation resultRelation =
      get1dConvResultRelation(outputType, stride, /*padding=*/0, minSlotCount,
                              /*interchangeRows=*/interchangeRows);
  LayoutAttr resultLayoutAttr =
      LayoutAttr::getFromIntegerRelation(ctx, resultRelation);
  // The stride doubles as the gap factor: the shuffled layout folds `stride`
  // output channels into each gap, so the ciphertext holds whole channel blocks
  // of `stride`. When the channel count is not a multiple of it, the layout
  // reserves the next multiple and leaves the extra channels empty; see
  // getPaddedConvChannels.
  int64_t paddedChannels =
      getPaddedConvChannels(outputType.getDimSize(1), stride);
  KernelInfo kernelInfo = {
      .inputShape = llvm::to_vector(dataType.getShape()),
      .resultShape = {outputType.getDimSize(0), paddedChannels / stride,
                      outputType.getDimSize(2) * stride},
      .gapFactor = stride};
  Attribute kernelInfoAttr = makeKernelInfoAttr(ctx, kernelInfo);

  // Record what the filter was diagonalized against, so that
  // ConvertToCiphertextSemantics rebuilds the same expanded matrix shape.
  setConvFoldedPadding(op, matrixOperand.padding);

  assignedLayouts.insert({result, resultLayoutAttr});
  setResultLayoutAttr(op, kernelInfoAttr);
  auto kernelAttr =
      secret::KernelAttr::get(ctx, KernelName::MatvecDiagonal, /*force=*/false);
  op->setAttr(secret::SecretDialect::kKernelAttrName, kernelAttr);

  return alignInitWithResultLayout(op, op.getOutputs().front(),
                                   resultLayoutAttr);
}

// A max pool lowers to one Cyclops MaxPool call over the channels laid end to
// end in one ciphertext. The windows tile each channel exactly, so no window
// crosses into the next channel. Cyclops clears the slots that no window
// reads, so the input can repeat after the data (the row-major layout) or hold
// zeros there (the compact layout). Any other input layout is converted to row
// major. The output is compact.
LogicalResult LayoutPropagation::visitOperation(PoolingNcwMaxOp op) {
  std::string reason;
  FailureOr<SupportedMaxPool> pool = getSupportedMaxPool(op, reason);
  if (failed(pool)) {
    return op->emitOpError() << "cannot lower to an FHE max pool: " << reason;
  }
  FailureOr<CompilationTarget> target =
      getTargetConfig(op->getParentOfType<ModuleOp>());
  if (failed(target) || !target->has_kernel_max_pool) {
    return op->emitOpError(
        "requires a backend with a max pool kernel (has_kernel_max_pool)");
  }
  // One Cyclops call pools one ciphertext, so the input must fit in one
  // ciphertext.
  if (failed(requireSlots(op, pool->channels * pool->length))) {
    return failure();
  }

  MLIRContext* ctx = &getContext();
  mlir::IRRewriter builder(ctx);
  Value data = op.getInputs().front();
  auto dataType = cast<RankedTensorType>(data.getType());
  LayoutAttr dataLayout = getComposedLayoutAttr(data);
  IntegerRelation rowMajor = getRowMajorLayoutRelation(dataType, minSlotCount);
  if (!isRelationEqual(dataLayout.getIntegerRelation(), rowMajor) &&
      !isRelationEqual(
          dataLayout.getIntegerRelation(),
          getCompactRowMajorLayoutRelation(dataType, minSlotCount))) {
    LLVM_DEBUG(llvm::dbgs() << "max pool input is not row major, "
                               "inserting layout conversion.\n");
    auto [toReplace, newDataLayoutAttr] =
        convertToLayout(ctx, builder, op, data, dataLayout, rowMajor);
    debugAssignLayout(toReplace, newDataLayoutAttr);
    assignedLayouts.insert({toReplace, newDataLayoutAttr});
  }

  auto outputType = cast<RankedTensorType>(op.getResult(0).getType());
  LayoutAttr resultLayout = LayoutAttr::getFromIntegerRelation(
      ctx, getCompactRowMajorLayoutRelation(outputType, minSlotCount));
  assignedLayouts.insert({op.getResult(0), resultLayout});
  debugAssignLayout(op.getResult(0), resultLayout);
  // The compact output is not gapped.
  setResultLayoutAttr(op,
                      makeUngappedKernelInfoAttr(ctx, outputType.getShape()));
  return success();
}

// A 2-D max pool lowers to one Cyclops MaxPool2d call over the channels in one
// ciphertext, with the dense layout: channel-major and row-major, which is the
// row-major layout of the NCHW tensor with N = 1. Cyclops clears the slots that
// no window reads, so the input can repeat after the data (row major) or hold
// zeros there (compact). Any other input layout is converted to row major. The
// output is compact.
//
// A -inf pad of the same amount on each side of the images becomes the
// kernel's own padding (see getFoldedMaxPool2dPad). The pad visitor gave the
// padded input the row-major layout of the unpadded images, so the layout
// holds only the images, and the kernel pads.
LogicalResult LayoutPropagation::visitOperation(PoolingNchwMaxOp op) {
  tensor::PadOp foldedPad = getFoldedMaxPool2dPad(op);
  if (foldedPad) {
    auto padding = IntegerAttr::get(IntegerType::get(&getContext(), 64),
                                    foldedPad.getStaticLow().back());
    op->setAttr(kMaxPoolFoldedPaddingAttrName, padding);
    foldedPad->setAttr(kMaxPoolFoldedPaddingAttrName, padding);
  } else {
    op->removeAttr(kMaxPoolFoldedPaddingAttrName);
  }

  std::string reason;
  FailureOr<SupportedMaxPool2d> pool = getSupportedMaxPool2d(op, reason);
  if (failed(pool)) {
    return op->emitOpError() << "cannot lower to an FHE max pool: " << reason;
  }
  FailureOr<CompilationTarget> target =
      getTargetConfig(op->getParentOfType<ModuleOp>());
  if (failed(target) || !target->has_kernel_max_pool) {
    return op->emitOpError(
        "requires a backend with a max pool kernel (has_kernel_max_pool)");
  }
  // One Cyclops call pools one ciphertext, so the input must fit in one
  // ciphertext.
  if (failed(requireSlots(op, pool->channels * pool->height * pool->width))) {
    return failure();
  }

  MLIRContext* ctx = &getContext();
  mlir::IRRewriter builder(ctx);
  Value data = op.getInputs().front();
  auto dataType = cast<RankedTensorType>(data.getType());
  LayoutAttr dataLayout = getComposedLayoutAttr(data);
  if (foldedPad) {
    // The padded input holds the unpadded images in row-major order, with
    // each spatial index shifted by the padding. A conversion would put the
    // -inf padding in the layout, which no ciphertext can hold.
    RankedTensorType imagesType =
        RankedTensorType::get({1, pool->channels, pool->height, pool->width},
                              dataType.getElementType());
    auto shifted = [&](IntegerRelation relation) {
      unsigned domainOffset =
          relation.getVarKindOffset(presburger::VarKind::Domain);
      for (int64_t dim : {2, 3})
        relation = shiftVar(relation, domainOffset + dim, pool->padding);
      return relation;
    };
    if (!isRelationEqual(
            dataLayout.getIntegerRelation(),
            shifted(getRowMajorLayoutRelation(imagesType, minSlotCount))) &&
        !isRelationEqual(dataLayout.getIntegerRelation(),
                         shifted(getCompactRowMajorLayoutRelation(
                             imagesType, minSlotCount)))) {
      return op->emitOpError()
             << "takes its -inf padding as the kernel's padding, but its "
                "input does not hold the images in row-major order";
    }
  } else if (IntegerRelation rowMajor =
                 getRowMajorLayoutRelation(dataType, minSlotCount);
             !isRelationEqual(dataLayout.getIntegerRelation(), rowMajor) &&
             !isRelationEqual(
                 dataLayout.getIntegerRelation(),
                 getCompactRowMajorLayoutRelation(dataType, minSlotCount))) {
    LLVM_DEBUG(llvm::dbgs() << "2-D max pool input is not row major, "
                               "inserting layout conversion.\n");
    auto [toReplace, newDataLayoutAttr] =
        convertToLayout(ctx, builder, op, data, dataLayout, rowMajor);
    debugAssignLayout(toReplace, newDataLayoutAttr);
    assignedLayouts.insert({toReplace, newDataLayoutAttr});
  }

  auto outputType = cast<RankedTensorType>(op.getResult(0).getType());
  LayoutAttr resultLayout = LayoutAttr::getFromIntegerRelation(
      ctx, getCompactRowMajorLayoutRelation(outputType, minSlotCount));
  assignedLayouts.insert({op.getResult(0), resultLayout});
  debugAssignLayout(op.getResult(0), resultLayout);
  setResultLayoutAttr(op,
                      makeUngappedKernelInfoAttr(ctx, outputType.getShape()));
  return success();
}

// The layout of a 2-D conv result pixel-shuffled by `gap`, as the list of
// layouts to compose: the row-major result, then the shuffle.
static ArrayAttr get2dConvGappedLayouts(MLIRContext* ctx,
                                        RankedTensorType resultType,
                                        int64_t gap, int64_t minSlotCount) {
  SmallVector<int64_t> gaps = {gap, gap};
  IntegerRelation rowMajor =
      get2dConvResultRelation(resultType, gaps, /*padding=*/0, minSlotCount,
                              /*interchangeRows=*/true);
  IntegerRelation shuffle =
      get2dConvRowInterchangeLayoutRelation(resultType, gaps, minSlotCount);
  return ArrayAttr::get(ctx,
                        {LayoutAttr::getFromIntegerRelation(ctx, rowMajor),
                         LayoutAttr::getFromIntegerRelation(ctx, shuffle)});
}

LogicalResult LayoutPropagation::visitOperation(Conv2DNchwFchwOp op) {
  MLIRContext* ctx = &getContext();

  LLVM_DEBUG(llvm::dbgs() << "Specializing visitor on Conv2DNchwFchwOp\n");
  Value data = op.getInputs().front();
  Value filter = op.getInputs().back();
  auto dataType = cast<RankedTensorType>(data.getType());
  auto filterType = cast<RankedTensorType>(filter.getType());
  RankedTensorType outputType =
      cast<RankedTensorType>(op.getResult(0).getType());

  SmallVector<int64_t> strides(op.getStrides().getValues<int64_t>().begin(),
                               op.getStrides().getValues<int64_t>().end());
  if (!llvm::all_equal(strides)) {
    return op->emitOpError() << "Expected equal strides for Conv2DNchwFchwOp";
  }

  // We expect 4-D tensor (N, C, H, W) but only support N=1.
  if (dataType.getRank() != 4 || dataType.getDimSize(0) != 1) {
    return op->emitOpError() << "Expected 4-D data tensor (N=1, C, H, W)";
  }

  auto dataParentInfo = findAttributeAssociatedWith(data, kKernelInfoAttrName);
  if (failed(dataParentInfo)) {
    return op->emitOpError() << "Failed to find kernel info for data input";
  }
  auto dataKernelInfo = getKernelInfo(dataParentInfo.value());
  if (!dataKernelInfo) {
    return op->emitOpError() << "Failed to get kernel info for data input";
  }
  // Gapped data is the pixel-shuffled result of an earlier strided conv. The
  // Toeplitz matrix reads it in place, and the result is shuffled by the input
  // gap times the stride, so the result reserves whole blocks of gap^2
  // channels.
  int64_t inputGap = dataKernelInfo->gapFactor;
  int64_t gapFactor = strides[0] * inputGap;

  // Interchange rows only if the result is gapped. Otherwise, we can densely
  // pack the rows and outputs without channel gapping.
  bool interchangeRows = gapFactor > 1;

  // The matrix of gapped data is built against its logical shape, and the
  // filter relation places each element at its shuffled position.
  RankedTensorType fheInputType =
      inputGap > 1 ? dataType
                   : RankedTensorType::get(dataKernelInfo->resultShape,
                                           outputType.getElementType());

  LayoutAttr dataLayout = getComposedLayoutAttr(data);

  // The Toeplitz matrix is built against the FHE input shape, unless a zero
  // `tensor.pad` on the spatial dims folds into the conv's own `padding`
  // parameter. When it does, the ciphertext holds only the unpadded data and
  // the matrix must be built against that smaller operand. Gapped data keeps
  // its producer's shuffled layout, padded or not.
  ConvMatrixOperand matrixOperand{fheInputType};
  IntegerRelation targetDataRelation =
      getRowMajorLayoutRelation(fheInputType, minSlotCount);
  // A fold only succeeds once `data` is proven to already carry the target
  // relation, so only the unfolded path can still need a conversion.
  bool dataLayoutMatchesTarget = false;
  if (inputGap > 1) {
    auto gappedLayout = [&](RankedTensorType type) {
      return LayoutAttr::composeLayouts(
                 get2dConvGappedLayouts(ctx, type, inputGap, minSlotCount), ctx)
          .getIntegerRelation();
    };
    if (auto folded = tryFoldPadIntoConvPadding(data, fheInputType, dataLayout,
                                                minSlotCount, gappedLayout)) {
      matrixOperand = folded->matrixOperand;
      targetDataRelation = folded->targetRelation;
      dataLayoutMatchesTarget = true;
    } else {
      targetDataRelation = gappedLayout(dataType);
    }
  } else if (auto folded = tryFoldPadIntoConvPadding(
                 data, fheInputType, dataLayout, minSlotCount)) {
    matrixOperand = folded->matrixOperand;
    targetDataRelation = folded->targetRelation;
    dataLayoutMatchesTarget = true;
  }

  // Each ciphertext holds a whole diagonal of the expanded filter matrix, which
  // is built against the operand the ciphertext holds: gapped by the
  // producer's strides, and without a pad that folded into the conv.
  RankedTensorType expandedFilterType = get2dConvChwFchwFilterExpandedType(
      filterType, matrixOperand.dataType, matrixOperand.padding, strides,
      interchangeRows, inputGap);
  if (failed(requireSlots(op, std::max(expandedFilterType.getDimSize(0),
                                       expandedFilterType.getDimSize(1))))) {
    return failure();
  }

  RankedTensorType fheOutputType = outputType;
  if (interchangeRows) {
    // If interchangeRows is on, then the output shape may include reshaping the
    // striding and gapping. The spatial extents come from the operand the
    // ciphertext actually holds, i.e. the unpadded one when the pad folded.
    // Gapped data is read in place, so only the shuffled result counts.
    int64_t hFhe = outputType.getDimSize(2) * gapFactor;
    int64_t wFhe = outputType.getDimSize(3) * gapFactor;
    if (inputGap == 1) {
      hFhe = std::max(hFhe, matrixOperand.dataType.getDimSize(2));
      wFhe = std::max(wFhe, matrixOperand.dataType.getDimSize(3));
    }
    // The interchanged layout groups the output channels into gap x gap blocks,
    // so the ciphertext holds whole blocks. A channel count that is not a
    // multiple of gap^2 rounds up, and the extra channels stay empty.
    int64_t cFhe =
        getPaddedConvChannels(outputType.getDimSize(1), gapFactor * gapFactor) /
        (gapFactor * gapFactor);
    fheOutputType =
        RankedTensorType::get({outputType.getDimSize(0), cFhe, hFhe, wFhe},
                              outputType.getElementType());
  }
  // `inputShape` is the shape the matrix is built against before a folded pad
  // is removed: the padded FHE shape, or the logical data shape for gapped
  // data. ConvertToCiphertextSemantics re-derives the unpadded operand from it
  // and the folded padding attribute.
  KernelInfo kernelInfo = {
      .inputShape = llvm::to_vector(fheInputType.getShape()),
      .resultShape = llvm::to_vector(fheOutputType.getShape()),
      .gapFactor = gapFactor};
  Attribute kernelInfoAttr = makeKernelInfoAttr(ctx, kernelInfo);

  mlir::IRRewriter builder(ctx);
  if (!dataLayoutMatchesTarget &&
      !isRelationEqual(dataLayout.getIntegerRelation(), targetDataRelation)) {
    LLVM_DEBUG(llvm::dbgs() << "conv_2d data input is not row major, "
                               "inserting layout conversion.\n");
    auto [toReplace, newDataLayoutAttr] =
        convertToLayout(ctx, builder, op, data, dataLayout, targetDataRelation);
    debugAssignLayout(toReplace, newDataLayoutAttr);
    assignedLayouts.insert({toReplace, newDataLayoutAttr});
  }

  // The kernel for this operation requires expanding the conv filter matrix
  // into a larger matrix and then diagonalizing.
  Value originalFilter = filter;
  if (auto assignOp = filter.getDefiningOp<AssignLayoutOp>()) {
    originalFilter = assignOp.getValue();
  }
  auto maybeRels = get2dConvChwFchwFilterAsSequence(
      filterType, matrixOperand.dataType, strides, matrixOperand.padding,
      minSlotCount, interchangeRows, inputGap);
  if (failed(maybeRels)) {
    return failure();
  }
  auto rels = maybeRels.value();
  SmallVector<Attribute> layoutAttrs;
  for (const auto& rel : rels) {
    layoutAttrs.push_back(LayoutAttr::getFromIntegerRelation(ctx, rel));
  }
  ArrayAttr layoutList = ArrayAttr::get(ctx, layoutAttrs);

  builder.setInsertionPoint(op);
  auto assignLayoutOp =
      AssignLayoutOp::create(builder, op->getLoc(), originalFilter, layoutList);

  Value toReplace = assignLayoutOp.getResult();
  builder.replaceUsesWithIf(filter, toReplace, [&](OpOperand& otherOperand) {
    return otherOperand.getOwner() == op;
  });
  LayoutAttr composedLayout = LayoutAttr::composeLayouts(layoutList, ctx);

  debugAssignLayout(toReplace, composedLayout);
  assignedLayouts.insert({toReplace, composedLayout});
  setAttributeAssociatedWith(
      toReplace, tensor_ext::TensorExtDialect::kLayoutAttrName, composedLayout);

  // Always one result. For a gapped output, the result will also have a
  // pixel-shuffled gap. Future users may need to insert a layout conversion.
  auto result = op->getResult(0);
  Attribute resultLayoutAttr;
  if (interchangeRows) {
    resultLayoutAttr =
        get2dConvGappedLayouts(ctx, outputType, gapFactor, minSlotCount);
  } else {
    resultLayoutAttr = LayoutAttr::getFromIntegerRelation(
        ctx, get2dConvResultRelation(outputType, strides, /*padding=*/0,
                                     minSlotCount, interchangeRows));
  }

  // Record what the filter was diagonalized against, so that
  // ConvertToCiphertextSemantics rebuilds the same expanded matrix shape.
  setConvFoldedPadding(op, matrixOperand.padding);

  assignedLayouts.insert({result, resultLayoutAttr});
  setResultLayoutAttr(op, kernelInfoAttr);
  auto kernelAttr =
      secret::KernelAttr::get(ctx, KernelName::MatvecDiagonal, /*force=*/false);
  op->setAttr(secret::SecretDialect::kKernelAttrName, kernelAttr);

  return alignInitWithResultLayout(op, op.getOutputs().front(),
                                   resultLayoutAttr);
}

LogicalResult LayoutPropagation::visitOperation(BatchMatmulOp op) {
  MLIRContext* ctx = &getContext();
  mlir::IRRewriter builder(ctx);

  Value lhs = op.getOperand(0);
  Value rhs = op.getOperand(1);
  auto lhsType = cast<RankedTensorType>(lhs.getType());
  auto rhsType = cast<RankedTensorType>(rhs.getType());
  auto result = op->getResult(0);

  bool secretLhs = isSecret(lhs, solver);
  bool secretRhs = isSecret(rhs, solver);

  int64_t hDim = lhsType.getDimSize(0);
  int64_t mDim = lhsType.getDimSize(1);
  int64_t nDim = lhsType.getDimSize(2);
  int64_t pDim = rhsType.getDimSize(2);
  bool batchEqual = (hDim == rhsType.getDimSize(0));

  bool lhsCoprime = std::gcd(hDim, mDim) == 1 && std::gcd(hDim, nDim) == 1 &&
                    std::gcd(mDim, nDim) == 1;
  bool rhsCoprime = std::gcd(hDim, nDim) == 1 && std::gcd(hDim, pDim) == 1 &&
                    std::gcd(nDim, pDim) == 1;
  bool outputCoprime = std::gcd(hDim, mDim) == 1 && std::gcd(hDim, pDim) == 1 &&
                       std::gcd(mDim, pDim) == 1;

  LLVM_DEBUG(llvm::dbgs() << "lhs=" << lhs << ";\nrhs=" << rhs << "\n");

  if (!batchEqual || !outputCoprime) {
    return builder.notifyMatchFailure(
        op, "batch matmul shape requirements for tricyclic layout are not met");
  }

  // Tricyclic ct-ct batch matmul.
  if (secretLhs && secretRhs && lhsCoprime && rhsCoprime) {
    // The cyclic kernel holds each operand, and the result, in one ciphertext
    // (a diagonal of a plaintext weight spans the whole weight).
    if (failed(requireSlots(
            op, std::max({lhsType.getNumElements(), rhsType.getNumElements(),
                          cast<RankedTensorType>(result.getType())
                              .getNumElements()})))) {
      return failure();
    }
    LayoutAttr lhsLayout = getComposedLayoutAttr(lhs);
    if (!isRelationTricyclic(lhsType, minSlotCount,
                             lhsLayout.getIntegerRelation())) {
      auto [toReplace, newInputMatrixLayoutAttr] =
          convertToLayout(ctx, builder, op, lhs, lhsLayout,
                          getTricyclicLayoutRelation(lhsType, minSlotCount));
      debugAssignLayout(toReplace, newInputMatrixLayoutAttr);
      assignedLayouts.insert({toReplace, newInputMatrixLayoutAttr});
    }

    LayoutAttr rhsLayout = getComposedLayoutAttr(rhs);
    if (!isRelationTricyclic(rhsType, minSlotCount,
                             rhsLayout.getIntegerRelation())) {
      auto [toReplace, newFilterMatrixLayoutAttr] =
          convertToLayout(ctx, builder, op, rhs, rhsLayout,
                          getTricyclicLayoutRelation(rhsType, minSlotCount));
      debugAssignLayout(toReplace, newFilterMatrixLayoutAttr);
      assignedLayouts.insert({toReplace, newFilterMatrixLayoutAttr});
    }

    RankedTensorType outputType = cast<RankedTensorType>(result.getType());
    IntegerRelation outputLayoutResult =
        getTricyclicLayoutRelation(outputType, minSlotCount);
    LayoutAttr outputLayoutAttr =
        LayoutAttr::getFromIntegerRelation(ctx, outputLayoutResult);

    assignedLayouts.insert({result, outputLayoutAttr});
    setResultLayoutAttr(op);
    debugAssignLayout(result, outputLayoutAttr);

    auto kernelAttr = secret::KernelAttr::get(
        ctx, KernelName::BatchMatmulTricyclic, /*force=*/false);
    op->setAttr(secret::SecretDialect::kKernelAttrName, kernelAttr);
    return success();
  }

  // Tricyclic ct-pt / pt-ct batch matmul with generalized-diagonal-layout
  // plaintext: the secret operand keeps its tricyclic packing, the weight
  // packs as encode-time diagonals, and the BSGS reach is period * (steps - 1).
  if (secretLhs != secretRhs) {
    Value secretOperand;
    Value weightOperand;
    RankedTensorType secretType;
    RankedTensorType weightType;
    int64_t ctStride;
    int64_t contractionDim;
    bool secretCoprime;

    if (secretLhs) {
      // ct-pt: LHS is ciphertext (h x m x n), RHS is weight (h x n x p).
      secretOperand = lhs;
      weightOperand = rhs;
      secretType = lhsType;
      weightType = rhsType;
      ctStride = mDim;
      contractionDim = 1;
      secretCoprime = lhsCoprime;
    } else {
      // pt-ct: LHS is weight (h x m x n), RHS is ciphertext (h x n x p).
      secretOperand = rhs;
      weightOperand = lhs;
      secretType = rhsType;
      weightType = lhsType;
      ctStride = pDim;
      contractionDim = 2;
      secretCoprime = rhsCoprime;
    }

    if (secretCoprime) {
      RankedTensorType bmmOutputType = cast<RankedTensorType>(result.getType());
      int64_t period = hDim * ctStride;
      int64_t reach = period * (nDim - 1);
      if (failed(requireSlots(op, reach + bmmOutputType.getNumElements()))) {
        return failure();
      }

      LayoutAttr secretLayout = getComposedLayoutAttr(secretOperand);
      IntegerRelation secretTricyclic =
          getTricyclicLayoutRelation(secretType, minSlotCount);
      if (!isRelationTricyclic(secretType, minSlotCount,
                               secretLayout.getIntegerRelation())) {
        auto [toReplace, newSecretLayoutAttr] = convertToLayout(
            ctx, builder, op, secretOperand, secretLayout, secretTricyclic);
        debugAssignLayout(toReplace, newSecretLayoutAttr);
        assignedLayouts.insert({toReplace, newSecretLayoutAttr});
      }

      auto assignOrUpdateLayout = [&](Value val, const IntegerRelation& rel) {
        LayoutAttr layout = LayoutAttr::getFromIntegerRelation(ctx, rel);
        if (auto assignOp = val.getDefiningOp<AssignLayoutOp>();
            assignOp && assignOp->hasOneUse()) {
          assignOp.setLayoutAttr(layout);
          assignedLayouts[val] = layout;
          setAttributeAssociatedWith(
              val, tensor_ext::TensorExtDialect::kLayoutAttrName, layout);
          debugAssignLayout(val, layout);
          return val;
        }
        builder.setInsertionPoint(op);
        AssignLayoutOp assignOp =
            AssignLayoutOp::create(builder, op->getLoc(), val, layout);
        setAttributeAssociatedWith(
            assignOp.getResult(), tensor_ext::TensorExtDialect::kLayoutAttrName,
            layout);
        Value toReplace = assignOp.getResult();
        builder.replaceUsesWithIf(val, toReplace, [&](OpOperand& other) {
          return other.getOwner() == op;
        });
        assignedLayouts.insert({toReplace, layout});
        debugAssignLayout(toReplace, layout);
        return toReplace;
      };

      // Pack plaintext weight into diagonals walking the contraction dimension.
      IntegerRelation diagRelation = getTricyclicDiagonalRelation(
          weightType, contractionDim, ctStride, minSlotCount);
      LayoutAttr weightLayout = getComposedLayoutAttr(weightOperand);
      LayoutAttr diagLayoutAttr =
          LayoutAttr::getFromIntegerRelation(ctx, diagRelation);
      if (weightLayout != diagLayoutAttr) {
        assignOrUpdateLayout(weightOperand, diagRelation);
      }

      LayoutAttr outputLayoutAttr = LayoutAttr::getFromIntegerRelation(
          ctx, getTricyclicLayoutRelation(bmmOutputType, minSlotCount));
      assignedLayouts.insert({result, outputLayoutAttr});
      debugAssignLayout(result, outputLayoutAttr);

      // The kernel adds the accumulator (init) directly to the output via SIMD
      // addition. Align the init layout with the result layout at compile time
      // so cleartext constants (zeros/bias) re-pack freely without conversions.
      Value init = op.getOutputs()[0];
      LayoutAttr initLayout = getComposedLayoutAttr(init);
      if (initLayout != outputLayoutAttr) {
        assignOrUpdateLayout(init, outputLayoutAttr.getIntegerRelation());
      }

      setResultLayoutAttr(op);
      auto kernelAttr = secret::KernelAttr::get(
          ctx, KernelName::BatchMatmulTricyclicDiagonal, /*force=*/false);
      op->setAttr(secret::SecretDialect::kKernelAttrName, kernelAttr);
      return success();
    }
  }

  return builder.notifyMatchFailure(
      op, "batch matmul shape requirements for tricyclic layout are not met");
}

LogicalResult LayoutPropagation::visitOperation(MatmulOp op) {
  MLIRContext* ctx = &getContext();
  mlir::IRRewriter builder(ctx);

  Value lhs = op.getOperand(0);
  Value rhs = op.getOperand(1);
  auto lhsType = cast<RankedTensorType>(lhs.getType());
  auto rhsType = cast<RankedTensorType>(rhs.getType());
  auto result = op->getResult(0);

  bool inputSecret = isSecret(lhs, solver);
  bool filterSecret = isSecret(rhs, solver);
  int64_t mDim = lhsType.getDimSize(0);
  int64_t nDim = lhsType.getDimSize(1);
  int64_t pDim = rhsType.getDimSize(1);
  bool lhsCoprime = std::gcd(mDim, nDim) == 1;
  bool rhsCoprime = std::gcd(nDim, pDim) == 1;
  bool outputCoprime = std::gcd(mDim, pDim) == 1;

  LLVM_DEBUG(llvm::dbgs() << "lhs=" << lhs << ";\nrhs=" << rhs << "\n");

  // Bicyclic ct-ct matmul.
  if (inputSecret && filterSecret && lhsCoprime && rhsCoprime &&
      outputCoprime) {
    // The cyclic kernel holds each operand, and the result, in one ciphertext
    // (a diagonal of a plaintext weight spans the whole weight).
    if (failed(requireSlots(
            op, std::max({lhsType.getNumElements(), rhsType.getNumElements(),
                          cast<RankedTensorType>(result.getType())
                              .getNumElements()})))) {
      return failure();
    }
    LayoutAttr lhsLayout = getComposedLayoutAttr(lhs);
    if (!isRelationBicyclic(lhsType, minSlotCount,
                            lhsLayout.getIntegerRelation())) {
      auto [toReplace, newInputMatrixLayoutAttr] =
          convertToLayout(ctx, builder, op, lhs, lhsLayout,
                          getBicyclicLayoutRelation(lhsType, minSlotCount));
      debugAssignLayout(toReplace, newInputMatrixLayoutAttr);
      assignedLayouts.insert({toReplace, newInputMatrixLayoutAttr});
    }

    LayoutAttr rhsLayout = getComposedLayoutAttr(rhs);
    if (!isRelationBicyclic(rhsType, minSlotCount,
                            rhsLayout.getIntegerRelation())) {
      auto [toReplace, newFilterMatrixLayoutAttr] =
          convertToLayout(ctx, builder, op, rhs, rhsLayout,
                          getBicyclicLayoutRelation(rhsType, minSlotCount));
      debugAssignLayout(toReplace, newFilterMatrixLayoutAttr);
      assignedLayouts.insert({toReplace, newFilterMatrixLayoutAttr});
    }

    RankedTensorType outputType = cast<RankedTensorType>(result.getType());
    IntegerRelation outputLayoutResult =
        getBicyclicLayoutRelation(outputType, minSlotCount);
    LayoutAttr outputLayoutAttr =
        LayoutAttr::getFromIntegerRelation(ctx, outputLayoutResult);
    // The operands are bicyclic, so the result is not gapped.
    auto kernelInfoAttr =
        makeUngappedKernelInfoAttr(ctx, outputType.getShape());

    assignedLayouts.insert({result, outputLayoutAttr});
    setResultLayoutAttr(op, kernelInfoAttr);
    debugAssignLayout(result, outputLayoutAttr);

    auto kernelAttr = secret::KernelAttr::get(ctx, KernelName::MatmulBicyclic,
                                              /*force=*/false);
    op->setAttr(secret::SecretDialect::kKernelAttrName, kernelAttr);
    return success();
  }

  // Bicyclic ct-pt / pt-ct matmul with generalized-diagonal-layout
  // plaintext: the secret operand keeps its bicyclic packing, the weight
  // packs as encode-time diagonals, and the BSGS reach is period * (steps - 1)
  // with period the secret operand's packed row (or column) count.
  if (outputCoprime && ((inputSecret && !filterSecret && lhsCoprime) ||
                        (!inputSecret && filterSecret && rhsCoprime))) {
    // The cyclic kernel holds each operand, and the result, in one ciphertext
    // (a diagonal of a plaintext weight spans the whole weight).
    if (failed(requireSlots(
            op, std::max({lhsType.getNumElements(), rhsType.getNumElements(),
                          cast<RankedTensorType>(result.getType())
                              .getNumElements()})))) {
      return failure();
    }
    Value secretOperand = inputSecret ? lhs : rhs;
    RankedTensorType secretType = inputSecret ? lhsType : rhsType;
    Value weight = inputSecret ? rhs : lhs;
    RankedTensorType weightType = inputSecret ? rhsType : lhsType;

    LayoutAttr secretLayout = getComposedLayoutAttr(secretOperand);
    if (!isRelationBicyclic(secretType, minSlotCount,
                            secretLayout.getIntegerRelation())) {
      auto [toReplace, newSecretLayoutAttr] =
          convertToLayout(ctx, builder, op, secretOperand, secretLayout,
                          getBicyclicLayoutRelation(secretType, minSlotCount));
      debugAssignLayout(toReplace, newSecretLayoutAttr);
      assignedLayouts.insert({toReplace, newSecretLayoutAttr});
    }

    // The weight packs as the generalized-diagonal matrix; a conversion
    // on a constant folds into its assign_layout.
    IntegerRelation diagRelation =
        inputSecret
            ? getBicyclicDiagonalRelation(weightType,
                                          /*contractionDim=*/0,
                                          /*stride=*/mDim, minSlotCount)
            : getBicyclicDiagonalRelation(weightType,
                                          /*contractionDim=*/1,
                                          /*stride=*/pDim, minSlotCount);
    auto assignOrUpdateLayout = [&](Value val, const IntegerRelation& rel) {
      LayoutAttr layout = LayoutAttr::getFromIntegerRelation(ctx, rel);
      if (auto assignOp = val.getDefiningOp<AssignLayoutOp>();
          assignOp && assignOp->hasOneUse()) {
        assignOp.setLayoutAttr(layout);
        assignedLayouts[val] = layout;
        setAttributeAssociatedWith(
            val, tensor_ext::TensorExtDialect::kLayoutAttrName, layout);
        debugAssignLayout(val, layout);
        return val;
      }
      builder.setInsertionPoint(op);
      AssignLayoutOp assignOp =
          AssignLayoutOp::create(builder, op->getLoc(), val, layout);
      setAttributeAssociatedWith(assignOp.getResult(),
                                 tensor_ext::TensorExtDialect::kLayoutAttrName,
                                 layout);
      Value toReplace = assignOp.getResult();
      builder.replaceUsesWithIf(val, toReplace, [&](OpOperand& other) {
        return other.getOwner() == op;
      });
      assignedLayouts.insert({toReplace, layout});
      debugAssignLayout(toReplace, layout);
      return toReplace;
    };

    LayoutAttr weightLayout = getComposedLayoutAttr(weight);
    LayoutAttr diagLayoutAttr =
        LayoutAttr::getFromIntegerRelation(ctx, diagRelation);
    if (weightLayout != diagLayoutAttr) {
      assignOrUpdateLayout(weight, diagRelation);
    }

    RankedTensorType outputType = cast<RankedTensorType>(result.getType());
    LayoutAttr outputLayoutAttr = LayoutAttr::getFromIntegerRelation(
        ctx, getBicyclicLayoutRelation(outputType, minSlotCount));
    // The secret operand is bicyclic, so the result is not gapped.
    auto kernelInfoAttr =
        makeUngappedKernelInfoAttr(ctx, outputType.getShape());

    assignedLayouts.insert({result, outputLayoutAttr});
    debugAssignLayout(result, outputLayoutAttr);

    // The kernel adds the accumulator (init) directly to the output via SIMD
    // addition. Align the init layout with the result layout at compile time
    // so cleartext constants (zeros/bias) re-pack freely without conversions.
    Value init = op.getOutputs()[0];
    LayoutAttr initLayout = getComposedLayoutAttr(init);
    if (initLayout != outputLayoutAttr) {
      assignOrUpdateLayout(init, outputLayoutAttr.getIntegerRelation());
    }

    setResultLayoutAttr(op, kernelInfoAttr);

    auto kernelAttr = secret::KernelAttr::get(
        ctx, KernelName::MatmulBicyclicDiagonal, /*force=*/false);
    op->setAttr(secret::SecretDialect::kKernelAttrName, kernelAttr);
    return success();
  }

  if (inputSecret == filterSecret) {
    return op->emitOpError()
           << "a ciphertext-ciphertext matmul needs pairwise coprime "
              "dimensions, but its operands are "
           << lhsType << " and " << rhsType;
  }

  // Ciphertext-plaintext matmul of any shape: one Halevi-Shoup matvec on the
  // flattened secret operand, against the plaintext operand expanded by a
  // Kronecker product with an identity (see getMatmulDiagonalRelation). A
  // secret lhs and the result are packed column-major, a secret rhs and the
  // result row-major, so that the expanded matrix has few nonzero diagonals.
  Value secretOperand = inputSecret ? lhs : rhs;
  RankedTensorType secretType = inputSecret ? lhsType : rhsType;
  Value plaintext = inputSecret ? rhs : lhs;
  RankedTensorType plaintextType = inputSecret ? rhsType : lhsType;
  int64_t rowDim = inputSecret ? 1 : 0;
  int64_t replicas = inputSecret ? mDim : pDim;
  RankedTensorType outputType = cast<RankedTensorType>(result.getType());
  auto secretPacking = [&](RankedTensorType type) {
    return inputSecret ? getColumnMajorLayoutRelation(type, minSlotCount)
                       : getRowMajorLayoutRelation(type, minSlotCount);
  };

  // The secret operand and the result each fit one ciphertext, and each
  // ciphertext of the plaintext operand holds a whole diagonal.
  RankedTensorType expandedType =
      getMatmulDiagonalExpandedType(plaintextType, rowDim, replicas);
  if (failed(requireSlots(op, std::max(expandedType.getDimSize(0),
                                       expandedType.getDimSize(1))))) {
    return failure();
  }

  LayoutAttr secretLayout = getComposedLayoutAttr(secretOperand);
  IntegerRelation secretRelation = secretPacking(secretType);
  if (!isRelationEqual(secretLayout.getIntegerRelation(), secretRelation)) {
    auto [toReplace, newSecretLayoutAttr] = convertToLayout(
        ctx, builder, op, secretOperand, secretLayout, secretRelation);
    debugAssignLayout(toReplace, newSecretLayoutAttr);
    assignedLayouts.insert({toReplace, newSecretLayoutAttr});
  }

  LayoutAttr plaintextLayout = getComposedLayoutAttr(plaintext);
  IntegerRelation plaintextRelation =
      getMatmulDiagonalRelation(plaintextType, rowDim, replicas, minSlotCount);
  if (!isRelationEqual(plaintextLayout.getIntegerRelation(),
                       plaintextRelation)) {
    auto [toReplace, newPlaintextLayoutAttr] =
        convertToLayout(ctx, builder, op, plaintext, plaintextLayout,
                        plaintextRelation, /*domainSchedule=*/{0, 1});
    debugAssignLayout(toReplace, newPlaintextLayoutAttr);
    assignedLayouts.insert({toReplace, newPlaintextLayoutAttr});
  }

  LayoutAttr outputLayoutAttr =
      LayoutAttr::getFromIntegerRelation(ctx, secretPacking(outputType));
  // The secret operand is packed densely, so the result is not gapped.
  auto kernelInfoAttr = makeUngappedKernelInfoAttr(ctx, outputType.getShape());

  assignedLayouts.insert({result, outputLayoutAttr});
  setResultLayoutAttr(op, kernelInfoAttr);
  debugAssignLayout(result, outputLayoutAttr);

  auto kernelAttr =
      secret::KernelAttr::get(ctx, KernelName::MatmulDiagonal, /*force=*/false,
                              /*secretOperand=*/inputSecret ? 0 : 1);
  op->setAttr(secret::SecretDialect::kKernelAttrName, kernelAttr);

  // The kernel adds the accumulator (init) to its output.
  return alignInitWithResultLayout(op, op.getOutputs()[0], outputLayoutAttr);
}

LogicalResult LayoutPropagation::visitOperation(ReduceOp op) {
  MLIRContext* ctx = &getContext();
  mlir::IRRewriter builder(ctx);
  builder.setInsertionPoint(op);

  for (const auto& [tensor, result] :
       llvm::zip(op.getInputs(), op.getResults())) {
    LayoutAttr thisLayout = getComposedLayoutAttr(tensor);

    // enforce row-major layout
    RankedTensorType thisType = cast<RankedTensorType>(tensor.getType());
    if (!isRelationRowMajor(thisType, minSlotCount,
                            thisLayout.getIntegerRelation())) {
      LLVM_DEBUG(llvm::dbgs() << "ReduceOp tensor is not row major");
      auto [toReplace, newLayoutAttr] =
          convertToLayout(ctx, builder, op, tensor, thisLayout,
                          getRowMajorLayoutRelation(thisType, minSlotCount));
      debugAssignLayout(toReplace, newLayoutAttr);
      assignedLayouts.insert({toReplace, newLayoutAttr});
      thisLayout = newLayoutAttr;
    }

    // drop dimension on output
    LayoutAttr resultLayout =
        convertLayoutForReduce(thisLayout, op.getDimensions());
    assignedLayouts.insert({result, resultLayout});
    debugAssignLayout(result, resultLayout);
  }
  // The inputs are row-major, so the results are not gapped.
  auto resultType = cast<ShapedType>(op->getResult(0).getType());
  setResultLayoutAttr(op,
                      makeUngappedKernelInfoAttr(ctx, resultType.getShape()));
  return success();
}

LogicalResult LayoutPropagation::visitOperation(affine::AffineForOp op) {
  // Transfer the layout of the inits to the region iter args
  for (const auto& [init, iterArg, result] :
       llvm::zip(op.getInits(), op.getRegionIterArgs(), op.getResults())) {
    LayoutAttr layout;

    // The init may not have a layout if it is a non-secret initial value. In
    // that case we assign it a default layout.
    if (!assignedLayouts.contains(init)) {
      mlir::IRRewriter builder(&getContext());
      builder.setInsertionPoint(op);
      auto res = assignDefaultLayoutForOpOperand(op, init, builder);
      if (failed(res)) {
        return op->emitError()
               << "Failed to assign default layout to init " << init;
      }
      layout = cast<LayoutAttr>(res.value().getLayout());
    } else {
      layout = getComposedLayoutAttr(init);
    }
    assignedLayouts.insert({iterArg, layout});
    setAttributeAssociatedWith(
        iterArg, tensor_ext::TensorExtDialect::kLayoutAttrName, layout);
    debugAssignLayout(iterArg, layout);

    // The result of an AffineForOp also has the same type as its iter args.
    assignedLayouts.insert({result, layout});
    debugAssignLayout(result, layout);
  }

  setResultLayoutAttr(op, findOperandKernelInfo(op));
  return success();
}

LogicalResult LayoutPropagation::visitOperation(tensor::ExtractOp op) {
  std::string relationStr = "{ [] -> [ct, slot] : ct = 0 and slot = 0 }";
  LayoutAttr scalarLayout = LayoutAttr::get(op.getContext(), relationStr);
  LLVM_DEBUG(llvm::dbgs() << "Assigning scalar layout " << scalarLayout
                          << " to value " << op.getResult() << "\n");
  Value result = op.getResult();
  assignedLayouts.insert({result, scalarLayout});
  debugAssignLayout(result, scalarLayout);
  // The scalar layout is new, so the result is not gapped.
  setResultLayoutAttr(op, makeUngappedKernelInfoAttr(op.getContext(), {}));
  return success();
}

LogicalResult LayoutPropagation::visitOperation(tensor::InsertOp op) {
  // The layout of the result is the same as the layout of the input tensor.
  // The scalar input is handled by the generic logic in visitOperation,
  // which will assign a default scalar layout if it is secret and has no
  // layout.
  LayoutAttr tensorLayout = getComposedLayoutAttr(op.getDest());
  auto kernelInfoAttr = layoutPreservingKernelInfo(
      op.getDest(), op.getDest().getType().getShape());
  Value result = op.getResult();
  assignedLayouts.insert({result, tensorLayout});
  debugAssignLayout(result, tensorLayout);
  setResultLayoutAttr(op, kernelInfoAttr);
  return success();
}

LogicalResult LayoutPropagation::visitOperation(tensor::InsertSliceOp op) {
  if (isPartialInsertIntoZeros(op)) return visitPartialInsertIntoZeros(op);

  // Set the result layout to be the same as the dest tensor.
  if (!assignedLayouts.contains(op.getDest())) {
    return op->emitError() << "Destination tensor has no assigned layout";
  }
  LayoutAttr destLayout = getComposedLayoutAttr(op.getDest());
  auto kernelInfoAttr = layoutPreservingKernelInfo(
      op.getDest(), op.getDest().getType().getShape());

  Value result = op.getResult();
  assignedLayouts.insert({result, destLayout});
  debugAssignLayout(result, destLayout);
  setResultLayoutAttr(op, kernelInfoAttr);
  return success();
}

LogicalResult LayoutPropagation::visitPartialInsertIntoZeros(
    tensor::InsertSliceOp op) {
  if (!assignedLayouts.contains(op.getSource())) {
    return op->emitError() << "Source tensor has no assigned layout";
  }

  // The insert moves no data: result[offset + i * stride] = source[i], so the
  // result layout maps each result index back to its source index, then
  // through the source layout. The other result positions stay unmapped, and
  // unmapped points are zero-filled when a layout is materialized, which
  // matches the zeros of the destination.
  FailureOr<IntegerRelation> insertion = getInsertionRelation(op);
  if (failed(insertion)) {
    return op->emitError() << "failed to get the layout of the inserted slice";
  }
  insertion->inverse();
  insertion->compose(
      getComposedLayoutAttr(op.getSource()).getIntegerRelation());

  LayoutAttr resultLayout =
      LayoutAttr::getFromIntegerRelation(op.getContext(), insertion.value());
  Value result = op.getResult();
  assignedLayouts.insert({result, resultLayout});
  debugAssignLayout(result, resultLayout);
  // A gap factor describes a multiplexed layout of the result shape, which a
  // partial insert does not keep in general.
  setResultLayoutAttr(op, makeUngappedKernelInfoAttr(
                              op.getContext(), op.getResultType().getShape()));
  return success();
}

LogicalResult LayoutPropagation::visitOperation(tensor::PadOp op) {
  if (!assignedLayouts.contains(op.getSource())) {
    return op->emitError() << "Source tensor has no assigned layout";
  }

  // Extract static low and high paddings. If dynamic bounds are present, emit
  // error.
  bool hasDynamicBounds = false;
  for (int64_t val : op.getStaticLow()) {
    if (ShapedType::isDynamic(val)) {
      hasDynamicBounds = true;
    }
  }
  for (int64_t val : op.getStaticHigh()) {
    if (ShapedType::isDynamic(val)) {
      hasDynamicBounds = true;
    }
  }
  if (hasDynamicBounds || !op.getLow().empty() || !op.getHigh().empty()) {
    return op->emitError()
           << "Only static padding is supported for layout propagation";
  }

  bool foldsIntoMaxPool = isFoldedMaxPool2dPad(op);
  Value padValue = op.getConstantPaddingValue();
  if (!foldsIntoMaxPool && (!padValue || !isZeroScalarOrSplat(padValue))) {
    return op->emitError()
           << "layout propagation only supports zero-padding tensor.pad";
  }

  RankedTensorType paddedType = op.getResultType();
  LayoutAttr sourceLayout = getComposedLayoutAttr(op.getSource());

  // A -inf pad that a 2-D max pool takes as its own padding is never
  // materialized (see getFoldedMaxPool2dPad). It leaves the images in place,
  // and the pool reads them in row-major order. Thus the source must be row
  // major, and the result layout is the source layout with each spatial index
  // shifted by the padding. The pool visitor checks this layout and marks the
  // pad.
  if (foldsIntoMaxPool) {
    RankedTensorType sourceType = op.getSourceType();
    IntegerRelation rowMajor =
        getRowMajorLayoutRelation(sourceType, minSlotCount);
    if (!isRelationEqual(sourceLayout.getIntegerRelation(), rowMajor) &&
        !isRelationEqual(
            sourceLayout.getIntegerRelation(),
            getCompactRowMajorLayoutRelation(sourceType, minSlotCount))) {
      mlir::IRRewriter builder(op.getContext());
      auto [converted, convertedLayout] = convertToLayout(
          op.getContext(), builder, op, op.getSource(), sourceLayout, rowMajor);
      debugAssignLayout(converted, convertedLayout);
      assignedLayouts.insert({converted, convertedLayout});
      sourceLayout = convertedLayout;
    }
    IntegerRelation padRelation = getPaddingRelation(
        paddedType, sourceType, llvm::to_vector(op.getStaticLow()));
    padRelation.compose(sourceLayout.getIntegerRelation());
    LayoutAttr outputLayout =
        LayoutAttr::getFromIntegerRelation(op.getContext(), padRelation);
    assignedLayouts.insert({op.getResult(), outputLayout});
    debugAssignLayout(op.getResult(), outputLayout);
    setResultLayoutAttr(
        op, makeUngappedKernelInfoAttr(op.getContext(), paddedType.getShape()));
    return success();
  }

  Attribute kernelInfoAttr =
      layoutPreservingKernelInfo(op.getSource(), paddedType.getShape());
  std::optional<KernelInfo> info =
      kernelInfoAttr ? getKernelInfo(kernelInfoAttr) : std::nullopt;
  // A 1-D conv reads only row-major data, so it would convert gapped data after
  // the pad anyway. Un-shuffle before the pad instead, so the conv can fold the
  // pad into its padding parameter. A 2-D conv folds the pad into its read of
  // the gapped data and needs no conversion. The producing conv's input rank
  // tells them apart; DropUnitDims leaves 2-D pads at rank 3 too.
  if (info && info->gapFactor > 1 && info->inputShape.size() == 3) {
    IntegerRelation rowMajor =
        getRowMajorLayoutRelation(op.getSourceType(), minSlotCount);
    if (!isRelationEqual(sourceLayout.getIntegerRelation(), rowMajor)) {
      mlir::IRRewriter builder(op.getContext());
      auto [converted, convertedLayout] = convertToLayout(
          op.getContext(), builder, op, op.getSource(), sourceLayout, rowMajor);
      debugAssignLayout(converted, convertedLayout);
      assignedLayouts.insert({converted, convertedLayout});
      sourceLayout = convertedLayout;
    }
    info->gapFactor = 1;
    kernelInfoAttr = makeKernelInfoAttr(op.getContext(), *info);
  }

  // Check if this pad is eligible to be folded forward into a conv op.
  // If so, we use the shifted relation (special case) to ensure the fold
  // pattern matches.
  bool isEligibleForConvFusion = false;
  if (paddedType.getRank() == 3 && paddedType.getDimSize(0) == 1) {
    ArrayRef<int64_t> low = op.getStaticLow();
    ArrayRef<int64_t> high = op.getStaticHigh();
    if (low.size() == 3 && high.size() == 3) {
      if (low[0] == 0 && high[0] == 0 && low[1] == 0 && high[1] == 0 &&
          low[2] == high[2] && low[2] > 0) {
        isEligibleForConvFusion = true;
      }
    }
  }

  if (isEligibleForConvFusion) {
    // A zero-pad does not move any data: result[i + low] = source[i], so the
    // result layout is the source layout with each domain index shifted by the
    // low padding. Pad positions stay unmapped in the relation; unmapped points
    // are zero-filled when a layout is materialized, which matches the
    // zero-fill pad body.
    IntegerRelation padRelation = sourceLayout.getIntegerRelation();
    auto domainVarOffset =
        padRelation.getVarKindOffset(presburger::VarKind::Domain);
    for (auto [dim, low] : llvm::enumerate(op.getStaticLow())) {
      if (low != 0) {
        padRelation = shiftVar(padRelation, domainVarOffset + dim, low);
      }
    }

    LayoutAttr outputLayout =
        LayoutAttr::getFromIntegerRelation(op.getContext(), padRelation);
    assignedLayouts.insert({op.getResult(), outputLayout});
    debugAssignLayout(op.getResult(), outputLayout);
    setResultLayoutAttr(op, kernelInfoAttr);
    return success();
  }

  // General case: use getPaddingRelation and compose.
  SmallVector<int64_t> lowPadding = llvm::to_vector(op.getStaticLow());
  RankedTensorType unpaddedType = op.getSourceType();
  IntegerRelation paddingRel =
      getPaddingRelation(paddedType, unpaddedType, lowPadding);

  paddingRel.compose(sourceLayout.getIntegerRelation());

  LayoutAttr outputLayout =
      LayoutAttr::getFromIntegerRelation(op.getContext(), paddingRel);
  assignedLayouts.insert({op.getResult(), outputLayout});
  debugAssignLayout(op.getResult(), outputLayout);
  setResultLayoutAttr(op, kernelInfoAttr);
  return success();
}

LogicalResult LayoutPropagation::visitOperation(tensor::ExtractSliceOp op) {
  // Assign the induced layout from extracting a slice from the source tensor.
  if (!assignedLayouts.contains(op.getSource())) {
    return op->emitError() << "Source tensor has no assigned layout";
  }
  IntegerRelation sourceLayout =
      getComposedLayoutAttr(op.getSource()).getIntegerRelation();

  FailureOr<IntegerRelation> maybeSliceExtractionLayout =
      getSliceExtractionRelation(op.getSourceType(), op.getResultType(),
                                 SmallVector<int64_t>(op.getStaticOffsets()),
                                 SmallVector<int64_t>(op.getStaticSizes()),
                                 SmallVector<int64_t>(op.getStaticStrides()));
  if (failed(maybeSliceExtractionLayout)) {
    return failure();
  }
  IntegerRelation sliceExtractionLayout = maybeSliceExtractionLayout.value();

  // Compose the inverted slice extraction layout with the source layout to
  // get the result slice layout.
  sliceExtractionLayout.inverse();
  sliceExtractionLayout.compose(sourceLayout);
  // If the slice extracted was not at offset zero, then the resulting slice may
  // be indexed at a non-zero ciphertext. For example, imagine extracting a
  // slice out of the second ciphertext. Then computing the inverse of the slice
  // extraction layout and composing that with the source relation would mean
  // that the slice would map to the second ciphertext. But a slice extracted
  // from a tensor.extract_slice op is always indexed starting from zero.
  // Reindexing the the resulting relation to start from ciphertext zero.
  auto ctVarOffset =
      sliceExtractionLayout.getVarKindOffset(presburger::VarKind::Range);
  auto ctLowerBound = sliceExtractionLayout.getConstantBound64(
      presburger::BoundType::LB, ctVarOffset);
  if (!ctLowerBound) {
    return op.emitError() << "failed to get constant bound on ciphertext index";
  }
  auto zeroIndexedSliceLayout =
      shiftVar(sliceExtractionLayout, ctVarOffset, -ctLowerBound.value());

  Attribute kernelInfoAttr =
      layoutPreservingKernelInfo(op.getSource(), op.getResultType().getShape());
  LayoutAttr outputLayout = LayoutAttr::getFromIntegerRelation(
      op.getContext(), zeroIndexedSliceLayout);
  assignedLayouts.insert({op.getResult(), outputLayout});
  debugAssignLayout(op.getResult(), outputLayout);
  setResultLayoutAttr(op, kernelInfoAttr);
  return success();
}

CompatibilityResult LayoutPropagation::hasCompatibleArgumentLayouts(
    Operation* op) {
  LLVM_DEBUG(llvm::dbgs() << "Checking for compatible argument layouts for: "
                          << op->getName() << "\n");
  return TypeSwitch<Operation*, CompatibilityResult>(op)
      // Trivially true ops
      .Case<func::FuncOp, GenericOp, YieldOp, affine::AffineForOp,
            affine::AffineYieldOp, ConvertLayoutOp>(
          [&](auto op) { return CompatibilityResult{true, std::nullopt}; })
      // Ops with special rules
      .Case<DotOp, ReduceOp, MatvecOp, VecmatOp, MatmulOp, BatchMatmulOp,
            Conv1DOp, Conv1DNcwFcwOp, Conv2DOp, Conv2DNchwFchwOp,
            tensor::InsertSliceOp>(
          [&](auto op) { return hasCompatibleArgumentLayouts(op); })
      // By default, assume operands must all have the same layout.
      .Default([&](Operation* op) {
        std::optional<LayoutAttr> firstFoundLayout;
        // All operands require a layout unless the op implements
        // OperandLayoutRequirementOpInterface, which allows it to specify which
        // subset of operands require layouts.
        auto layoutReqIface = dyn_cast<OperandLayoutRequirementOpInterface>(op);

        for (auto& opOperand : op->getOpOperands()) {
          bool secretness = isSecret(opOperand.get(), solver);
          if (layoutReqIface && !layoutReqIface.operandRequiresLayout(
                                    opOperand.getOperandNumber(), secretness)) {
            continue;
          }

          if (!assignedLayouts.contains(opOperand.get())) {
            // If the operand has no layout, we can't propagate layout
            // information to the result.
            return CompatibilityResult{
                false, op->emitError("operand has no assigned layout")};
          }
          LayoutAttr layout = getComposedLayoutAttr(opOperand.get());

          if (!firstFoundLayout.has_value()) firstFoundLayout = layout;
          if (layout != firstFoundLayout.value()) {
            return CompatibilityResult{false, std::nullopt};
          }
        }

        return CompatibilityResult{true, std::nullopt};
      });
}

CompatibilityResult LayoutPropagation::hasCompatibleArgumentLayouts(DotOp op) {
  LayoutAttr lhsLayout = getComposedLayoutAttr(op.getOperand(0));
  LayoutAttr rhsLayout = getComposedLayoutAttr(op.getOperand(1));

  if (lhsLayout != rhsLayout) {
    return {false, std::nullopt};
  }

  // Outs operand (operand 2) should be 0D.
  LayoutAttr outsLayout = getComposedLayoutAttr(op.getOperand(2));
  if (outsLayout.getIntegerRelation().getNumDomainVars() != 0) {
    return {false, std::nullopt};
  }

  return {true, std::nullopt};
}

CompatibilityResult LayoutPropagation::hasCompatibleArgumentLayouts(
    ReduceOp op) {
  // The arguments of a ReduceOp are the tensor(s) to reduce and the
  // initializer values for the reduction.
  for (const auto& [input, init] : llvm::zip(op.getInputs(), op.getInits())) {
    if (!assignedLayouts.contains(input)) {
      return {false, op->emitError("input tensor has no assigned layout")};
    }
    if (!assignedLayouts.contains(init)) {
      return {false,
              op->emitError("initializer tensor has no assigned layout")};
    }

    LayoutAttr inputLayout = getComposedLayoutAttr(input);
    LayoutAttr initLayout = getComposedLayoutAttr(init);
    LayoutAttr reducedInputLayout =
        convertLayoutForReduce(inputLayout, op.getDimensions());

    if (reducedInputLayout != initLayout) {
      return {false, std::nullopt};
    }
  }

  return {true, std::nullopt};
}

CompatibilityResult LayoutPropagation::hasCompatibleArgumentLayouts(
    VecmatOp op) {
  // Currently only support secret vectors and plaintext matrices.
  linalg::ContractionOpInterface vecmatOp =
      cast<linalg::ContractionOpInterface>(op.getOperation());
  Value vec = vecmatOp.lhs();
  Value mat = vecmatOp.rhs();
  if (isSecret(mat, solver) || !isSecret(vec, solver)) {
    return {false,
            op->emitError("Only secret vectors and plaintext matrices are "
                          "supported for linalg.vecmat")};
  }

  if (!assignedLayouts.contains(vec)) {
    return {false, op->emitError("vector operand has no assigned layout")};
  }
  return {true, std::nullopt};
}

CompatibilityResult LayoutPropagation::hasCompatibleArgumentLayouts(
    MatvecOp op) {
  // Currently only support secret vectors and plaintext matrices.
  linalg::ContractionOpInterface matvecOp =
      cast<linalg::ContractionOpInterface>(op.getOperation());
  Value vec = matvecOp.rhs();
  Value mat = matvecOp.lhs();
  if (isSecret(mat, solver) || !isSecret(vec, solver)) {
    return {false,
            op->emitError("Only secret vectors and plaintext matrices are "
                          "supported for linalg.vecmat")};
  }

  if (!assignedLayouts.contains(vec)) {
    return {false, op->emitError("vector operand has no assigned layout")};
  }
  return {true, std::nullopt};
}

CompatibilityResult LayoutPropagation::hasCompatibleArgumentLayouts(
    MatmulOp op) {
  Value lhs = op.getOperand(0);
  Value rhs = op.getOperand(1);

  if (!assignedLayouts.contains(lhs)) {
    return {false, op->emitError("LHS operand has no assigned layout")};
  }
  if (!assignedLayouts.contains(rhs)) {
    return {false, op->emitError("RHS operand has no assigned layout")};
  }

  return {true, std::nullopt};
}

CompatibilityResult LayoutPropagation::hasCompatibleArgumentLayouts(
    BatchMatmulOp op) {
  Value lhs = op.getOperand(0);
  Value rhs = op.getOperand(1);

  if (!assignedLayouts.contains(lhs)) {
    return {false, op->emitError("LHS operand has no assigned layout")};
  }
  if (!assignedLayouts.contains(rhs)) {
    return {false, op->emitError("RHS operand has no assigned layout")};
  }

  return {true, std::nullopt};
}

CompatibilityResult LayoutPropagation::hasCompatibleArgumentLayouts(
    Conv1DOp op) {
  // Currently only support secret data and plaintext filters.
  Value data = op.getInputs().front();
  Value filter = op.getInputs().back();
  if (isSecret(filter, solver) || !isSecret(data, solver)) {
    return {false, op->emitError("Only secret data and plaintext filters are "
                                 "supported for linalg.conv1d")};
  }

  if (!assignedLayouts.contains(data)) {
    return {false, op->emitError("data operand has no assigned layout")};
  }
  return {true, std::nullopt};
}

CompatibilityResult LayoutPropagation::hasCompatibleArgumentLayouts(
    Conv2DOp op) {
  // Currently only support secret data and plaintext filters.
  Value data = op.getInputs().front();
  Value filter = op.getInputs().back();
  if (isSecret(filter, solver) || !isSecret(data, solver)) {
    return {false, op->emitError("Only secret data and plaintext filters are "
                                 "supported for linalg.conv2d")};
  }

  if (!assignedLayouts.contains(data)) {
    return {false, op->emitError("data operand has no assigned layout")};
  }
  return {true, std::nullopt};
}

CompatibilityResult LayoutPropagation::hasCompatibleArgumentLayouts(
    Conv1DNcwFcwOp op) {
  // Currently only support secret data and plaintext filters.
  Value data = op.getInputs().front();
  Value filter = op.getInputs().back();
  if (isSecret(filter, solver) || !isSecret(data, solver)) {
    return {false, op->emitError("Only secret data and plaintext filters are "
                                 "supported for linalg.conv_1d_ncw_fcw")};
  }

  if (!assignedLayouts.contains(data)) {
    return {false, op->emitError("data operand has no assigned layout")};
  }
  return {true, std::nullopt};
}

CompatibilityResult LayoutPropagation::hasCompatibleArgumentLayouts(
    Conv2DNchwFchwOp op) {
  // Currently only support secret data and plaintext filters.
  Value data = op.getInputs().front();
  Value filter = op.getInputs().back();
  if (isSecret(filter, solver) || !isSecret(data, solver)) {
    return {false, op->emitError("Only secret data and plaintext filters are "
                                 "supported for linalg.conv_2d_nchw_fchw")};
  }

  if (!assignedLayouts.contains(data)) {
    return {false, op->emitError("data operand has no assigned layout")};
  }
  return {true, std::nullopt};
}

CompatibilityResult LayoutPropagation::hasCompatibleArgumentLayouts(
    tensor::InsertSliceOp op) {
  // The arguments of a tensor::InsertSliceOp are the tensors to insert and the
  // tensor to insert into.
  auto insert = op.getSource();
  auto dest = op.getDest();

  if (!assignedLayouts.contains(insert)) {
    return {false, op->emitError("input tensor has no assigned layout")};
  }
  // The result layout of a partial insert into zeros follows from the source
  // layout alone.
  if (isPartialInsertIntoZeros(op)) return {true, std::nullopt};
  if (!isSlabInsert(op)) {
    return {false, op->emitError("unsupported tensor.insert_slice: the slice "
                                 "does not fill whole slabs of the result, "
                                 "and the destination is not all zeros")};
  }
  if (!assignedLayouts.contains(dest)) {
    return {false, op->emitError("destination tensor has no assigned layout")};
  }

  LayoutAttr insertLayout = getComposedLayoutAttr(insert);
  LayoutAttr destLayout = getComposedLayoutAttr(dest);
  auto destRelation = destLayout.getIntegerRelation();
  auto compatibleDestRelation = pushSliceLayoutThroughInsertSlice(
      SmallVector<int64_t>(op.getStaticSizes()), op.getResultType().getShape(),
      insertLayout.getIntegerRelation());
  assert(succeeded(compatibleDestRelation) && "expected to infer slice layout");

  // We compare layout attributes, which is a strict equality check on the
  // attribute string. This is more strict than comparing the IntegerRelations,
  // but equality checking on the relations is expensive.
  if (LayoutAttr::getFromIntegerRelation(
          op.getContext(), compatibleDestRelation.value()) != destLayout) {
    return {false, std::nullopt};
  }

  return {true, std::nullopt};
}

void LayoutPropagation::rectifyIncompatibleOperandLayouts(Operation* op) {
  LLVM_DEBUG({
    auto diag = op->emitRemark() << "Inserting layout conversion op due to "
                                    "disagreeing operand layouts";
    auto& note = diag.attachNote();
    for (auto operand : op->getOperands()) {
      LayoutAttr operandLayout;
      if (assignedLayouts.contains(operand))
        operandLayout = getComposedLayoutAttr(operand);
      note << "\n- Operand: " << operand << "; Layout: " << operandLayout;
    }
  });

  TypeSwitch<Operation*>(op)
      // These ops shouldn't rectify operand layouts
      .Case<func::FuncOp, func::ReturnOp, secret::GenericOp, secret::YieldOp,
            ConvertLayoutOp>([&](auto op) { return; })
      // Ops with special rules
      .Case<DotOp, ReduceOp, tensor::InsertOp, tensor::InsertSliceOp>(
          [&](auto op) { return rectifyIncompatibleOperandLayouts(op); })
      .Default([&](Operation* op) {
        // Prefer an operand with a secret ciphertext layout over a cleartext
        // constant: converting a cleartext operand is free because
        // FoldConvertLayoutIntoAssignLayout folds the conversion into its
        // assign_layout at compile time, whereas converting a secret ciphertext
        // incurs expensive homomorphic rotations and shift networks.
        mlir::IRRewriter builder(&getContext());
        auto isSecretOperand = [&](Value v) {
          return assignedLayouts.contains(v) && isSecret(v, solver);
        };
        auto it = llvm::find_if(op->getOperands(), isSecretOperand);
        if (it == op->getOperands().end()) {
          it = llvm::find_if(op->getOperands(), [this](Value v) {
            return assignedLayouts.contains(v);
          });
        }
        LayoutAttr targetLayout;
        if (it != op->getOperands().end()) {
          targetLayout = getComposedLayoutAttr(*it);
        } else if (op->getNumOperands() > 0) {
          FailureOr<LayoutAttr> defaultLayout =
              defaultLayoutForType(op->getOperand(0).getType());
          if (failed(defaultLayout)) return;
          targetLayout = *defaultLayout;
        } else {
          return;
        }

        for (auto& opOperand : op->getOpOperands()) {
          if (!assignedLayouts.contains(opOperand.get())) continue;
          LayoutAttr sourceLayout = getComposedLayoutAttr(opOperand.get());

          if (sourceLayout != targetLayout) {
            if (auto assignOp = opOperand.get().getDefiningOp<AssignLayoutOp>();
                assignOp && assignOp->hasOneUse()) {
              assignOp.setLayoutAttr(targetLayout);
              assignedLayouts[opOperand.get()] = targetLayout;
              setAttributeAssociatedWith(
                  opOperand.get(),
                  tensor_ext::TensorExtDialect::kLayoutAttrName, targetLayout);
              debugAssignLayout(opOperand.get(), targetLayout);
              continue;
            }
            // If the relations are provably equal, re-annotate in place without
            // emitting a redundant conversion op.
            if (opOperand.get().hasOneUse() &&
                targetLayout.getIntegerRelation().getSpace().isCompatible(
                    sourceLayout.getIntegerRelation().getSpace())) {
              if (isRelationEqual(targetLayout.getIntegerRelation(),
                                  sourceLayout.getIntegerRelation())) {
                assignedLayouts[opOperand.get()] = targetLayout;
                setAttributeAssociatedWith(
                    opOperand.get(),
                    tensor_ext::TensorExtDialect::kLayoutAttrName,
                    targetLayout);
                debugAssignLayout(opOperand.get(), targetLayout);
                continue;
              }
            }
            builder.setInsertionPoint(op);
            ConvertLayoutOp convertOp =
                ConvertLayoutOp::create(builder, op->getLoc(), opOperand.get(),
                                        sourceLayout, targetLayout);

            auto* lattice = solver->getOrCreateState<SecretnessLattice>(
                convertOp.getResult());
            lattice->getValue().setSecretness(
                isSecret(opOperand.get(), solver));

            // Layout of the result is the same as the target layout of the
            // conversion. Mostly this is done for consistency: all ops have
            // an attribute describing the layout of their results.
            OpBuilder builder(&getContext());
            assignedLayouts.insert({convertOp.getResult(), targetLayout});
            setResultLayoutAttr(convertOp,
                                findAttributeAssociatedWith(opOperand.get(),
                                                            kKernelInfoAttrName)
                                    .value_or(Attribute()));
            op->setOperand(opOperand.getOperandNumber(), convertOp.getResult());
          }
        }
      });
}

void LayoutPropagation::rectifyIncompatibleOperandLayouts(DotOp op) {
  mlir::IRRewriter builder(&getContext());
  builder.setInsertionPoint(op);

  LayoutAttr lhsLayout = getComposedLayoutAttr(op.getOperand(0));
  LayoutAttr rhsLayout = getComposedLayoutAttr(op.getOperand(1));

  if (lhsLayout != rhsLayout) {
    // Convert RHS to match LHS layout
    ConvertLayoutOp convertOp = ConvertLayoutOp::create(
        builder, op->getLoc(), op.getOperand(1), rhsLayout, lhsLayout);
    auto* lattice =
        solver->getOrCreateState<SecretnessLattice>(convertOp.getResult());
    lattice->getValue().setSecretness(isSecret(op.getOperand(1), solver));

    builder.replaceUsesWithIf(
        op.getOperand(1), convertOp.getResult(),
        [&](OpOperand& operand) { return operand.getOwner() == op; });
    assignedLayouts.insert({convertOp.getResult(), lhsLayout});
  }

  // Ensure Outs is 0D.
  LayoutAttr outsLayout = getComposedLayoutAttr(op.getOperand(2));
  if (outsLayout.getIntegerRelation().getNumDomainVars() != 0) {
    FailureOr<LayoutAttr> default0D =
        defaultLayoutForType(op.getOperand(2).getType());
    if (succeeded(default0D)) {
      ConvertLayoutOp convertOp =
          ConvertLayoutOp::create(builder, op->getLoc(), op.getOperand(2),
                                  outsLayout, default0D.value());
      auto* lattice =
          solver->getOrCreateState<SecretnessLattice>(convertOp.getResult());
      lattice->getValue().setSecretness(isSecret(op.getOperand(2), solver));

      builder.replaceUsesWithIf(
          op.getOperand(2), convertOp.getResult(),
          [&](OpOperand& operand) { return operand.getOwner() == op; });
      assignedLayouts.insert({convertOp.getResult(), default0D.value()});
    }
  }
}

void LayoutPropagation::rectifyIncompatibleOperandLayouts(ReduceOp op) {
  mlir::IRRewriter builder(&getContext());
  builder.setInsertionPoint(op);

  for (const auto& [input, init] : llvm::zip(op.getInputs(), op.getInits())) {
    LayoutAttr inputLayout = getComposedLayoutAttr(input);
    LayoutAttr initLayout = getComposedLayoutAttr(init);
    LayoutAttr reducedInputLayout =
        convertLayoutForReduce(inputLayout, op.getDimensions());

    if (reducedInputLayout != initLayout) {
      ConvertLayoutOp convertOp = ConvertLayoutOp::create(
          builder, op->getLoc(), init, initLayout, reducedInputLayout);
      Value toReplace = convertOp.getResult();
      builder.replaceUsesWithIf(init, toReplace, [&](OpOperand& operand) {
        return operand.getOwner() == op;
      });
      assignedLayouts.insert({toReplace, reducedInputLayout});
      setResultLayoutAttr(convertOp, findOperandKernelInfo(convertOp));
    }
  }
}

void LayoutPropagation::rectifyIncompatibleOperandLayouts(
    tensor::InsertSliceOp op) {
  // Update the dest tensor to align with the source tensor slice.
  LayoutAttr sliceLayout = getComposedLayoutAttr(op.getSource());
  auto maybeNewLayout = pushSliceLayoutThroughInsertSlice(
      SmallVector<int64_t>(op.getStaticSizes()), op.getResultType().getShape(),
      sliceLayout.getIntegerRelation());
  assert(succeeded(maybeNewLayout) && "expected to infer slice layout");
  auto newLayoutAttr = LayoutAttr::getFromIntegerRelation(
      op.getContext(), maybeNewLayout.value());

  if (!assignedLayouts.contains(op.getDest())) {
    assignedLayouts.insert({op.getDest(), newLayoutAttr});
    return;
  }

  mlir::IRRewriter builder(&getContext());
  builder.setInsertionPoint(op);
  LayoutAttr destLayout = getComposedLayoutAttr(op.getDest());
  auto convertLayoutOp = ConvertLayoutOp::create(
      builder, op->getLoc(), op.getDest(), destLayout, newLayoutAttr);
  Value toReplace = convertLayoutOp.getResult();
  builder.replaceUsesWithIf(op.getDest(), toReplace, [&](OpOperand& operand) {
    return operand.getOwner() == op;
  });
  assignedLayouts.insert({toReplace, newLayoutAttr});
  setResultLayoutAttr(convertLayoutOp, findOperandKernelInfo(convertLayoutOp));
}

void LayoutPropagation::rectifyIncompatibleOperandLayouts(tensor::InsertOp op) {
  // The scalar input's layout must be made to match the tensor input's layout.
  // Ideally we could be smarter here, for example to take a scalar layout
  // which is a single slot in a single ciphertext, and insert it into the
  // correct slot of the single ciphertext of the dest tensor via a mask and
  // rotate. But this kernel is not expected to be used with ciphertext inputs,
  // so we instead incur the cost of a layout conversion before the insert.
  mlir::IRRewriter builder(&getContext());
  builder.setInsertionPoint(op);

  LayoutAttr destLayout = getComposedLayoutAttr(op.getDest());
  LayoutAttr scalarLayout = getComposedLayoutAttr(op.getScalar());
  IntegerRelation destRel = destLayout.getIntegerRelation();
  std::optional<int64_t> destNumCts = destRel.getConstantBound64(
      presburger::BoundType::UB,
      // First range var is the ciphertext index, always has lower bound of
      // zero
      destRel.getVarKindOffset(presburger::VarKind::Range));
  assert(destNumCts.has_value());

  std::string newScalarLayoutStr = llvm::formatv(
      "{ [] -> [ct, slot] : 0 <= ct <= {0} and 0 <= slot <= {1} }",
      destNumCts.value(), minSlotCount - 1);
  LayoutAttr newScalarLayout =
      LayoutAttr::get(op.getContext(), newScalarLayoutStr);

  ConvertLayoutOp convertOp = ConvertLayoutOp::create(
      builder, op->getLoc(), op.getScalar(), scalarLayout, newScalarLayout);
  Value toReplace = convertOp.getResult();
  builder.replaceUsesWithIf(op.getScalar(), toReplace, [&](OpOperand& operand) {
    return operand.getOwner() == op;
  });
  assignedLayouts.insert({toReplace, newScalarLayout});
  setResultLayoutAttr(convertOp, findOperandKernelInfo(convertOp));
}

void LayoutPropagation::passLayoutThroughOp(Operation* op) {
  // All inputs have the same layout, so just propagate it to all results
  LayoutAttr layout = getComposedLayoutAttr(op->getOperand(0));
  for (Value result : op->getResults()) {
    assignedLayouts.insert({result, layout});
    debugAssignLayout(result, layout);
  }
  setResultLayoutAttr(op, findOperandKernelInfo(op));
}

FailureOr<LayoutAttr> LayoutPropagation::defaultLayoutForScalarType(
    Type scalarType) {
  auto* ctx = scalarType.getContext();
  OpBuilder builder(ctx);

  // Only support Int/Index/Float scalars,
  // fail for any other random type that might make it here.
  if (!isa<FloatType, IntegerType, IndexType>(scalarType)) {
    return failure();
  }

  std::string relationStr = llvm::formatv(
      "{ [] -> [ct, slot] : ct = 0 and 0 <= slot <= {0} }", minSlotCount - 1);
  return LayoutAttr::get(ctx, relationStr);
}

FailureOr<LayoutAttr> LayoutPropagation::defaultLayoutForType(Type type) {
  Type ty = type;
  if (SecretType secretType = dyn_cast<SecretType>(type)) {
    ty = secretType.getValueType();
  }

  RankedTensorType tensorType = dyn_cast<RankedTensorType>(ty);
  if (!tensorType) {
    LLVM_DEBUG(llvm::dbgs() << "defaultLayoutForType: not a tensor, calling "
                               "defaultLayoutForScalarType\n");
    return defaultLayoutForScalarType(ty);
  }

  LLVM_DEBUG(llvm::dbgs() << "defaultLayoutForType: tensor rank="
                          << tensorType.getRank() << "\n");
  if (tensorType.getRank() == 0) {
    LLVM_DEBUG(llvm::dbgs() << "defaultLayoutForType: rank 0 tensor, calling "
                               "defaultLayoutForScalarType\n");
    return defaultLayoutForScalarType(tensorType.getElementType());
  }

  // By default, each tensor is laid out in row-major order. The slots will be
  // repeated each N elements where N is the next power of two of the total
  // number of data elements.
  LLVM_DEBUG(llvm::dbgs() << "getting row-major layout map for type="
                          << tensorType << "\n");
  IntegerRelation relation =
      getRowMajorLayoutRelation(tensorType, minSlotCount);
  return LayoutAttr::getFromIntegerRelation(tensorType.getContext(), relation);
}

void LayoutPropagation::setResultLayoutAttr(Operation* op,
                                            Attribute kernelInfo) {
  for (Value result : op->getResults()) {
    Attribute resultKernelInfo = kernelInfo;
    if (!resultKernelInfo) {
      auto tensorType = dyn_cast<RankedTensorType>(result.getType());
      if (!tensorType) continue;
      resultKernelInfo =
          makeUngappedKernelInfoAttr(op->getContext(), tensorType.getShape());
    }
    setAttributeAssociatedWith(result, kKernelInfoAttrName, resultKernelInfo);
  }

  OpBuilder builder(&getContext());
  SmallVector<Attribute> resultLayouts = llvm::map_to_vector(
      op->getResults(),
      [&](Value result) -> Attribute { return assignedLayouts.at(result); });

  if (op->getNumResults() == 1) {
    op->setAttr(tensor_ext::TensorExtDialect::kLayoutAttrName,
                resultLayouts.front());
    return;
  }
  op->setAttr(tensor_ext::TensorExtDialect::kLayoutAttrName,
              builder.getArrayAttr(resultLayouts));
}

LogicalResult LayoutPropagation::requireSlots(Operation* op, int64_t slots) {
  if (slots <= minSlotCount) return success();
  int64_t needed = llvm::PowerOf2Ceil(slots);
  if (maxSlotCount > 0 && needed > maxSlotCount) {
    return op->emitOpError() << "needs " << slots
                             << " slots, but the backend's largest ring degree "
                             << maxRingDegree << " holds " << maxSlotCount;
  }
  requiredSlotCount = std::max(requiredSlotCount, needed);
  return failure();
}

LogicalResult LayoutPropagation::propagate() {
  DataFlowSolver solver;
  dataflow::loadBaselineAnalyses(solver);
  solver.load<SecretnessAnalysis>();
  if (failed(solver.initializeAndRun(getOperation()))) {
    return getOperation()->emitOpError()
           << "Failed to run secretness analysis.\n";
  }
  this->solver = &solver;

  LLVM_DEBUG(llvm::dbgs() << "Running layout propagation on operation: "
                          << getOperation()->getName() << " with "
                          << minSlotCount << " slots\n");
  WalkResult result =
      getOperation()->walk<WalkOrder::PreOrder>([&](Operation* op) {
        LogicalResult result = visitOperation(op);
        if (failed(result)) {
          return WalkResult::interrupt();
        }
        return WalkResult::advance();
      });
  return failure(result.wasInterrupted());
}

void LayoutPropagation::runOnOperation() {
  // The backend's largest ring bounds the slots a ciphertext holds: half the
  // ring degree, as parameter generation sizes the ring at twice the slot
  // count for every scheme.
  ModuleOp module = getOperation();
  Operation* root = module;
  FailureOr<int64_t> degree = getMaxRingDegree(module);
  if (failed(degree)) {
    signalPassFailure();
    return;
  }
  maxRingDegree = *degree;
  maxSlotCount = maxRingDegree / 2;

  // minSlotCount is a lower bound: it starts at the count an earlier run
  // recorded on the module, is raised for this run when a kernel needs more
  // slots, and is restored for the next run of the pass.
  int optionSlotCount = minSlotCount;
  llvm::scope_exit restoreOption([&] { minSlotCount = optionSlotCount; });
  minSlotCount = getLayoutSlotCount(root, minSlotCount);

  if (maxSlotCount > 0 && minSlotCount > maxSlotCount) {
    root->emitOpError() << "min-slot-count "
                        << static_cast<int64_t>(minSlotCount) << " exceeds the "
                        << maxSlotCount
                        << " slots of the backend's largest ring degree "
                        << maxRingDegree;
    signalPassFailure();
    return;
  }

  // A kernel's slot requirement is only known once its operands have layouts:
  // a strided conv reads its input with the gaps its producers left. Every
  // layout is packed for the same slot count, so when a kernel needs more,
  // propagation restarts from the input IR with the larger count.
  while (true) {
    OwningOpRef<Operation*> snapshot = root->clone();
    requiredSlotCount = 0;
    if (succeeded(propagate())) break;
    if (requiredSlotCount == 0) {
      signalPassFailure();
      return;
    }
    LLVM_DEBUG(llvm::dbgs() << "Restarting layout propagation with "
                            << requiredSlotCount << " slots\n");
    assignedLayouts.clear();
    for (auto [region, saved] :
         llvm::zip(root->getRegions(), snapshot->getRegions())) {
      region.takeBody(saved);
    }
    root->setAttrs(snapshot->getAttrDictionary());
    minSlotCount = requiredSlotCount;
  }

  // Later passes pack and size ciphertexts for the same slot count.
  module->setAttr(
      kLayoutSlotCountAttrName,
      IntegerAttr::get(IntegerType::get(&getContext(), 64), minSlotCount));

  // The level model of an op can need its layout and the slot count, for
  // example the Cyclops plan of a max pool. Report an op that has no level
  // model here, where an error is possible: the later level queries cannot
  // report it.
  if (failed(verifyLevelModels(module))) {
    signalPassFailure();
    return;
  }

  RewritePatternSet cleanupPatterns(&getContext());
  cleanupPatterns.add<tensor_ext::FoldConvertLayoutIntoAssignLayoutPattern>(
      &getContext());
  (void)applyPatternsGreedily(getOperation(), std::move(cleanupPatterns));
};

}  // namespace heir
}  // namespace mlir
