#include "lib/Utils/MaxPoolUtils.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>

#include "llvm/include/llvm/ADT/APFloat.h"               // from @llvm-project
#include "llvm/include/llvm/ADT/Twine.h"                 // from @llvm-project
#include "mlir/include/mlir/Dialect/Linalg/IR/Linalg.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Tensor/IR/Tensor.h"  // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinAttributes.h"      // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypes.h"           // from @llvm-project
#include "mlir/include/mlir/IR/Matchers.h"               // from @llvm-project
#include "mlir/include/mlir/IR/Operation.h"              // from @llvm-project
#include "mlir/include/mlir/IR/Value.h"                  // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"              // from @llvm-project

namespace mlir {
namespace heir {

bool isNegativeInfinity(Value value) {
  APFloat constant(0.0);
  return value && matchPattern(value, m_ConstantFloat(&constant)) &&
         constant.isInfinity() && constant.isNegative();
}

bool isNegativeInfinityTensor(Value init) {
  if (auto fillOp = init.getDefiningOp<linalg::FillOp>())
    return isNegativeInfinity(fillOp.getInputs()[0]);
  SplatElementsAttr splat;
  if (!matchPattern(init, m_Constant(&splat))) return false;
  auto floatAttr = dyn_cast<FloatAttr>(splat.getSplatValue<Attribute>());
  return floatAttr && floatAttr.getValue().isInfinity() &&
         floatAttr.getValue().isNegative();
}

bool everyMaxPoolWindowReadsRange(int64_t outputSize, int64_t window,
                                  int64_t stride, int64_t dilation,
                                  int64_t sourceBegin, int64_t sourceEnd) {
  for (int64_t o = 0; o < outputSize; ++o) {
    bool readsSource = false;
    for (int64_t j = 0; j < window && !readsSource; ++j) {
      int64_t position = o * stride + j * dilation;
      readsSource = position >= sourceBegin && position < sourceEnd;
    }
    if (!readsSource) return false;
  }
  return true;
}

tensor::PadOp getFoldedMaxPool2dPad(linalg::PoolingNchwMaxOp op) {
  // Walk back from the pool input through single-use reshapes to the pad.
  Value input = op.getInputs()[0];
  Value cursor = input;
  tensor::PadOp padOp;
  while (Operation* def = cursor.getDefiningOp()) {
    if (!cursor.hasOneUse()) return nullptr;
    padOp = dyn_cast<tensor::PadOp>(def);
    if (padOp) break;
    if (!isa<tensor::ExpandShapeOp, tensor::CollapseShapeOp, tensor::CastOp>(
            def))
      return nullptr;
    cursor = def->getOperand(0);
  }
  if (!padOp || !isNegativeInfinity(padOp.getConstantPaddingValue()))
    return nullptr;

  auto inputType = dyn_cast<RankedTensorType>(input.getType());
  auto windowType = dyn_cast<RankedTensorType>(op.getInputs()[1].getType());
  auto outputType = dyn_cast<RankedTensorType>(op.getOutputs()[0].getType());
  RankedTensorType sourceType = padOp.getSourceType();
  RankedTensorType paddedType = padOp.getResultType();
  if (!inputType || inputType.getRank() != 4 || !inputType.hasStaticShape() ||
      !windowType || !windowType.hasStaticShape() || !outputType ||
      !outputType.hasStaticShape() || !sourceType.hasStaticShape() ||
      !paddedType.hasStaticShape() || !padOp.getLow().empty() ||
      !padOp.getHigh().empty())
    return nullptr;

  // The same padding p > 0 on the two spatial dimensions, the last two of the
  // pad, and none on the others.
  ArrayRef<int64_t> low = padOp.getStaticLow();
  ArrayRef<int64_t> high = padOp.getStaticHigh();
  int64_t rank = low.size();
  if (rank < 2) return nullptr;
  int64_t padding = low[rank - 1];
  if (padding <= 0) return nullptr;
  for (int64_t dim = 0; dim < rank; ++dim) {
    int64_t expected = dim >= rank - 2 ? padding : 0;
    if (low[dim] != expected || high[dim] != expected) return nullptr;
  }
  // The reshapes only drop or add unit dimensions, so the padded images are
  // the images that the pool reads.
  if (paddedType.getNumElements() != inputType.getNumElements() ||
      paddedType.getDimSize(rank - 2) != inputType.getDimSize(2) ||
      paddedType.getDimSize(rank - 1) != inputType.getDimSize(3))
    return nullptr;

  // A window of only padding has the maximum -inf, which the kernel does not
  // give.
  auto strides = op.getStrides().getValues<int64_t>();
  auto dilations = op.getDilations().getValues<int64_t>();
  for (int64_t spatial : {0, 1}) {
    int64_t size = sourceType.getDimSize(rank - 2 + spatial);
    if (!everyMaxPoolWindowReadsRange(
            outputType.getDimSize(2 + spatial), windowType.getDimSize(spatial),
            strides[spatial], dilations[spatial], padding, padding + size))
      return nullptr;
  }
  return padOp;
}

bool isFoldedMaxPool2dPad(tensor::PadOp padOp) {
  // Walk forward from the pad through single-use reshapes to the pool.
  Value cursor = padOp.getResult();
  while (cursor.hasOneUse()) {
    Operation* user = *cursor.getUsers().begin();
    if (auto pool = dyn_cast<linalg::PoolingNchwMaxOp>(user))
      return pool.getInputs()[0] == cursor &&
             getFoldedMaxPool2dPad(pool) == padOp;
    if (!isa<tensor::ExpandShapeOp, tensor::CollapseShapeOp, tensor::CastOp>(
            user))
      return false;
    cursor = user->getResult(0);
  }
  return false;
}

// max(|domain_lower|, |domain_upper|) of a max pool, or failure with `reason`.
static FailureOr<double> getValueBound(Operation* op, std::string& reason) {
  auto lowerAttr = op->getAttrOfType<FloatAttr>("domain_lower");
  auto upperAttr = op->getAttrOfType<FloatAttr>("domain_upper");
  if (!lowerAttr || !upperAttr) {
    reason = "requires float domain_lower/domain_upper attributes";
    return failure();
  }
  double lower = lowerAttr.getValueAsDouble();
  double upper = upperAttr.getValueAsDouble();
  double valueBound = std::max(std::abs(lower), std::abs(upper));
  if (!(upper > lower) || !std::isfinite(valueBound)) {
    reason = "requires a finite domain with domain_lower < domain_upper";
    return failure();
  }
  return valueBound;
}

FailureOr<SupportedMaxPool> getSupportedMaxPool(linalg::PoolingNcwMaxOp op,
                                                std::string& reason) {
  auto inputType = dyn_cast<RankedTensorType>(op.getInputs()[0].getType());
  auto windowType = dyn_cast<RankedTensorType>(op.getInputs()[1].getType());
  auto outputType = dyn_cast<RankedTensorType>(op.getOutputs()[0].getType());
  if (!inputType || !windowType || !outputType || !inputType.hasStaticShape() ||
      !windowType.hasStaticShape() || !outputType.hasStaticShape()) {
    reason = "requires static shapes";
    return failure();
  }
  if (inputType.getDimSize(0) != 1) {
    reason = "requires a batch size of 1";
    return failure();
  }

  int64_t windowSize = windowType.getDimSize(0);
  int64_t stride = op.getStrides().getValues<int64_t>()[0];
  int64_t dilation = op.getDilations().getValues<int64_t>()[0];
  if (stride != windowSize || dilation != 1) {
    reason = "requires a stride equal to the window size and a dilation of 1";
    return failure();
  }

  int64_t length = inputType.getDimSize(2);
  int64_t outputLength = outputType.getDimSize(2);
  if (length != outputLength * windowSize) {
    reason =
        "requires an input length that the windows tile exactly; run "
        "--linalg-canonicalizations to pad or trim the input";
    return failure();
  }

  if (!isNegativeInfinityTensor(op.getOutputs()[0])) {
    reason = "requires a -inf init";
    return failure();
  }

  FailureOr<double> valueBound = getValueBound(op, reason);
  if (failed(valueBound)) return failure();

  return SupportedMaxPool{inputType.getDimSize(1), length, outputLength,
                          windowSize, *valueBound};
}

FailureOr<SupportedMaxPool2d> getSupportedMaxPool2d(linalg::PoolingNchwMaxOp op,
                                                    std::string& reason) {
  auto inputType = dyn_cast<RankedTensorType>(op.getInputs()[0].getType());
  auto windowType = dyn_cast<RankedTensorType>(op.getInputs()[1].getType());
  auto outputType = dyn_cast<RankedTensorType>(op.getOutputs()[0].getType());
  if (!inputType || !windowType || !outputType || !inputType.hasStaticShape() ||
      !windowType.hasStaticShape() || !outputType.hasStaticShape()) {
    reason = "requires static shapes";
    return failure();
  }
  if (inputType.getDimSize(0) != 1) {
    reason = "requires a batch size of 1";
    return failure();
  }

  // Cyclops' MaxPool2dConfig has one stride and one dilation.
  auto strides = op.getStrides().getValues<int64_t>();
  auto dilations = op.getDilations().getValues<int64_t>();
  if (strides[0] != strides[1] || dilations[0] != dilations[1]) {
    reason =
        "requires the same stride and the same dilation in both spatial "
        "dimensions";
    return failure();
  }

  SupportedMaxPool2d pool{inputType.getDimSize(1),
                          inputType.getDimSize(2),
                          inputType.getDimSize(3),
                          windowType.getDimSize(0),
                          windowType.getDimSize(1),
                          strides[0],
                          dilations[0],
                          /*valueBound=*/0.0};
  // The input holds the padded images, and the kernel adds the padding.
  if (auto foldedPadding =
          op->getAttrOfType<IntegerAttr>(kMaxPoolFoldedPaddingAttrName)) {
    pool.padding = foldedPadding.getInt();
    pool.height -= 2 * pool.padding;
    pool.width -= 2 * pool.padding;
    if (pool.padding <= 0 || pool.height < 1 || pool.width < 1) {
      reason = (Twine(kMaxPoolFoldedPaddingAttrName) +
                " must be positive and smaller than half the input size")
                   .str();
      return failure();
    }
  }
  MaxPool2dShape shape = pool.getKernelShape(/*numSlots=*/1);
  if (outputType.getDimSize(2) != shape.getOutputHeight() ||
      outputType.getDimSize(3) != shape.getOutputWidth()) {
    reason = "requires the floor-mode output size";
    return failure();
  }

  if (!isNegativeInfinityTensor(op.getOutputs()[0])) {
    reason = "requires a -inf init";
    return failure();
  }

  FailureOr<double> valueBound = getValueBound(op, reason);
  if (failed(valueBound)) return failure();
  pool.valueBound = *valueBound;
  return pool;
}

}  // namespace heir
}  // namespace mlir
