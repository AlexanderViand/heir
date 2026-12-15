#include "lib/Transforms/LinalgCanonicalizations/LinalgCanonicalizations.h"

#include <cassert>
#include <cstdint>
#include <cstring>
#include <optional>
#include <type_traits>
#include <utility>

#include "lib/Transforms/LinalgCanonicalizations/ConvPoolFusion.h"
#include "lib/Utils/MaxPoolUtils.h"
#include "lib/Utils/TensorUtils.h"
#include "llvm/include/llvm/ADT/APFloat.h"             // from @llvm-project
#include "llvm/include/llvm/ADT/DenseSet.h"            // from @llvm-project
#include "llvm/include/llvm/ADT/STLExtras.h"           // from @llvm-project
#include "llvm/include/llvm/ADT/SmallBitVector.h"      // from @llvm-project
#include "llvm/include/llvm/ADT/SmallVector.h"         // from @llvm-project
#include "llvm/include/llvm/ADT/SmallVectorExtras.h"   // from @llvm-project
#include "llvm/include/llvm/Support/MathExtras.h"      // from @llvm-project
#include "mlir/include/mlir/Dialect/Arith/IR/Arith.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Linalg/IR/Linalg.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Linalg/IR/LinalgInterfaces.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Linalg/Transforms/Transforms.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Tensor/IR/Tensor.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Utils/ReshapeOpsUtils.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Utils/StaticValueUtils.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Utils/StructuredOpsUtils.h"  // from @llvm-project
#include "mlir/include/mlir/IR/AffineExpr.h"  // from @llvm-project
#include "mlir/include/mlir/IR/AsmState.h"    // from @llvm-project
#include "mlir/include/mlir/IR/Attributes.h"  // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinAttributeInterfaces.h"  // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinAttributes.h"      // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypeInterfaces.h"  // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypes.h"           // from @llvm-project
#include "mlir/include/mlir/IR/IRMapping.h"              // from @llvm-project
#include "mlir/include/mlir/IR/MLIRContext.h"            // from @llvm-project
#include "mlir/include/mlir/IR/Matchers.h"               // from @llvm-project
#include "mlir/include/mlir/IR/OpDefinition.h"           // from @llvm-project
#include "mlir/include/mlir/IR/PatternMatch.h"           // from @llvm-project
#include "mlir/include/mlir/IR/Types.h"                  // from @llvm-project
#include "mlir/include/mlir/IR/Value.h"                  // from @llvm-project
#include "mlir/include/mlir/IR/ValueRange.h"             // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"              // from @llvm-project
#include "mlir/include/mlir/Transforms/GreedyPatternRewriteDriver.h"  // from @llvm-project

// IWYU pragma: begin_keep
#include "mlir/include/mlir/Dialect/Affine/IR/AffineOps.h"  // from @llvm-project
// IWYU pragma: end_keep

#define DEBUG_TYPE "linalg-canonicalizations"

namespace mlir {
namespace heir {

#define GEN_PASS_DEF_LINALGCANONICALIZATIONS
#include "lib/Transforms/LinalgCanonicalizations/LinalgCanonicalizations.h.inc"

struct FoldBroadcastExtractSlice
    : public OpRewritePattern<tensor::ExtractSliceOp> {
 public:
  FoldBroadcastExtractSlice(MLIRContext* context)
      : OpRewritePattern<tensor::ExtractSliceOp>(context) {}

  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(tensor::ExtractSliceOp extractSliceOp,
                                PatternRewriter& rewriter) const override {
    auto broadcastOp =
        extractSliceOp.getSource().getDefiningOp<linalg::BroadcastOp>();
    if (!broadcastOp) return failure();

    auto defConstantOp =
        broadcastOp.getInput().getDefiningOp<arith::ConstantOp>();
    if (!defConstantOp) return failure();

    ElementsAttr elementsAttr =
        dyn_cast<ElementsAttr>(defConstantOp.getValueAttr());
    if (auto denseResourceAttr =
            dyn_cast<DenseResourceElementsAttr>(defConstantOp.getValueAttr())) {
      const auto data = denseResourceAttr.getData();
      elementsAttr = DenseElementsAttr::getFromRawBuffer(
          denseResourceAttr.getType(), data);
    }

    if (!elementsAttr) return failure();

    auto isAllConstant = [](ArrayRef<OpFoldResult> mixed) {
      return llvm::all_of(mixed,
                          [](OpFoldResult ofr) { return isa<Attribute>(ofr); });
    };
    if (!isAllConstant(extractSliceOp.getMixedOffsets()) ||
        !isAllConstant(extractSliceOp.getMixedSizes()) ||
        !isAllConstant(extractSliceOp.getMixedStrides()))
      return failure();

    auto resultType = extractSliceOp.getType();
    if (!resultType.hasStaticShape()) return failure();

    auto broadcastInType =
        cast<RankedTensorType>(broadcastOp.getInput().getType());
    auto broadcastOutType =
        cast<RankedTensorType>(broadcastOp.getInit().getType());
    auto broadcastDims = broadcastOp.getDimensions();

    int64_t broadcastOutRank = broadcastOutType.getRank();
    SmallVector<int64_t> outToInDim(broadcastOutRank, -1);
    llvm::DenseSet<int64_t> addedDimsSet(broadcastDims.begin(),
                                         broadcastDims.end());
    int64_t inDimIdx = 0;
    for (int64_t i = 0; i < broadcastOutRank; ++i) {
      if (addedDimsSet.find(i) == addedDimsSet.end()) {
        outToInDim[i] = inDimIdx++;
      }
    }

    auto offsets = extractSliceOp.getStaticOffsets();
    auto strides = extractSliceOp.getStaticStrides();
    auto droppedDims = extractSliceOp.getDroppedDims();

    int64_t numElements = resultType.getNumElements();
    auto resultShape = resultType.getShape();

    auto inputValues = elementsAttr.getValues<Attribute>();

    SmallVector<Attribute> resultValues;
    resultValues.reserve(numElements);

    for (int64_t i = 0; i < numElements; ++i) {
      auto resultIndices = getIndicesFromRowMajorShape(
          i, SmallVector<int64_t>(resultShape.begin(), resultShape.end()));

      SmallVector<int64_t> fullSourceIndices(broadcastOutRank);
      int64_t rDim = 0;
      for (int64_t sDim = 0; sDim < broadcastOutRank; ++sDim) {
        if (droppedDims.test(sDim)) {
          fullSourceIndices[sDim] = offsets[sDim];
        } else {
          fullSourceIndices[sDim] =
              offsets[sDim] + resultIndices[rDim++] * strides[sDim];
        }
      }

      SmallVector<int64_t> inputIndices;
      for (int64_t sDim = 0; sDim < broadcastOutRank; ++sDim) {
        if (outToInDim[sDim] != -1) {
          inputIndices.push_back(fullSourceIndices[sDim]);
        }
      }

      auto flatIndex = getFlattenedIndex(
          broadcastInType,
          llvm::map_to_vector(inputIndices, [&](int64_t idx) -> OpFoldResult {
            return rewriter.getIndexAttr(idx);
          }));
      if (failed(flatIndex)) return failure();

      resultValues.push_back(inputValues[flatIndex.value()]);
    }

    auto resultAttr = DenseElementsAttr::get(resultType, resultValues);
    rewriter.replaceOpWithNewOp<arith::ConstantOp>(extractSliceOp, resultAttr);
    return success();
  }
};

struct FoldConstantLinalgTranspose
    : public OpRewritePattern<mlir::linalg::TransposeOp> {
 public:
  FoldConstantLinalgTranspose(MLIRContext* context)
      : OpRewritePattern<mlir::linalg::TransposeOp>(context) {}

  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(mlir::linalg::TransposeOp transposeOp,
                                PatternRewriter& rewriter) const override {
    ArrayRef<int64_t> outputShape = transposeOp.getInit().getType().getShape();
    ArrayRef<int64_t> permutation = transposeOp.getPermutation();

    TypedAttr attr;
    if (!matchPattern(transposeOp.getInput(), m_Constant(&attr)))
      return rewriter.notifyMatchFailure(transposeOp,
                                         "transpose input must be a constant");
    DenseElementsAttr denseAttr = dyn_cast<DenseElementsAttr>(attr);
    if (!denseAttr)
      return rewriter.notifyMatchFailure(
          transposeOp, "constant input must be a dense elements attribute");

    auto elementType = denseAttr.getElementType();
    if (elementType.isIntOrIndexOrFloat()) {
      DenseElementsAttr transposedDenseElementsAttr;
      if (auto intType = dyn_cast<IntegerType>(elementType)) {
        // This switch statement handles the different integer types with
        // templates instead of only using a generic APInt so that the
        // performance of accessing and transposing the element values is
        // improved.
        switch (intType.getWidth()) {
          case 1:
            transposedDenseElementsAttr =
                convertConstantToTransposedElementsAttr<bool>(
                    denseAttr, outputShape, permutation);
            break;
          case 8:
            transposedDenseElementsAttr =
                convertConstantToTransposedElementsAttr<int8_t>(
                    denseAttr, outputShape, permutation);
            break;
          case 16:
            transposedDenseElementsAttr =
                convertConstantToTransposedElementsAttr<int16_t>(
                    denseAttr, outputShape, permutation);
            break;
          case 32:
            transposedDenseElementsAttr =
                convertConstantToTransposedElementsAttr<int32_t>(
                    denseAttr, outputShape, permutation);
            break;
          case 64:
            transposedDenseElementsAttr =
                convertConstantToTransposedElementsAttr<int64_t>(
                    denseAttr, outputShape, permutation);
            break;
          default:
            transposedDenseElementsAttr =
                convertConstantToTransposedElementsAttr<APInt>(
                    denseAttr, outputShape, permutation);
        }
      } else {  // floating point
        // Likewise, floating point types are handled with templates to enable
        // better performance.
        if (elementType.isF32()) {
          transposedDenseElementsAttr =
              convertConstantToTransposedElementsAttr<float>(
                  denseAttr, outputShape, permutation);
        } else if (elementType.isF64()) {
          transposedDenseElementsAttr =
              convertConstantToTransposedElementsAttr<double>(
                  denseAttr, outputShape, permutation);
        } else {
          transposedDenseElementsAttr =
              convertConstantToTransposedElementsAttr<APFloat>(
                  denseAttr, outputShape, permutation);
        }
      }
      auto transposedConstantOp = arith::ConstantOp::create(
          rewriter, transposeOp.getLoc(), transposedDenseElementsAttr);
      rewriter.replaceOp(transposeOp, transposedConstantOp.getResult());
      return success();
    }
    return rewriter.notifyMatchFailure(transposeOp, "unsupported element type");
  }

 private:
  // Converts a constant DenseElementsAttr to a transposed DenseElementsAttr.
  template <typename BaseType>
  DenseElementsAttr convertConstantToTransposedElementsAttr(
      DenseElementsAttr inputDenseAttr, ArrayRef<int64_t> outputShape,
      ArrayRef<int64_t> permutation) const {
    auto attrValues = inputDenseAttr.getValues<BaseType>();
    auto numElements = inputDenseAttr.getNumElements();
    auto inputShape = inputDenseAttr.getType().getShape();
    SmallVector<BaseType> transposedValues;
    transposedValues.reserve(numElements);

    // For each element in the transposed tensor, find the corresponding element
    // in the original tensor, and add it to the vector of transposed values.
    for (int i = 0; i < numElements; ++i) {
      int64_t originalIndex = convertTransposedIndexToOriginalIndex(
          inputShape, numElements, permutation, i);
      transposedValues.push_back(attrValues[originalIndex]);
    }
    return DenseElementsAttr::get(
        RankedTensorType::get(outputShape, inputDenseAttr.getElementType()),
        llvm::ArrayRef<BaseType>(transposedValues));
  }

  // Converts a transposed index to an original index.
  int64_t convertTransposedIndexToOriginalIndex(ArrayRef<int64_t> inputShape,
                                                int64_t totalSize,
                                                ArrayRef<int64_t> permutation,
                                                int64_t transposedIndex) const {
    // First compute the position of the transposed index.
    int64_t remainder = transposedIndex;
    int64_t remainingTensorSize = totalSize;
    int64_t inputShapeSize = static_cast<int64_t>(inputShape.size());
    SmallVector<int64_t> transposedIndices;
    transposedIndices.reserve(inputShape.size());
    for (int64_t dim = 0; dim < inputShapeSize; ++dim) {
      int64_t dimSize = inputShape[permutation[dim]];
      remainingTensorSize /= dimSize;
      int64_t indexAtDim = remainder / remainingTensorSize;
      remainder %= remainingTensorSize;
      transposedIndices.push_back(indexAtDim);
    }

    // Convert to the original indices by applying the permutation.
    SmallVector<int64_t> originalIndices(permutation.size(), 0);
    for (int64_t dim = 0; dim < inputShapeSize; ++dim) {
      originalIndices[permutation[dim]] = transposedIndices[dim];
    }

    // Then compute the index in the original tensor.
    int64_t originalIndex = 0;
    int64_t remainingTransposedTensorSize = totalSize;
    for (int64_t dim = 0; dim < inputShapeSize; ++dim) {
      remainingTransposedTensorSize /= inputShape[dim];
      originalIndex += originalIndices[dim] * remainingTransposedTensorSize;
    }
    return originalIndex;
  }
};

struct FoldConstantFill : public OpRewritePattern<mlir::linalg::FillOp> {
 public:
  FoldConstantFill(MLIRContext* context)
      : OpRewritePattern<mlir::linalg::FillOp>(context) {}

  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(mlir::linalg::FillOp fillOp,
                                PatternRewriter& rewriter) const override {
    auto value = getAsOpFoldResult(fillOp.getInputs()[0]);
    if (isa<Value>(value))
      return rewriter.notifyMatchFailure(fillOp,
                                         "fill value must be a constant");
    if (fillOp.getResults().empty()) {
      // memref semantics
      return rewriter.notifyMatchFailure(
          fillOp, "fillOp with memref semantics not supported");
    }
    auto outputTy = cast<RankedTensorType>(fillOp.getResultTypes()[0]);
    rewriter.replaceOpWithNewOp<arith::ConstantOp>(
        fillOp, outputTy,
        DenseElementsAttr::get(outputTy, cast<Attribute>(value)));
    return success();
  }
};

struct FoldConstantBroadcast
    : public OpRewritePattern<mlir::linalg::BroadcastOp> {
 public:
  FoldConstantBroadcast(MLIRContext* context)
      : OpRewritePattern<mlir::linalg::BroadcastOp>(context) {}

  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(mlir::linalg::BroadcastOp broadcastOp,
                                PatternRewriter& rewriter) const override {
    auto value = getAsOpFoldResult(broadcastOp.getInput());
    if (isa<Value>(value))
      return rewriter.notifyMatchFailure(broadcastOp,
                                         "broadcast input must be a constant");

    auto elementsAttr = dyn_cast<ElementsAttr>(cast<Attribute>(value));
    if (auto denseResourceAttr =
            dyn_cast<DenseResourceElementsAttr>(cast<Attribute>(value))) {
      const auto data = denseResourceAttr.getData();
      // Limit size to avoid huge constants in IR.
      if (data.size() > 1024 * 1024)
        return rewriter.notifyMatchFailure(
            broadcastOp, "broadcast output too large to fold");

      elementsAttr = DenseElementsAttr::getFromRawBuffer(
          denseResourceAttr.getType(), data);
    }

    if (!elementsAttr)
      return rewriter.notifyMatchFailure(broadcastOp,
                                         "input must be an elements attribute");

    auto outputTy = cast<RankedTensorType>(broadcastOp.getResultTypes()[0]);

    // Replace with the new broadcasted constant.
    // If it's a splat, we can stay with splat.
    if (auto splatInput = dyn_cast<SplatElementsAttr>(elementsAttr)) {
      auto broadcastedInput = SplatElementsAttr::get(
          outputTy, splatInput.getSplatValue<Attribute>());
      rewriter.replaceOpWithNewOp<arith::ConstantOp>(broadcastOp, outputTy,
                                                     broadcastedInput);
      return success();
    }

    auto broadcastInType =
        cast<RankedTensorType>(broadcastOp.getInput().getType());
    auto broadcastDims = broadcastOp.getDimensions();
    int64_t broadcastOutRank = outputTy.getRank();

    SmallVector<int64_t> outToInDim(broadcastOutRank, -1);
    llvm::DenseSet<int64_t> addedDimsSet(broadcastDims.begin(),
                                         broadcastDims.end());
    int64_t inDimIdx = 0;
    for (int64_t i = 0; i < broadcastOutRank; ++i) {
      if (addedDimsSet.find(i) == addedDimsSet.end()) {
        outToInDim[i] = inDimIdx++;
      }
    }

    auto inputValues = elementsAttr.getValues<Attribute>();
    SmallVector<Attribute> resultValues;
    int64_t numElements = outputTy.getNumElements();
    resultValues.reserve(numElements);

    auto resultShape = outputTy.getShape();
    for (int64_t i = 0; i < numElements; ++i) {
      auto resultIndices = getIndicesFromRowMajorShape(
          i, SmallVector<int64_t>(resultShape.begin(), resultShape.end()));
      SmallVector<int64_t> inputIndices;
      for (int64_t sDim = 0; sDim < broadcastOutRank; ++sDim) {
        if (outToInDim[sDim] != -1) {
          inputIndices.push_back(resultIndices[sDim]);
        }
      }
      auto flatIndex = getFlattenedIndex(
          broadcastInType,
          llvm::map_to_vector(inputIndices, [&](int64_t idx) -> OpFoldResult {
            return rewriter.getIndexAttr(idx);
          }));
      if (failed(flatIndex)) return failure();
      resultValues.push_back(inputValues[flatIndex.value()]);
    }

    auto resultAttr = DenseElementsAttr::get(outputTy, resultValues);
    rewriter.replaceOpWithNewOp<arith::ConstantOp>(broadcastOp, outputTy,
                                                   resultAttr);
    return success();
  }
};

// Folds linalg.map operations that apply a single elementwise operation into
// the elementwise operation on the tensors. This requires that the destination
// tensor was created with a tensor.empty operation.
struct LinalgMapToElementwise : public OpRewritePattern<mlir::linalg::MapOp> {
 public:
  LinalgMapToElementwise(MLIRContext* context)
      : OpRewritePattern<mlir::linalg::MapOp>(context) {}

  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(mlir::linalg::MapOp mapOp,
                                PatternRewriter& rewriter) const override {
    auto dest = mapOp.getInit();
    // The mapper should have exactly two operations (the second is a yield).
    auto* mapper = mapOp.getBody(0);
    if (mapper->getOperations().size() != 2)
      return rewriter.notifyMatchFailure(
          mapOp, "mapper block must have exactly two operations");

    // The operation should be elementwise.
    Operation& op = mapper->getOperations().front();
    if (!op.hasTrait<mlir::OpTrait::Elementwise>())
      return rewriter.notifyMatchFailure(
          mapOp, "operation in mapper must be elementwise");

    auto* elementwiseOp = rewriter.create(
        mapOp->getLoc(), op.getName().getIdentifier(), mapOp.getInputs(),
        TypeRange(dest.getType()), mapOp->getAttrs(), {}, {});
    rewriter.replaceOp(mapOp, elementwiseOp);
    if (dest.use_empty() && dest.getDefiningOp())
      rewriter.eraseOp(dest.getDefiningOp());
    return success();
  }
};

// Folds linalg.generic operations that apply a elementwise operations
// into the elementwise operations on the tensors. The indexing maps must all be
// identity maps and the iterator types must all be parallel.
struct LinalgGenericToElementwise
    : public OpRewritePattern<mlir::linalg::GenericOp> {
 public:
  LinalgGenericToElementwise(MLIRContext* context)
      : OpRewritePattern<mlir::linalg::GenericOp>(context) {}

  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(mlir::linalg::GenericOp genericOp,
                                PatternRewriter& rewriter) const override {
    // The operations should be elementwise or constants.
    for (auto& op : genericOp.getBody()->getOperations()) {
      if (isa<linalg::YieldOp>(op) || isa<arith::ConstantOp>(op)) continue;
      if (!OpTrait::hasElementwiseMappableTraits(&op)) {
        return rewriter.notifyMatchFailure(
            genericOp,
            "requires operations in generic body to have elementwise "
            "mappable traits");
      }
    }

    // Check that the indexing maps are the identity.
    for (auto mapAttr : genericOp.getIndexingMapsArray()) {
      if (!mapAttr.isIdentity()) {
        return rewriter.notifyMatchFailure(
            genericOp,
            "genericOp with non-identity indexing map not supported");
      }
    }

    // Check that the iterator types are all parallel.
    for (auto iteratorType : genericOp.getIteratorTypesArray()) {
      if (iteratorType != utils::IteratorType::parallel) {
        return rewriter.notifyMatchFailure(
            genericOp,
            "genericOp with non-parallel iterator type not supported");
      }
    }

    // Now replace the body with corresponding elementwise operations.
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPoint(genericOp);
    IRMapping bvm;

    // Map the block arguments to the tensor operands of the generic op.
    for (auto const& [i, arg] :
         llvm::enumerate(genericOp.getRegion().getArguments())) {
      bvm.map(arg, genericOp.getOperand(i));
    }

    for (auto& innerOp : genericOp.getBody()->getOperations()) {
      if (isa<linalg::YieldOp>(innerOp)) {
        SmallVector<Value> results;
        results.reserve(innerOp.getNumOperands());
        for (auto [idx, operand] : llvm::enumerate(innerOp.getOperands())) {
          if (bvm.contains(operand)) {
            results.push_back(bvm.lookup(operand));
          } else if (operand.getParentBlock() != genericOp.getBody()) {
            // If the yielded value is defined outside the generic op, we must
            // splat it to match the output shape.
            auto resultTensorType =
                cast<RankedTensorType>(genericOp.getResult(idx).getType());
            Value splatTensor = tensor::SplatOp::create(
                rewriter, genericOp.getLoc(), resultTensorType, operand);
            bvm.map(operand, splatTensor);
            results.push_back(splatTensor);
          } else {
            return rewriter.notifyMatchFailure(
                genericOp,
                "yielded value defined inside generic but not mapped");
          }
        }
        rewriter.replaceOp(genericOp, results);
        break;
      }

      // Since the generic indexing map and iterator types are the same for all
      // results, each result shape should be the same so use the first result
      // to infer the shapes of the tensor values.
      auto resultTensorShape =
          cast<RankedTensorType>(genericOp.getResult(0).getType()).getShape();
      for (auto& operand : innerOp.getOpOperands()) {
        Value operandValue = operand.get();
        if (auto blockArgument = dyn_cast<BlockArgument>(operandValue)) {
          assert(blockArgument.getArgNumber() < genericOp.getInputs().size() &&
                 "expecting that the elementwise operation does not use the "
                 "output's initial values");
          // Map the block argument to the operand of the generic op.
          bvm.map(operandValue,
                  genericOp.getOperand(blockArgument.getArgNumber()));
        } else if (operandValue.getParentBlock() != genericOp.getBody()) {
          // If this isn't a block argument and wasn't defined in the generic,
          // then it must be a constant from outside the generic. The shape of
          // the splat constant must match the result of this op since
          // all of the operations are elementwise.
          Value splatTensor = tensor::SplatOp::create(
              rewriter, genericOp.getLoc(),
              RankedTensorType::get(resultTensorShape, operandValue.getType()),
              operandValue);
          bvm.map(operandValue, splatTensor);
        } else {
          // This was defined within the generic op so it must be a result of
          // some other innerOp and its value must have a mapping in bvm.
          assert(bvm.lookup(operandValue) &&
                 "expected a mapping for this value");
        }
      }
      auto newInputs = llvm::to_vector(llvm::map_range(
          innerOp.getOperands(), [&](Value v) { return bvm.lookup(v); }));
      auto newDestTypes = llvm::to_vector(
          llvm::map_range(innerOp.getResultTypes(), [&](Type t) -> Type {
            return RankedTensorType::get(resultTensorShape, t);
          }));
      SmallVector<NamedAttribute> newAttrs = {innerOp.getAttrs().begin(),
                                              innerOp.getAttrs().end()};
      for (auto attr : genericOp->getAttrs()) {
        if (attr.getName().getValue() != "iterator_types" &&
            attr.getName().getValue() != "indexing_maps" &&
            attr.getName().getValue() != "operandSegmentSizes") {
          newAttrs.push_back(attr);
        }
      }
      auto* elementwiseOp = rewriter.create(
          genericOp->getLoc(), innerOp.getName().getIdentifier(), newInputs,
          newDestTypes, newAttrs, {}, {});
      bvm.map(innerOp.getResults(), elementwiseOp->getResults());
    }

    return success();
  }
};

struct BroadcastToExpandShape
    : public OpRewritePattern<mlir::linalg::BroadcastOp> {
 public:
  BroadcastToExpandShape(MLIRContext* context)
      : OpRewritePattern<mlir::linalg::BroadcastOp>(context) {}

  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(mlir::linalg::BroadcastOp broadcastOp,
                                PatternRewriter& rewriter) const override {
    // If the broadcast is only reassociating dimensions, replace with
    // expand_shape.
    SliceVerificationResult res = isRankReducedType(
        broadcastOp.getInit().getType(), broadcastOp.getInput().getType());
    if (res != SliceVerificationResult::Success)
      return rewriter.notifyMatchFailure(
          broadcastOp, "broadcast must be a rank-reducing broadcast");

    SmallVector<ReassociationIndices> expandingMap =
        getReassociationForReshapeAtDim(
            broadcastOp.getInit().getType().getRank(),
            broadcastOp.getDimensions());
    rewriter.replaceOpWithNewOp<tensor::ExpandShapeOp>(
        broadcastOp, broadcastOp.getInit().getType(), broadcastOp.getInput(),
        expandingMap);
    return success();
  }
};

// convert-to-ciphertext-semantics lowers linalg.matvec but not linalg.vecmat,
// so rewrite every vecmat x * W as the matvec W^T * x. When W is itself a
// transpose W = A^T, use A directly instead of transposing twice.
struct RewriteVecmatAsMatvec : public OpRewritePattern<mlir::linalg::VecmatOp> {
 public:
  RewriteVecmatAsMatvec(MLIRContext* context)
      : OpRewritePattern<mlir::linalg::VecmatOp>(context) {}

  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(mlir::linalg::VecmatOp vecmatOp,
                                PatternRewriter& rewriter) const override {
    Value vector = vecmatOp.getInputs()[0];
    Value matrix = vecmatOp.getInputs()[1];

    Value transposedMatrix;
    auto transposeOp = matrix.getDefiningOp<linalg::TransposeOp>();
    if (transposeOp &&
        transposeOp.getPermutation() == ArrayRef<int64_t>{1, 0}) {
      transposedMatrix = transposeOp.getInput();
    } else {
      auto matrixType = cast<RankedTensorType>(matrix.getType());
      auto emptyOp = tensor::EmptyOp::create(
          rewriter, vecmatOp.getLoc(),
          {matrixType.getDimSize(1), matrixType.getDimSize(0)},
          matrixType.getElementType());
      transposedMatrix = linalg::TransposeOp::create(
                             rewriter, vecmatOp.getLoc(), matrix,
                             emptyOp.getResult(), ArrayRef<int64_t>{1, 0})
                             .getResult()[0];
    }

    rewriter.replaceOpWithNewOp<linalg::MatvecOp>(
        vecmatOp, vecmatOp.getResultTypes()[0],
        ValueRange{transposedMatrix, vector}, vecmatOp.getDpsInits()[0]);
    return success();
  }
};

struct RewriteAvgPoolAsConv1D
    : public OpRewritePattern<mlir::linalg::PoolingNcwSumOp> {
 public:
  RewriteAvgPoolAsConv1D(MLIRContext* context)
      : OpRewritePattern<mlir::linalg::PoolingNcwSumOp>(context) {}

  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(mlir::linalg::PoolingNcwSumOp poolOp,
                                PatternRewriter& rewriter) const override {
    auto inputTy = cast<RankedTensorType>(poolOp.getInputs()[0].getType());
    auto filterTy = cast<RankedTensorType>(poolOp.getInputs()[1].getType());
    auto outputTy = cast<RankedTensorType>(poolOp.getResultTypes()[0]);

    auto c = inputTy.getDimSize(1);
    auto eltTy = filterTy.getElementType();
    auto kernelShape = SmallVector<int64_t>{c, c, filterTy.getDimSize(0)};
    auto kernelTy = RankedTensorType::get(kernelShape, eltTy);

    // Create kernel value attributes of ones and zeros for the filter.
    Attribute zeroAttr = rewriter.getZeroAttr(eltTy);
    Attribute oneAttr = rewriter.getOneAttr(eltTy);

    // If there is a constant division (or multiplication by the reciprocal)
    // following the sum pool, update the kernel of ones to be 1 / divValue.
    // This is a common enough pattern since it represents an average pool.
    Attribute avgAttr = oneAttr;
    Value avgPoolOutput;
    if (poolOp->hasOneUse()) {
      Operation* scaleOp = *poolOp->getUsers().begin();
      OpOperand& use = *poolOp->getUses().begin();
      // `c / pool` is not an average; only `pool / c` and `pool * c` are.
      bool poolIsDividend =
          !isa<arith::DivFOp>(scaleOp) || use.getOperandNumber() == 0;
      if (isa<arith::DivFOp, arith::MulFOp>(scaleOp) && poolIsDividend) {
        if (auto constantAttr = dyn_cast<Attribute>(getAsOpFoldResult(
                scaleOp->getOperand(1 - use.getOperandNumber())))) {
          if (auto splatAttr = dyn_cast<SplatElementsAttr>(
                  cast<DenseElementsAttr>(constantAttr))) {
            auto scale = splatAttr.getSplatValue<APFloat>();
            if (isa<arith::DivFOp>(scaleOp))
              scale = APFloat::getOne(scale.getSemantics()) / scale;
            avgAttr = rewriter.getFloatAttr(eltTy, scale);
            avgPoolOutput = scaleOp->getResult(0);
          }
        }
      }
    }

    // Build average pooling kernel as a special type of convolution. The kernel
    // computes a window average, so it is a fixed constant
    // (1 / divValue) where f == c and zeros where f != c (so each
    // channel is averaged independently) and strides equal to the pooling
    // sizes. See
    // https://machinelearningmastery.com/pooling-layers-for-convolutional-neural-networks/
    int64_t w = filterTy.getDimSize(0);
    int64_t numElements = c * c * w;
    SmallVector<Attribute> values(numElements, zeroAttr);

    for (int64_t f_idx = 0; f_idx < c; ++f_idx) {
      for (int64_t c_idx = 0; c_idx < c; ++c_idx) {
        if (f_idx == c_idx) {
          for (int64_t w_idx = 0; w_idx < w; ++w_idx) {
            int64_t idx = f_idx * (c * w) + c_idx * w + w_idx;
            values[idx] = avgAttr;
          }
        }
      }
    }

    TypedAttr kernelVals = DenseElementsAttr::get(kernelTy, values);
    auto kernel =
        arith::ConstantOp::create(rewriter, poolOp.getLoc(), kernelVals);
    Value conv = linalg::Conv1DNcwFcwOp::create(
                     rewriter, poolOp.getLoc(), outputTy,
                     ValueRange{poolOp.getInputs()[0], kernel},
                     ValueRange{poolOp.getOutputs()[0]}, poolOp.getStrides(),
                     poolOp.getDilations())
                     .getResult(0);

    if (avgPoolOutput) {
      rewriter.replaceAllUsesWith(avgPoolOutput, conv);
    } else {
      rewriter.replaceOp(poolOp, conv);
    }
    return success();
  }
};

// A global pool has one window that covers the whole image, so the output is
// 1x1 per channel.
static bool isGlobalPool(RankedTensorType inputTy, RankedTensorType filterTy,
                         RankedTensorType outputTy) {
  return inputTy.hasStaticShape() && filterTy.hasStaticShape() &&
         inputTy.getDimSize(0) == 1 && outputTy.getDimSize(2) == 1 &&
         outputTy.getDimSize(3) == 1 &&
         filterTy.getDimSize(0) == inputTy.getDimSize(2) &&
         filterTy.getDimSize(1) == inputTy.getDimSize(3);
}

// The pooling kernel of a global pool, flattened to c x (c*h*w), is the matrix
// of a matvec on the flattened input.
static Value rewriteGlobalPoolAsMatvec(linalg::PoolingNchwSumOp poolOp,
                                       DenseElementsAttr kernel,
                                       PatternRewriter& rewriter) {
  Location loc = poolOp.getLoc();
  auto outputTy = cast<RankedTensorType>(poolOp.getResultTypes()[0]);
  int64_t c = kernel.getType().getDimSize(0);
  auto matrixTy = RankedTensorType::get({c, kernel.getNumElements() / c},
                                        kernel.getType().getElementType());
  Value matrix =
      arith::ConstantOp::create(rewriter, loc, kernel.reshape(matrixTy));

  SmallVector<ReassociationIndices> flatten = {{0, 1, 2, 3}};
  Value vec = tensor::CollapseShapeOp::create(rewriter, loc,
                                              poolOp.getInputs()[0], flatten);
  Value init = tensor::CollapseShapeOp::create(rewriter, loc,
                                               poolOp.getOutputs()[0], flatten);
  Value matvec =
      linalg::MatvecOp::create(rewriter, loc, init.getType(),
                               ValueRange{matrix, vec}, ValueRange{init})
          .getResult(0);
  return tensor::ExpandShapeOp::create(rewriter, loc, outputTy, matvec,
                                       flatten);
}

struct RewriteAvgPoolAsConv2D
    : public OpRewritePattern<mlir::linalg::PoolingNchwSumOp> {
 public:
  RewriteAvgPoolAsConv2D(MLIRContext* context)
      : OpRewritePattern<mlir::linalg::PoolingNchwSumOp>(context) {}

  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(mlir::linalg::PoolingNchwSumOp poolOp,
                                PatternRewriter& rewriter) const override {
    auto inputTy = cast<RankedTensorType>(poolOp.getInputs()[0].getType());
    auto filterTy = cast<RankedTensorType>(poolOp.getInputs()[1].getType());
    auto outputTy = cast<RankedTensorType>(poolOp.getResultTypes()[0]);

    auto c = inputTy.getDimSize(1);
    auto eltTy = filterTy.getElementType();
    auto kernelShape = SmallVector<int64_t>{c, c, filterTy.getDimSize(0),
                                            filterTy.getDimSize(1)};
    auto kernelTy = RankedTensorType::get(kernelShape, eltTy);

    // Create kernel value attributes of ones and zeros for the filter.
    Attribute zeroAttr = rewriter.getZeroAttr(eltTy);
    Attribute oneAttr = rewriter.getOneAttr(eltTy);

    // If there is a constant division (or multiplication by the reciprocal)
    // following the sum pool, update the kernel of ones to be 1 / divValue.
    // This is a common enough pattern since it represents an average pool.
    Attribute avgAttr = oneAttr;
    Value avgPoolOutput;
    if (poolOp->hasOneUse()) {
      Operation* scaleOp = *poolOp->getUsers().begin();
      OpOperand& use = *poolOp->getUses().begin();
      // `c / pool` is not an average; only `pool / c` and `pool * c` are.
      bool poolIsDividend =
          !isa<arith::DivFOp>(scaleOp) || use.getOperandNumber() == 0;
      if (isa<arith::DivFOp, arith::MulFOp>(scaleOp) && poolIsDividend) {
        if (auto constantAttr = dyn_cast<Attribute>(getAsOpFoldResult(
                scaleOp->getOperand(1 - use.getOperandNumber())))) {
          if (auto splatAttr = dyn_cast<SplatElementsAttr>(
                  cast<DenseElementsAttr>(constantAttr))) {
            auto scale = splatAttr.getSplatValue<APFloat>();
            if (isa<arith::DivFOp>(scaleOp))
              scale = APFloat::getOne(scale.getSemantics()) / scale;
            avgAttr = rewriter.getFloatAttr(eltTy, scale);
            avgPoolOutput = scaleOp->getResult(0);
          }
        }
      }
    }

    // Build average pooling kernel as a special type of convolution. The kernel
    // computes an average of pixels in a zone, so it constants a fixed constant
    // (one or 1 / divValue) where f == c and zeros where f != c (so each
    // channel is averaged independently) and strides equal to the pooling
    // sizes. See
    // https://machinelearningmastery.com/pooling-layers-for-convolutional-neural-networks/
    int64_t kh = filterTy.getDimSize(0);
    int64_t kw = filterTy.getDimSize(1);
    int64_t numElements = c * c * kh * kw;
    SmallVector<Attribute> values(numElements, zeroAttr);

    for (int64_t f_idx = 0; f_idx < c; ++f_idx) {
      for (int64_t c_idx = 0; c_idx < c; ++c_idx) {
        if (f_idx == c_idx) {
          for (int64_t h_idx = 0; h_idx < kh; ++h_idx) {
            for (int64_t w_idx = 0; w_idx < kw; ++w_idx) {
              int64_t idx = f_idx * (c * kh * kw) + c_idx * (kh * kw) +
                            h_idx * kw + w_idx;
              values[idx] = avgAttr;
            }
          }
        }
      }
    }

    auto kernelVals = DenseElementsAttr::get(kernelTy, values);
    Value conv;
    if (isGlobalPool(inputTy, filterTy, outputTy)) {
      conv = rewriteGlobalPoolAsMatvec(poolOp, kernelVals, rewriter);
    } else {
      auto kernel =
          arith::ConstantOp::create(rewriter, poolOp.getLoc(), kernelVals);
      conv = linalg::Conv2DNchwFchwOp::create(
                 rewriter, poolOp.getLoc(), outputTy,
                 ValueRange{poolOp.getInputs()[0], kernel},
                 ValueRange{poolOp.getOutputs()[0]}, poolOp.getStrides(),
                 poolOp.getDilations())
                 .getResult(0);
    }

    if (avgPoolOutput) {
      rewriter.replaceAllUsesWith(avgPoolOutput, conv);
    } else {
      rewriter.replaceOp(poolOp, conv);
    }
    return success();
  }
};

/// A rewrite pattern that fuses a 2D convolution operation followed by a 2D
/// sum pooling operation (and optional average-pooling division/multiplication)
/// into a single, equivalent 2D convolution operation.
///
/// Mathematical Foundation:
/// Let Conv(X, W) be a convolution with stride s_c and filter W.
/// Let Pool(Y) be a sum pooling with window P and stride s_p.
/// The cascade Pool(Conv(X, W)) is equivalent to a single convolution Conv(X,
/// W_eff) with effective stride s_eff = s_c * s_p, and effective filter W_eff.
/// W_eff is computed by convolving the original weights W with the pooling
/// window (acting as a uniform filter of ones).
///
/// If a trailing division or multiplication by a constant (average pooling) is
/// present, it is folded directly into the effective weights W_eff by scaling
/// them.
///
/// Constraints:
/// - Only supports batch size 1.
/// - Only supports static shapes.
/// - Pooling padding must be 0 (no padding on the pooling layer). Boundary
/// zeroing
///   cannot be easily folded into a standard convolution.
struct FuseConv2DPooling : public OpRewritePattern<linalg::PoolingNchwSumOp> {
 public:
  FuseConv2DPooling(MLIRContext* context)
      : OpRewritePattern<linalg::PoolingNchwSumOp>(context, /*benefit=*/2) {}

  LogicalResult matchAndRewrite(linalg::PoolingNchwSumOp poolOp,
                                PatternRewriter& rewriter) const override {
    Value poolInput = poolOp.getInputs()[0];

    auto convOp = poolInput.getDefiningOp<linalg::Conv2DNchwFchwOp>();
    if (!convOp) return failure();

    Value convFilter = convOp.getInputs()[1];
    TypedAttr constAttr;
    if (!matchPattern(convFilter, m_Constant(&constAttr)))
      return rewriter.notifyMatchFailure(poolOp,
                                         "conv filter must be a constant");

    DenseElementsAttr denseAttr = dyn_cast<DenseElementsAttr>(constAttr);
    if (auto denseResourceAttr =
            dyn_cast<DenseResourceElementsAttr>(constAttr)) {
      const auto data = denseResourceAttr.getData();
      denseAttr = DenseElementsAttr::getFromRawBuffer(
          denseResourceAttr.getType(), data);
    }
    if (!denseAttr)
      return rewriter.notifyMatchFailure(poolOp,
                                         "conv filter must be dense elements");

    // Verify static shapes and batch size 1
    auto inputType = cast<RankedTensorType>(convOp.getInputs()[0].getType());
    auto filterType = cast<RankedTensorType>(convFilter.getType());
    auto poolOutputType = cast<RankedTensorType>(poolOp.getResultTypes()[0]);

    if (!inputType.hasStaticShape() || !filterType.hasStaticShape() ||
        !poolOutputType.hasStaticShape())
      return rewriter.notifyMatchFailure(poolOp,
                                         "dynamic shapes not supported");

    if (inputType.getDimSize(0) != 1)
      return rewriter.notifyMatchFailure(poolOp,
                                         "only batch size 1 is supported");

    Type elementType = filterType.getElementType();

    Conv2DSizeParams conv;
    conv.F = filterType.getDimSize(0);
    conv.C = filterType.getDimSize(1);
    conv.kH = filterType.getDimSize(2);
    conv.kW = filterType.getDimSize(3);

    auto poolFilterType =
        cast<RankedTensorType>(poolOp.getInputs()[1].getType());
    if (!poolFilterType.hasStaticShape())
      return rewriter.notifyMatchFailure(poolOp, "dynamic pool filter shape");
    Pool2DSizeParams pool;
    pool.pH = poolFilterType.getDimSize(0);
    pool.pW = poolFilterType.getDimSize(1);

    auto getValues = [](DenseIntElementsAttr attr, int64_t& h, int64_t& w) {
      if (attr) {
        auto values = attr.getValues<int64_t>();
        h = values[0];
        w = values[1];
      } else {
        h = 1;
        w = 1;
      }
    };

    getValues(convOp.getStrides(), conv.strideH, conv.strideW);
    getValues(convOp.getDilations(), conv.dilationH, conv.dilationW);
    getValues(poolOp.getStrides(), pool.strideH, pool.strideW);
    getValues(poolOp.getDilations(), pool.dilationH, pool.dilationW);

    // Check for trailing division/multiplication (average pooling)
    std::optional<APFloat> scaleVal;
    Operation* divOrMulOp = nullptr;
    bool foldDivision = false;

    if (isa<FloatType>(elementType)) {
      auto floatType = cast<FloatType>(elementType);
      if (poolOp->hasOneUse()) {
        Operation* user = *poolOp->getUsers().begin();
        auto scaleInfoOr = matchScalingFactor(user, poolOp.getResult(0),
                                              floatType.getFloatSemantics());
        if (succeeded(scaleInfoOr)) {
          scaleVal = scaleInfoOr->scale;
          divOrMulOp = scaleInfoOr->op;
          foldDivision = true;
        }
      }
    }

    // Fuse filters
    DenseElementsAttr fusedAttr =
        fuseConv2DPoolingFilters(denseAttr, conv, pool, scaleVal);
    if (!fusedAttr) {
      return rewriter.notifyMatchFailure(poolOp, "failed to fuse filters");
    }

    Value newFilter =
        arith::ConstantOp::create(rewriter, poolOp.getLoc(), fusedAttr);

    // Rewrite IR
    auto effStridesAttr = rewriter.getI64TensorAttr(
        {conv.strideH * pool.strideH, conv.strideW * pool.strideW});
    auto effDilationsAttr = rewriter.getI64TensorAttr({1, 1});

    // Apply pooling to the (usually cleartext) conv initializer
    Value pooledInit =
        linalg::PoolingNchwSumOp::create(
            rewriter, poolOp.getLoc(), poolOutputType,
            ValueRange{convOp.getOutputs()[0], poolOp.getInputs()[1]},
            ValueRange{poolOp.getOutputs()[0]}, poolOp.getStrides(),
            poolOp.getDilations())
            .getResult(0);

    Value initForConv = pooledInit;
    if (foldDivision) {
      IRMapping mapping;
      mapping.map(poolOp.getResult(0), pooledInit);
      Operation* clonedOp = rewriter.clone(*divOrMulOp, mapping);
      initForConv = clonedOp->getResult(0);
    }

    Value fusedConv =
        linalg::Conv2DNchwFchwOp::create(
            rewriter, poolOp.getLoc(), poolOutputType,
            ValueRange{convOp.getInputs()[0], newFilter},
            ValueRange{initForConv}, effStridesAttr, effDilationsAttr)
            .getResult(0);

    if (foldDivision) {
      rewriter.replaceOp(divOrMulOp, fusedConv);
    } else {
      rewriter.replaceOp(poolOp, fusedConv);
    }

    return success();
  }
};

static SmallVector<int64_t> getBroadcastDimensions(AffineMap map,
                                                   int64_t numDims) {
  llvm::SmallDenseSet<unsigned> usedDims;
  for (auto expr : map.getResults()) {
    if (auto dimExpr = dyn_cast<AffineDimExpr>(expr)) {
      usedDims.insert(dimExpr.getPosition());
    }
  }
  SmallVector<int64_t> addedDims;
  for (int i = 0; i < numDims; ++i) {
    if (usedDims.find(i) == usedDims.end()) {
      addedDims.push_back(i);
    }
  }
  return addedDims;
}

/// A rewrite pattern that materializes broadcasts for broadcasting operands in
/// linalg.generic ops with parallel iterators.
///
/// This pattern matches linalg.generic ops where all iterator types are
/// parallel, and at least one operand has a broadcasting indexing map (i.e.,
/// the map drops dimensions, mapping a larger iteration space to a smaller
/// operand space). It creates a linalg.broadcast op for each such operand to
/// materialize the broadcast, making the operand match the output shape.
/// This allows subsequent patterns (like LinalgGenericToElementwise) to convert
/// the op to elementwise operations.
struct MaterializeBroadcasts : public OpRewritePattern<linalg::GenericOp> {
 public:
  MaterializeBroadcasts(MLIRContext* context)
      : OpRewritePattern<linalg::GenericOp>(context) {}

  LogicalResult matchAndRewrite(linalg::GenericOp genericOp,
                                PatternRewriter& rewriter) const override {
    // Only handle ops with multiple inputs to avoid infinite loops when
    // materializing broadcasts. Single-input broadcast ops don't need to be
    // converted to elementwise ops.
    if (genericOp.getNumDpsInputs() <= 1) return failure();

    for (auto iteratorType : genericOp.getIteratorTypesArray()) {
      if (iteratorType != utils::IteratorType::parallel) {
        return failure();
      }
    }

    auto indexingMaps = genericOp.getIndexingMapsArray();
    bool madeChanges = false;
    SmallVector<Value> newInputs;
    SmallVector<AffineMap> newMaps;

    int64_t numDims = genericOp.getNumLoops();

    // Only constant results on unit dims can be collapsed away, and
    // linalg.broadcast cannot transpose, so the remaining results must be dims
    // in increasing order. Check this before rewriting any operand: a pattern
    // that fails must leave the IR unchanged.
    for (int64_t i = 0; i < genericOp.getNumDpsInputs(); ++i) {
      if (getBroadcastDimensions(indexingMaps[i], numDims).empty()) continue;
      auto inputType = cast<RankedTensorType>(
          genericOp.getDpsInputOperand(i)->get().getType());
      int64_t prevDim = -1;
      for (auto [j, expr] : llvm::enumerate(indexingMaps[i].getResults())) {
        if (isa<AffineConstantExpr>(expr)) {
          if (inputType.getDimSize(j) != 1) return failure();
          continue;
        }
        auto dimExpr = dyn_cast<AffineDimExpr>(expr);
        if (!dimExpr || dimExpr.getPosition() <= prevDim) return failure();
        prevDim = dimExpr.getPosition();
      }
    }

    for (int64_t i = 0; i < genericOp.getNumDpsInputs(); ++i) {
      OpOperand* operand = genericOp.getDpsInputOperand(i);
      AffineMap map = indexingMaps[i];
      Value value = operand->get();

      if (map.isIdentity()) {
        newInputs.push_back(value);
        newMaps.push_back(map);
        continue;
      }

      // Besides dropped dimensions, torch exports broadcasts of unit
      // dimensions as constant-zero results, e.g. (d0, d1, d2, d3) -> (d0,
      // d1, 0, 0).
      if (!getBroadcastDimensions(map, numDims).empty()) {
        madeChanges = true;
        auto materializedValue = materializeBroadcastForOperand(
            rewriter, genericOp, value, map, numDims);
        if (failed(materializedValue)) {
          return failure();
        }
        newInputs.push_back(*materializedValue);
        newMaps.push_back(rewriter.getMultiDimIdentityMap(numDims));
      } else {
        newInputs.push_back(value);
        newMaps.push_back(map);
      }
    }

    if (!madeChanges) return failure();

    for (int64_t i = 0; i < genericOp.getNumDpsInits(); ++i) {
      newMaps.push_back(indexingMaps[genericOp.getNumDpsInputs() + i]);
    }

    auto newGenericOp = linalg::GenericOp::create(
        rewriter, genericOp.getLoc(), genericOp.getResultTypes(), newInputs,
        genericOp.getDpsInits(), newMaps, genericOp.getIteratorTypesArray());

    rewriter.inlineRegionBefore(genericOp.getRegion(), newGenericOp.getRegion(),
                                newGenericOp.getRegion().begin());
    rewriter.replaceOp(genericOp, newGenericOp.getResults());

    return success();
  }

 private:
  LogicalResult tryCollapseUnitDims(PatternRewriter& rewriter, Location loc,
                                    Value& value, AffineMap& map,
                                    int64_t targetRank) const {
    auto inputType = cast<RankedTensorType>(value.getType());
    if (inputType.getRank() <= targetRank) return success();

    SmallVector<int64_t> dimsToDrop;
    for (unsigned j = 0; j < map.getNumResults(); ++j) {
      auto expr = map.getResult(j);
      if (auto constExpr = dyn_cast<AffineConstantExpr>(expr)) {
        if (inputType.getShape()[j] == 1) {
          dimsToDrop.push_back(j);
        }
      }
    }

    int64_t newRank = inputType.getRank() - dimsToDrop.size();
    if (dimsToDrop.empty() || newRank > targetRank) {
      return failure();
    }

    auto reassociation =
        getReassociationForReshapeAtDim(inputType.getRank(), dimsToDrop);

    SmallVector<int64_t> targetShape;
    for (int64_t k = 0; k < inputType.getRank(); ++k) {
      if (!llvm::is_contained(dimsToDrop, k)) {
        targetShape.push_back(inputType.getShape()[k]);
      }
    }

    auto collapsedType =
        RankedTensorType::get(targetShape, inputType.getElementType());

    auto collapseOp = tensor::CollapseShapeOp::create(
        rewriter, loc, collapsedType, value, reassociation);

    value = collapseOp.getResult();
    map = map.dropResults(dimsToDrop);
    return success();
  }

  FailureOr<Value> materializeBroadcastForOperand(PatternRewriter& rewriter,
                                                  linalg::GenericOp genericOp,
                                                  Value value, AffineMap map,
                                                  int64_t numDims) const {
    SmallVector<int64_t> addedDims = getBroadcastDimensions(map, numDims);
    int64_t targetRank = numDims - addedDims.size();

    if (failed(tryCollapseUnitDims(rewriter, genericOp.getLoc(), value, map,
                                   targetRank))) {
      return failure();
    }

    auto refOutput = genericOp.getDpsInitOperand(0)->get();
    auto refOutputType = cast<RankedTensorType>(refOutput.getType());
    auto inputType = cast<RankedTensorType>(value.getType());

    auto emptyOp = tensor::EmptyOp::create(rewriter, genericOp.getLoc(),
                                           refOutputType.getShape(),
                                           inputType.getElementType());

    auto broadcastOp = linalg::BroadcastOp::create(
        rewriter, genericOp.getLoc(), value, emptyOp.getResult(), addedDims);

    return broadcastOp.getResults()[0];
  }
};

struct DropCfAssertInLinalg : public OpRewritePattern<linalg::GenericOp> {
 public:
  DropCfAssertInLinalg(MLIRContext* context)
      : OpRewritePattern<linalg::GenericOp>(context) {}

  LogicalResult matchAndRewrite(linalg::GenericOp genericOp,
                                PatternRewriter& rewriter) const override {
    bool madeChanges = false;
    auto* body = genericOp.getBody();
    for (auto& op : llvm::make_early_inc_range(body->getOperations())) {
      if (auto assertOp = dyn_cast<cf::AssertOp>(op)) {
        rewriter.eraseOp(assertOp);
        madeChanges = true;
      }
    }
    if (madeChanges) return success();
    return failure();
  }
};

// Rewrites a linalg.conv_1d_ncw_fcw operation with dilation > 1 into an
// equivalent dilation=1 convolution This materializes the filter to insert
// `dilation-1` zeros between the filter entries See
// https://github.com/vdumoulin/conv_arithmetic/blob/af6f818b0bb396c26da79899554682a8a499101d/gif/dilation.gif
// for a visualization of dilation
struct UndilateConv1DNcwFcw
    : public OpRewritePattern<mlir::linalg::Conv1DNcwFcwOp> {
 public:
  UndilateConv1DNcwFcw(MLIRContext* context)
      : OpRewritePattern<mlir::linalg::Conv1DNcwFcwOp>(context) {}

  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(mlir::linalg::Conv1DNcwFcwOp convOp,
                                PatternRewriter& rewriter) const override {
    auto dilations = convOp.getDilations();
    if (!dilations)
      return rewriter.notifyMatchFailure(convOp, "no dilations attribute");
    int64_t d = *dilations.getValues<int64_t>().begin();

    if (d == 1) return rewriter.notifyMatchFailure(convOp, "already undilated");

    Value input = convOp.getInputs()[0];
    Value filter = convOp.getInputs()[1];
    auto filterTy = cast<RankedTensorType>(filter.getType());
    if (!filterTy.hasStaticShape())
      return rewriter.notifyMatchFailure(convOp, "dynamic filter shape");

    // filter is (F, C, KW); dilation acts on KW. New KW' = d*(KW-1) + 1.
    ArrayRef<int64_t> shape = filterTy.getShape();
    int64_t f = shape[0], c = shape[1], kw = shape[2];
    int64_t newKw = d * (kw - 1) + 1;
    Type eltTy = filterTy.getElementType();
    auto newFilterTy = filterTy.clone({f, c, newKw});

    TypedAttr constAttr;
    if (!matchPattern(filter, m_Constant(&constAttr)))
      return rewriter.notifyMatchFailure(convOp, "filter must be a constant");

    auto denseAttr = dyn_cast<DenseElementsAttr>(constAttr);

    // handle denseResource
    if (auto denseResourceAttr =
            dyn_cast<DenseResourceElementsAttr>(constAttr)) {
      const auto data = denseResourceAttr.getData();
      // Limit size to avoid huge constants in IR.
      if (data.size() > 1024 * 1024)
        return rewriter.notifyMatchFailure(convOp,
                                           "filter too large to undilate");
      denseAttr = DenseElementsAttr::getFromRawBuffer(
          denseResourceAttr.getType(), data);
    }
    if (!denseAttr)
      return rewriter.notifyMatchFailure(
          convOp, "filter constant must be a dense elements attribute");

    SmallVector<Attribute> values(f * c * newKw, rewriter.getZeroAttr(eltTy));
    auto inputValues = denseAttr.getValues<Attribute>();
    for (int64_t fi = 0; fi < f; ++fi) {
      for (int64_t ci = 0; ci < c; ++ci) {
        for (int64_t ki = 0; ki < kw; ++ki) {
          int64_t src = fi * (c * kw) + ci * kw + ki;
          int64_t dst = fi * (c * newKw) + ci * newKw + ki * d;
          values[dst] = inputValues[src];
        }
      }
    }
    Value newFilter = arith::ConstantOp::create(
        rewriter, convOp.getLoc(), DenseElementsAttr::get(newFilterTy, values));

    rewriter.replaceOpWithNewOp<linalg::Conv1DNcwFcwOp>(
        convOp, convOp.getResultTypes(), ValueRange{input, newFilter},
        ValueRange{convOp.getDpsInits()[0]}, convOp.getStrides(),
        rewriter.getI64TensorAttr({1}));
    return success();
  }
};

// Rewrites a linalg.conv_2d_nchw_fchw operation with dilation > 1 into an
// equivalent dilation=1 convolution This materializes the filter to insert
// `dilation-1` zeros between the filter entries See
// https://github.com/vdumoulin/conv_arithmetic/blob/af6f818b0bb396c26da79899554682a8a499101d/gif/dilation.gif
// for a visualization of dilation
struct UndilateConv2DNchwFchw
    : public OpRewritePattern<mlir::linalg::Conv2DNchwFchwOp> {
 public:
  UndilateConv2DNchwFchw(MLIRContext* context)
      : OpRewritePattern<mlir::linalg::Conv2DNchwFchwOp>(context) {}

  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(mlir::linalg::Conv2DNchwFchwOp convOp,
                                PatternRewriter& rewriter) const override {
    auto dilations = convOp.getDilations();
    if (!dilations)
      return rewriter.notifyMatchFailure(convOp, "no dilations attribute");
    SmallVector<int64_t> dilationValues =
        llvm::to_vector(dilations.getValues<int64_t>());

    int64_t dh = dilationValues[0];
    int64_t dw =
        (dilationValues.size() > 1) ? dilationValues[1] : dilationValues[0];

    if (dh == 1 && dw == 1)
      return rewriter.notifyMatchFailure(convOp, "already undilated");

    Value input = convOp.getInputs()[0];
    Value filter = convOp.getInputs()[1];
    auto filterTy = cast<RankedTensorType>(filter.getType());
    if (!filterTy.hasStaticShape())
      return rewriter.notifyMatchFailure(convOp, "dynamic filter shape");

    // filter is (F, C, KH, KW); dilation acts on (KH, KW).
    // New KH' = dh*(KH-1) + 1 and KW' = dw*(KW-1) + 1.
    ArrayRef<int64_t> shape = filterTy.getShape();
    int64_t f = shape[0], c = shape[1], kh = shape[2], kw = shape[3];
    int64_t newKh = dh * (kh - 1) + 1;
    int64_t newKw = dw * (kw - 1) + 1;
    Type eltTy = filterTy.getElementType();
    auto newFilterTy = filterTy.clone({f, c, newKh, newKw});

    TypedAttr constAttr;
    if (!matchPattern(filter, m_Constant(&constAttr)))
      return rewriter.notifyMatchFailure(convOp, "filter must be a constant");

    auto denseAttr = dyn_cast<DenseElementsAttr>(constAttr);

    // handle denseResource
    if (auto denseResourceAttr =
            dyn_cast<DenseResourceElementsAttr>(constAttr)) {
      const auto data = denseResourceAttr.getData();
      // Limit size to avoid huge constants in IR.
      if (data.size() > 1024 * 1024)
        return rewriter.notifyMatchFailure(convOp,
                                           "filter too large to undilate");
      denseAttr = DenseElementsAttr::getFromRawBuffer(
          denseResourceAttr.getType(), data);
    }
    if (!denseAttr)
      return rewriter.notifyMatchFailure(
          convOp, "filter constant must be a dense elements attribute");

    SmallVector<Attribute> values(f * c * newKh * newKw,
                                  rewriter.getZeroAttr(eltTy));
    auto inputValues = denseAttr.getValues<Attribute>();
    for (int64_t fi = 0; fi < f; ++fi) {
      for (int64_t ci = 0; ci < c; ++ci) {
        for (int64_t khi = 0; khi < kh; ++khi) {
          for (int64_t kwi = 0; kwi < kw; ++kwi) {
            int64_t src = ((fi * c + ci) * kh + khi) * kw + kwi;
            int64_t dst = ((fi * c + ci) * newKh + khi * dh) * newKw + kwi * dw;
            values[dst] = inputValues[src];
          }
        }
      }
    }
    Value newFilter = arith::ConstantOp::create(
        rewriter, convOp.getLoc(), DenseElementsAttr::get(newFilterTy, values));

    rewriter.replaceOpWithNewOp<linalg::Conv2DNchwFchwOp>(
        convOp, convOp.getResultTypes(), ValueRange{input, newFilter},
        ValueRange{convOp.getDpsInits()[0]}, convOp.getStrides(),
        rewriter.getI64TensorAttr({1, 1}));
    return success();
  }
};

// Returns true if each window of an NCW max pool reads at least one element of
// the pad source. The pad must be static, and must not pad the batch or the
// channel dimension: a padded batch or channel holds only padding.
static bool everyPoolWindowReadsSource(linalg::PoolingNcwMaxOp poolOp,
                                       tensor::PadOp padOp) {
  ArrayRef<int64_t> low = padOp.getStaticLow();
  ArrayRef<int64_t> high = padOp.getStaticHigh();
  for (int64_t dim : {0, 1})
    if (low[dim] != 0 || high[dim] != 0) return false;

  auto windowType = dyn_cast<RankedTensorType>(poolOp.getInputs()[1].getType());
  auto outputType =
      dyn_cast<RankedTensorType>(poolOp.getOutputs()[0].getType());
  if (!windowType || !windowType.hasStaticShape() || !outputType ||
      !outputType.hasStaticShape())
    return false;
  int64_t window = windowType.getDimSize(0);
  int64_t outputLength = outputType.getDimSize(2);
  int64_t stride = poolOp.getStrides().getValues<int64_t>()[0];
  int64_t dilation = poolOp.getDilations().getValues<int64_t>()[0];
  int64_t sourceBegin = low[2];
  int64_t sourceEnd = sourceBegin + padOp.getSourceType().getDimSize(2);

  for (int64_t o = 0; o < outputLength; ++o) {
    bool readsSource = false;
    for (int64_t j = 0; j < window && !readsSource; ++j) {
      int64_t position = o * stride + j * dilation;
      readsSource = position >= sourceBegin && position < sourceEnd;
    }
    if (!readsSource) return false;
  }
  return true;
}

// The NCHW version of everyPoolWindowReadsSource. A 2-D window reads the source
// when one of its rows and one of its columns do, so each spatial dimension
// can be checked alone.
static bool everyPoolWindowReadsSource(linalg::PoolingNchwMaxOp poolOp,
                                       tensor::PadOp padOp) {
  ArrayRef<int64_t> low = padOp.getStaticLow();
  ArrayRef<int64_t> high = padOp.getStaticHigh();
  for (int64_t dim : {0, 1})
    if (low[dim] != 0 || high[dim] != 0) return false;

  auto windowType = dyn_cast<RankedTensorType>(poolOp.getInputs()[1].getType());
  auto outputType =
      dyn_cast<RankedTensorType>(poolOp.getOutputs()[0].getType());
  if (!windowType || !windowType.hasStaticShape() || !outputType ||
      !outputType.hasStaticShape())
    return false;
  auto strides = poolOp.getStrides().getValues<int64_t>();
  auto dilations = poolOp.getDilations().getValues<int64_t>();
  for (int64_t spatial : {0, 1}) {
    int64_t dim = spatial + 2;
    int64_t sourceBegin = low[dim];
    int64_t sourceEnd = sourceBegin + padOp.getSourceType().getDimSize(dim);
    if (!everyMaxPoolWindowReadsRange(
            outputType.getDimSize(dim), windowType.getDimSize(spatial),
            strides[spatial], dilations[spatial], sourceBegin, sourceEnd))
      return false;
  }
  return true;
}

// Replaces the -inf padding of a max pool by the lower bound of its domain.
//
// torch-mlir lowers a ceil-mode (or padded) max pool to a pool over a
// tensor.pad whose padding value is -inf. PyTorch makes sure that each window
// holds at least one real element; the pattern checks it, because a window of
// only padding has the maximum -inf, which no finite padding gives. No real
// element is less than `domain_lower`, so padding with
// `domain_lower` gives the same maxima. An FHE max pool cannot compare against
// -inf, and Cyclops' MaxPool accepts only values in [-value_bound,
// value_bound], which `domain_lower` satisfies.
//
// Layout propagation supports only zero padding. Thus a negative lower bound
// becomes a zero pad plus a constant that holds the lower bound in the padded
// positions. The plaintext addition consumes no level. With a lower bound of
// zero or more, the zero pad alone is correct, because zero is less than or
// equal to each real element.
//
// The same holds for a 2-D pool (linalg.pooling_nchw_max), but the pattern
// keeps a -inf pad of the same amount on each side of the images
// (getFoldedMaxPool2dPad): kernel.max_pool_2d takes it as its own padding, and
// Cyclops pads with -value_bound. Then the layout holds only the images.
template <typename PoolOp>
struct ReplaceMaxPoolNegativeInfinityPad : public OpRewritePattern<PoolOp> {
 public:
  using OpRewritePattern<PoolOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(PoolOp poolOp,
                                PatternRewriter& rewriter) const override {
    auto lowerAttr = poolOp->template getAttrOfType<FloatAttr>("domain_lower");
    if (!lowerAttr)
      return rewriter.notifyMatchFailure(poolOp, "no float domain_lower");
    if (!isNegativeInfinityTensor(poolOp.getOutputs()[0]))
      return rewriter.notifyMatchFailure(poolOp, "init is not -inf");

    auto padOp = poolOp.getInputs()[0].template getDefiningOp<tensor::PadOp>();
    if (!padOp || !isNegativeInfinity(padOp.getConstantPaddingValue()))
      return rewriter.notifyMatchFailure(poolOp, "input is not a -inf pad");
    RankedTensorType paddedType = padOp.getResultType();
    RankedTensorType sourceType = padOp.getSourceType();
    if (!paddedType.hasStaticShape() || !sourceType.hasStaticShape() ||
        !padOp.getLow().empty() || !padOp.getHigh().empty())
      return rewriter.notifyMatchFailure(poolOp, "padding is not static");
    if (!everyPoolWindowReadsSource(poolOp, padOp))
      return rewriter.notifyMatchFailure(
          poolOp, "a window reads only padding, so its maximum is -inf");
    if constexpr (std::is_same_v<PoolOp, linalg::PoolingNchwMaxOp>) {
      if (getFoldedMaxPool2dPad(poolOp) == padOp)
        return rewriter.notifyMatchFailure(
            poolOp, "kernel.max_pool_2d takes the pad as its own padding");
    }

    Location loc = padOp.getLoc();
    auto elementType = cast<FloatType>(paddedType.getElementType());
    Value zero = arith::ConstantOp::create(
        rewriter, loc, rewriter.getFloatAttr(elementType, 0.0));
    Value padded =
        tensor::PadOp::create(rewriter, loc, paddedType, padOp.getSource(),
                              padOp.getMixedLowPad(), padOp.getMixedHighPad(),
                              zero, padOp.getNofold())
            .getResult();

    double lower = lowerAttr.getValueAsDouble();
    if (lower < 0.0) {
      // Round down, so that the padding never exceeds a real element.
      APFloat lowerValue(lower);
      bool losesInfo;
      lowerValue.convert(elementType.getFloatSemantics(),
                         APFloat::rmTowardNegative, &losesInfo);
      APFloat zeroValue = APFloat::getZero(elementType.getFloatSemantics());

      ArrayRef<int64_t> low = padOp.getStaticLow();
      ArrayRef<int64_t> shape = paddedType.getShape();
      SmallVector<APFloat> values(paddedType.getNumElements(), zeroValue);
      SmallVector<int64_t> index(shape.size(), 0);
      for (APFloat& value : values) {
        bool isPadding = false;
        for (auto [dim, position] : llvm::enumerate(index)) {
          if (position < low[dim] ||
              position >= low[dim] + sourceType.getDimSize(dim))
            isPadding = true;
        }
        if (isPadding) value = lowerValue;
        // Advance the row-major index.
        for (int64_t dim = shape.size() - 1; dim >= 0; --dim) {
          if (++index[dim] < shape[dim]) break;
          index[dim] = 0;
        }
      }
      Value padding = arith::ConstantOp::create(
          rewriter, loc, DenseElementsAttr::get(paddedType, values));
      padded = arith::AddFOp::create(rewriter, loc, padded, padding);
    }

    rewriter.modifyOpInPlace(poolOp,
                             [&] { poolOp.getInputsMutable()[0].set(padded); });
    return success();
  }
};

// Drops the input elements of a max pool that no window reads.
//
// A floor-mode pool over L elements reads only the first
// (Lout - 1) * stride + dilation * (k - 1) + 1 of them. Slicing the rest off
// lets every channel start at a multiple of the stride in a flat layout, so
// that one Cyclops MaxPool call can pool all channels without a window that
// crosses into the next channel.
struct TrimMaxPoolTail : public OpRewritePattern<linalg::PoolingNcwMaxOp> {
 public:
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::PoolingNcwMaxOp poolOp,
                                PatternRewriter& rewriter) const override {
    Value input = poolOp.getInputs()[0];
    auto inputType = dyn_cast<RankedTensorType>(input.getType());
    auto windowType =
        dyn_cast<RankedTensorType>(poolOp.getInputs()[1].getType());
    auto outputType =
        dyn_cast<RankedTensorType>(poolOp.getOutputs()[0].getType());
    if (!inputType || !windowType || !outputType ||
        !inputType.hasStaticShape() || !windowType.hasStaticShape() ||
        !outputType.hasStaticShape())
      return rewriter.notifyMatchFailure(poolOp, "shapes are not static");

    int64_t stride = poolOp.getStrides().getValues<int64_t>()[0];
    int64_t dilation = poolOp.getDilations().getValues<int64_t>()[0];
    int64_t span = dilation * (windowType.getDimSize(0) - 1) + 1;
    int64_t readLength = (outputType.getDimSize(2) - 1) * stride + span;
    int64_t length = inputType.getDimSize(2);
    if (readLength >= length)
      return rewriter.notifyMatchFailure(poolOp, "every element is read");

    SmallVector<OpFoldResult> offsets(3, rewriter.getIndexAttr(0));
    SmallVector<OpFoldResult> sizes = {
        rewriter.getIndexAttr(inputType.getDimSize(0)),
        rewriter.getIndexAttr(inputType.getDimSize(1)),
        rewriter.getIndexAttr(readLength)};
    SmallVector<OpFoldResult> strides(3, rewriter.getIndexAttr(1));
    Value trimmed = tensor::ExtractSliceOp::create(
        rewriter, poolOp.getLoc(), input, offsets, sizes, strides);
    rewriter.modifyOpInPlace(
        poolOp, [&] { poolOp.getInputsMutable()[0].set(trimmed); });
    return success();
  }
};

// Rewrites a linalg.depthwise_conv_2d_nchw_chw with a constant (C, KH, KW)
// filter K into a linalg.conv_2d_nchw_fchw with the block-diagonal (C, C, KH,
// KW) filter F[f, c] = (f == c) ? K[c] : 0. The conv sums over c, and only
// c == f contributes, so this computes the same result. The new filter is a
// dense resource so that assign_layout folds it regardless of its size. A
// dilation (dh, dw) is applied here by spreading the taps of each block to
// (i * dh, j * dw), and the new conv has dilation 1.
struct DepthwiseConvToConv2DNchwFchw
    : public OpRewritePattern<linalg::DepthwiseConv2DNchwChwOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::DepthwiseConv2DNchwChwOp convOp,
                                PatternRewriter& rewriter) const override {
    Value filter = convOp.getInputs()[1];
    auto filterTy = cast<RankedTensorType>(filter.getType());
    if (!filterTy.hasStaticShape())
      return rewriter.notifyMatchFailure(convOp, "dynamic filter shape");
    Type eltTy = filterTy.getElementType();
    if (!eltTy.isIntOrFloat() || eltTy.getIntOrFloatBitWidth() < 8 ||
        !llvm::isPowerOf2_64(eltTy.getIntOrFloatBitWidth()))
      return rewriter.notifyMatchFailure(convOp, "unsupported element type");

    // torch-mlir collapses its (C, 1, KH, KW) filter to (C, KH, KW). A
    // collapse_shape keeps the row-major element order, so read its source.
    if (auto collapseOp = filter.getDefiningOp<tensor::CollapseShapeOp>())
      filter = collapseOp.getSrc();

    TypedAttr constAttr;
    if (!matchPattern(filter, m_Constant(&constAttr)))
      return rewriter.notifyMatchFailure(convOp, "filter must be a constant");

    ArrayRef<char> raw;
    bool isSplat = false;
    if (auto denseAttr = dyn_cast<DenseElementsAttr>(constAttr)) {
      raw = denseAttr.getRawData();
      isSplat = denseAttr.isSplat();
    } else if (auto resourceAttr =
                   dyn_cast<DenseResourceElementsAttr>(constAttr)) {
      raw = resourceAttr.getData();
    } else {
      return rewriter.notifyMatchFailure(convOp, "unsupported filter constant");
    }

    ArrayRef<int64_t> shape = filterTy.getShape();
    int64_t c = shape[0], kh = shape[1], kw = shape[2];
    int64_t eltBytes = eltTy.getIntOrFloatBitWidth() / 8;
    int64_t blockBytes = kh * kw * eltBytes;
    int64_t expectedBytes = isSplat ? eltBytes : c * blockBytes;
    if (static_cast<int64_t>(raw.size()) != expectedBytes)
      return rewriter.notifyMatchFailure(convOp, "unexpected filter data size");

    SmallVector<int64_t> dilations =
        llvm::to_vector(convOp.getDilations().getValues<int64_t>());
    int64_t dh = dilations[0];
    int64_t dw = dilations.size() > 1 ? dilations[1] : dilations[0];
    int64_t newKh = dh * (kh - 1) + 1, newKw = dw * (kw - 1) + 1;
    int64_t newBlockBytes = newKh * newKw * eltBytes;

    SmallVector<char> data(c * c * newBlockBytes, 0);
    for (int64_t ci = 0; ci < c; ++ci) {
      char* dst = data.data() + (ci * c + ci) * newBlockBytes;
      for (int64_t i = 0; i < kh; ++i) {
        for (int64_t j = 0; j < kw; ++j) {
          const char* src =
              isSplat ? raw.data()
                      : raw.data() + ci * blockBytes + (i * kw + j) * eltBytes;
          std::memcpy(dst + (i * dh * newKw + j * dw) * eltBytes, src,
                      eltBytes);
        }
      }
    }

    auto newFilterTy = RankedTensorType::get({c, c, newKh, newKw}, eltTy);
    auto newFilterAttr = DenseResourceElementsAttr::get(
        newFilterTy, "depthwise_filter",
        HeapAsmResourceBlob::allocateAndCopyWithAlign(data, eltBytes));
    Value newFilter =
        arith::ConstantOp::create(rewriter, convOp.getLoc(), newFilterAttr);

    rewriter.replaceOpWithNewOp<linalg::Conv2DNchwFchwOp>(
        convOp, convOp.getResultTypes(),
        ValueRange{convOp.getInputs()[0], newFilter},
        ValueRange{convOp.getDpsInits()[0]}, convOp.getStrides(),
        rewriter.getI64TensorAttr({1, 1}));
    return success();
  }
};

// Torch exports constants as dense resources, which the arith and math folders
// do not read. Inline them so that e.g. a BatchNorm's rsqrt(var + eps) folds.
// Operands of contractions, convolutions and transposes stay resources:
// assign_layout folds resources of any size into packed constants but packs
// large dense constants on the client.
static void inlineResourceConstants(Operation* root) {
  root->walk([](arith::ConstantOp op) {
    auto resourceAttr = dyn_cast<DenseResourceElementsAttr>(op.getValue());
    if (!resourceAttr) return;
    if (llvm::any_of(op->getUsers(), [](Operation* user) {
          if (isa<linalg::TransposeOp>(user)) return true;
          auto linalgOp = dyn_cast<linalg::LinalgOp>(user);
          return linalgOp && (linalg::isaContractionOpInterface(linalgOp) ||
                              linalg::isaConvolutionOpInterface(linalgOp));
        }))
      return;
    ShapedType type = resourceAttr.getType();
    if (!type.hasStaticShape() || !type.getElementType().isIntOrFloat()) return;
    ArrayRef<char> data = resourceAttr.getData();
    if (data.empty()) return;
    op.setValueAttr(DenseElementsAttr::getFromRawBuffer(type, data));
  });
}

// arith.truncf only folds when the truncation is exact, so the f64 epsilon of a
// BatchNorm (e.g. 1e-5) stays a runtime truncf and blocks folding
// rsqrt(var + eps). Fold it with round-to-nearest-even.
struct FoldConstantTruncF : public OpRewritePattern<arith::TruncFOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::TruncFOp op,
                                PatternRewriter& rewriter) const override {
    DenseFPElementsAttr input;
    if (!matchPattern(op.getIn(), m_Constant(&input))) return failure();
    auto resultType = dyn_cast<RankedTensorType>(op.getType());
    if (!resultType) return failure();
    const llvm::fltSemantics& semantics =
        cast<FloatType>(resultType.getElementType()).getFloatSemantics();
    auto truncated =
        input.mapValues(resultType.getElementType(), [&](const APFloat& value) {
          APFloat result = value;
          bool losesInfo;
          result.convert(semantics, APFloat::rmNearestTiesToEven, &losesInfo);
          return result.bitcastToAPInt();
        });
    rewriter.replaceOpWithNewOp<arith::ConstantOp>(op, resultType, truncated);
    return success();
  }
};

// x / c = x * (1 / c) for a constant c (a scalar, splat or dense constant),
// including in a linalg.generic body with c defined outside. CKKS has no
// ciphertext division. The reciprocal is exact when c is a power of two.
struct DivFByConstantToMulF : public OpRewritePattern<arith::DivFOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::DivFOp op,
                                PatternRewriter& rewriter) const override {
    Attribute divisor;
    if (!matchPattern(op.getRhs(), m_Constant(&divisor)))
      return rewriter.notifyMatchFailure(op, "divisor is not a constant");

    bool invertible = true;
    auto reciprocal = [&](const APFloat& value) {
      APFloat result = APFloat::getOne(value.getSemantics());
      if (result.divide(value, APFloat::rmNearestTiesToEven) &
          (APFloat::opDivByZero | APFloat::opOverflow | APFloat::opInvalidOp))
        invertible = false;
      return result;
    };

    TypedAttr inverse;
    if (auto floatAttr = dyn_cast<FloatAttr>(divisor)) {
      inverse =
          FloatAttr::get(floatAttr.getType(), reciprocal(floatAttr.getValue()));
    } else if (auto dense = dyn_cast<DenseFPElementsAttr>(divisor)) {
      inverse = cast<TypedAttr>(
          dense.mapValues(dense.getElementType(), [&](const APFloat& value) {
            return reciprocal(value).bitcastToAPInt();
          }));
    } else {
      return rewriter.notifyMatchFailure(op, "unsupported constant divisor");
    }
    if (!invertible)
      return rewriter.notifyMatchFailure(op, "divisor has no reciprocal");

    auto inverseOp = arith::ConstantOp::create(rewriter, op.getLoc(), inverse);
    auto mulOp = arith::MulFOp::create(rewriter, op.getLoc(), op.getLhs(),
                                       inverseOp, op.getFastmathAttr());
    // Copy the attributes before the replacement erases op.
    mulOp->setDiscardableAttrs(op->getDiscardableAttrDictionary());
    rewriter.replaceOp(op, mulOp);
    return success();
  }
};

struct LinalgCanonicalizations
    : public impl::LinalgCanonicalizationsBase<LinalgCanonicalizations> {
  void runOnOperation() override {
    MLIRContext* context = &getContext();
    auto* module = getOperation();

    inlineResourceConstants(module);

    RewritePatternSet patterns(context);
    patterns.add<
        BroadcastToExpandShape, DepthwiseConvToConv2DNchwFchw,
        DropCfAssertInLinalg, FoldBroadcastExtractSlice, FoldConstantBroadcast,
        FoldConstantFill, FoldConstantLinalgTranspose, FoldConstantTruncF,
        FuseConv2DPooling, LinalgGenericToElementwise, LinalgMapToElementwise,
        MaterializeBroadcasts,
        ReplaceMaxPoolNegativeInfinityPad<linalg::PoolingNcwMaxOp>,
        ReplaceMaxPoolNegativeInfinityPad<linalg::PoolingNchwMaxOp>,
        RewriteAvgPoolAsConv1D, RewriteAvgPoolAsConv2D, RewriteVecmatAsMatvec,
        TrimMaxPoolTail, UndilateConv1DNcwFcw, UndilateConv2DNchwFchw>(context);
    patterns.add<DivFByConstantToMulF>(context);

    mlir::linalg::populateDecomposeProjectedPermutationPatterns(patterns);

    // TODO (#1221): Investigate whether folding (default: on) can be skipped
    // here.
    if (failed(applyPatternsGreedily(module, std::move(patterns)))) {
      return signalPassFailure();
    }
  }
};

}  // namespace heir
}  // namespace mlir
