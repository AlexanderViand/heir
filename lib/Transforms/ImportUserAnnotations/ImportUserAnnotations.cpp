#include "lib/Transforms/ImportUserAnnotations/ImportUserAnnotations.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <optional>
#include <utility>

#include "llvm/include/llvm/ADT/DenseMap.h"              // from @llvm-project
#include "llvm/include/llvm/ADT/STLExtras.h"             // from @llvm-project
#include "llvm/include/llvm/ADT/STLFunctionalExtras.h"   // from @llvm-project
#include "llvm/include/llvm/ADT/SmallPtrSet.h"           // from @llvm-project
#include "mlir/include/mlir/Dialect/Arith/IR/Arith.h"    // from @llvm-project
#include "mlir/include/mlir/Dialect/Func/IR/FuncOps.h"   // from @llvm-project
#include "mlir/include/mlir/Dialect/Linalg/IR/Linalg.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Math/IR/Math.h"      // from @llvm-project
#include "mlir/include/mlir/Dialect/Tensor/IR/Tensor.h"  // from @llvm-project
#include "mlir/include/mlir/IR/Attributes.h"             // from @llvm-project
#include "mlir/include/mlir/IR/Builders.h"               // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinAttributes.h"      // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypes.h"           // from @llvm-project
#include "mlir/include/mlir/IR/Diagnostics.h"            // from @llvm-project
#include "mlir/include/mlir/IR/Matchers.h"               // from @llvm-project
#include "mlir/include/mlir/IR/Value.h"                  // from @llvm-project
#include "mlir/include/mlir/IR/Visitors.h"               // from @llvm-project

namespace mlir {
namespace heir {

#define GEN_PASS_DEF_IMPORTUSERANNOTATIONS
#include "lib/Transforms/ImportUserAnnotations/ImportUserAnnotations.h.inc"

namespace {

constexpr StringRef kUserAttr = "mlir.user";
constexpr StringRef kDomainLower = "domain_lower";
constexpr StringRef kDomainUpper = "domain_upper";

struct Range {
  double lower;
  double upper;
};

// The value of a bound, if it is a number.
std::optional<double> boundOf(Attribute bound) {
  if (auto value = dyn_cast<FloatAttr>(bound)) return value.getValueAsDouble();
  if (auto value = dyn_cast<IntegerAttr>(bound))
    return value.getValue().roundToDouble(!value.getType().isUnsignedInteger());
  return std::nullopt;
}

// The range an annotation gives, if it gives one. An annotation with only one
// bound, or with a bound that is not a number, is an error. `emitError`
// starts the error message with the annotation it is about.
FailureOr<std::optional<Range>> rangeOf(
    DictionaryAttr annotation,
    llvm::function_ref<InFlightDiagnostic()> emitError) {
  Attribute lower = annotation.get(kDomainLower);
  Attribute upper = annotation.get(kDomainUpper);
  if (!lower && !upper) return std::optional<Range>();
  if (!lower || !upper) {
    emitError() << " to have both " << kDomainLower << " and " << kDomainUpper;
    return failure();
  }
  std::optional<double> lowerValue = boundOf(lower);
  std::optional<double> upperValue = boundOf(upper);
  if (!lowerValue || !upperValue) {
    emitError() << " to have a number as " << kDomainLower << " and as "
                << kDomainUpper;
    return failure();
  }
  return std::optional<Range>(Range{*lowerValue, *upperValue});
}

// Whether a function is an activation that InlineActivations inlines. That
// pass copies the attributes of a call to the operations of the activation.
bool isActivation(StringRef name) {
  if (name == "relu") return true;
  return name.consume_front("relu_") && !name.empty() &&
         llvm::all_of(name, ::isdigit);
}

// The value of all elements of a constant, if they have the same value.
// torch-mlir exports tensor literals as resources.
std::optional<double> uniformValueOf(Attribute constant) {
  if (auto value = dyn_cast<FloatAttr>(constant))
    return value.getValueAsDouble();
  if (auto resource = dyn_cast<DenseResourceElementsAttr>(constant)) {
    ShapedType type = resource.getType();
    ArrayRef<char> data = resource.getData();
    if (data.empty() || !type.hasStaticShape() ||
        !DenseElementsAttr::isValidRawBuffer(type, data))
      return std::nullopt;
    constant = DenseElementsAttr::getFromRawBuffer(type, data);
  }
  auto elements = dyn_cast<DenseFPElementsAttr>(constant);
  if (!elements || elements.getNumElements() == 0) return std::nullopt;
  APFloat first = *elements.value_begin<APFloat>();
  if (!elements.isSplat() &&
      !llvm::all_of(elements.getValues<APFloat>(), [&](const APFloat& value) {
        return value.bitwiseIsEqual(first);
      }))
    return std::nullopt;
  return first.convertToDouble();
}

// The constant that a scalar of a linalg operation's body is: a constant, or
// the element of a constant input.
Attribute constantAttrOf(linalg::LinalgOp op, Value scalar) {
  Attribute constant;
  if (auto arg = dyn_cast<BlockArgument>(scalar)) {
    if (arg.getOwner() != op.getBlock() ||
        arg.getArgNumber() >= op.getNumDpsInputs())
      return {};
    scalar = op.getDpsInputOperand(arg.getArgNumber())->get();
  }
  if (!matchPattern(scalar, m_Constant(&constant))) return {};
  return constant;
}

// The value a scalar of a linalg operation's body has in every iteration, if
// it is a constant: a constant outside the body, or the element of a
// constant input whose elements all have the same value.
std::optional<double> constantOf(linalg::LinalgOp op, Value scalar) {
  Attribute constant = constantAttrOf(op, scalar);
  if (!constant) return std::nullopt;
  return uniformValueOf(constant);
}

// A maximum or minimum of two scalars. torch-mlir exports one as a comparison
// of the two and a select between them.
struct MaxOrMin {
  bool isMax;
  Value lhs;
  Value rhs;
};

std::optional<MaxOrMin> matchMaxOrMin(Operation* op) {
  if (isa<arith::MaximumFOp, arith::MaxNumFOp>(op))
    return MaxOrMin{true, op->getOperand(0), op->getOperand(1)};
  if (isa<arith::MinimumFOp, arith::MinNumFOp>(op))
    return MaxOrMin{false, op->getOperand(0), op->getOperand(1)};

  auto select = dyn_cast<arith::SelectOp>(op);
  if (!select) return std::nullopt;
  auto cmp = select.getCondition().getDefiningOp<arith::CmpFOp>();
  if (!cmp) return std::nullopt;
  bool keepsLhsIfGreater;
  switch (cmp.getPredicate()) {
    case arith::CmpFPredicate::UGT:
    case arith::CmpFPredicate::UGE:
    case arith::CmpFPredicate::OGT:
    case arith::CmpFPredicate::OGE:
      keepsLhsIfGreater = true;
      break;
    case arith::CmpFPredicate::ULT:
    case arith::CmpFPredicate::ULE:
    case arith::CmpFPredicate::OLT:
    case arith::CmpFPredicate::OLE:
      keepsLhsIfGreater = false;
      break;
    default:
      return std::nullopt;
  }
  if (select.getTrueValue() == cmp.getLhs() &&
      select.getFalseValue() == cmp.getRhs())
    return MaxOrMin{keepsLhsIfGreater, cmp.getLhs(), cmp.getRhs()};
  if (select.getTrueValue() == cmp.getRhs() &&
      select.getFalseValue() == cmp.getLhs())
    return MaxOrMin{!keepsLhsIfGreater, cmp.getLhs(), cmp.getRhs()};
  return std::nullopt;
}

// The range of a scalar of a linalg operation's body: the range of an input,
// or the clamped range of a chain of maximums and minimums of such a scalar
// and constants. torch-mlir exports a clamp such as ReLU6 or hardtanh as two
// of these, in one generic or in two.
std::optional<Range> rangeInBody(linalg::LinalgOp linalgOp, Value scalar,
                                 const llvm::DenseMap<Value, Range>& ranges) {
  if (auto arg = dyn_cast<BlockArgument>(scalar)) {
    if (arg.getOwner() != linalgOp.getBlock() ||
        arg.getArgNumber() >= linalgOp.getNumDpsInputs())
      return std::nullopt;
    auto it =
        ranges.find(linalgOp.getDpsInputOperand(arg.getArgNumber())->get());
    if (it == ranges.end()) return std::nullopt;
    return it->second;
  }
  Operation* op = scalar.getDefiningOp();
  if (!op || op->getBlock() != linalgOp.getBlock()) return std::nullopt;
  // A conversion between float types keeps the value.
  if (isa<arith::ExtFOp, arith::TruncFOp>(op))
    return rangeInBody(linalgOp, op->getOperand(0), ranges);
  std::optional<MaxOrMin> clamp = matchMaxOrMin(op);
  if (!clamp) return std::nullopt;

  // One side is a constant and the other a scalar with a known range.
  for (auto [variable, bound] :
       {std::pair<Value, Value>{clamp->lhs, clamp->rhs},
        std::pair<Value, Value>{clamp->rhs, clamp->lhs}}) {
    std::optional<double> constant = constantOf(linalgOp, bound);
    if (!constant) continue;
    std::optional<Range> range = rangeInBody(linalgOp, variable, ranges);
    if (!range) continue;
    if (clamp->isMax) {
      range->lower = std::max(range->lower, *constant);
      range->upper = std::max(range->upper, *constant);
    } else {
      range->lower = std::min(range->lower, *constant);
      range->upper = std::min(range->upper, *constant);
    }
    return range;
  }
  return std::nullopt;
}

// The range of the result of a generic that computes an elementwise clamp of
// an input with a known range.
std::optional<Range> clampedRange(linalg::GenericOp generic,
                                  const llvm::DenseMap<Value, Range>& ranges) {
  if (generic.getNumDpsInits() != 1 || generic.getNumReductionLoops() != 0)
    return std::nullopt;
  std::optional<Range> range = rangeInBody(
      generic, generic.getBody()->getTerminator()->getOperand(0), ranges);
  // A range of one point is no domain to approximate a function on.
  if (!range || range->lower >= range->upper) return std::nullopt;
  return range;
}

// The range of the result of a pad of a tensor with a known range.
std::optional<Range> paddedRange(tensor::PadOp pad,
                                 const llvm::DenseMap<Value, Range>& ranges) {
  auto it = ranges.find(pad.getSource());
  if (it == ranges.end()) return std::nullopt;
  Value padding = pad.getConstantPaddingValue();
  FloatAttr paddingAttr;
  if (!padding || !matchPattern(padding, m_Constant(&paddingAttr)))
    return std::nullopt;
  double value = paddingAttr.getValueAsDouble();
  // torch-mlir pads the input of a padded or ceil-mode max pool with -inf.
  // ReplaceMaxPoolNegativeInfinityPad replaces that padding by the lower
  // bound of the pool's domain, which therefore must be the range of the
  // real elements.
  if (std::isinf(value) && value < 0) return it->second;
  if (!std::isfinite(value)) return std::nullopt;
  return Range{std::min(it->second.lower, value),
               std::max(it->second.upper, value)};
}

// The range of the single result of an operation, as it follows from the
// ranges of its operands.
std::optional<Range> derivedRange(Operation* op,
                                  const llvm::DenseMap<Value, Range>& ranges) {
  if (auto generic = dyn_cast<linalg::GenericOp>(op))
    return clampedRange(generic, ranges);
  if (auto pad = dyn_cast<tensor::PadOp>(op)) return paddedRange(pad, ranges);
  // These operations only move elements of their first operand, or a subset
  // of them.
  if (isa<tensor::CastOp, tensor::CollapseShapeOp, tensor::ExpandShapeOp,
          tensor::ExtractSliceOp, tensor::ReshapeOp, linalg::BroadcastOp,
          linalg::TransposeOp>(op)) {
    auto it = ranges.find(op->getOperand(0));
    if (it == ranges.end()) return std::nullopt;
    return it->second;
  }
  return std::nullopt;
}

// A sigmoid as torch-mlir exports it: 1 / (1 + exp(-x)).
// ActivationCanonicalizations replaces the division by math_ext.sigmoid(x),
// which reads x and not the value the exponential reads.
struct Sigmoid {
  Value input;
  Operation* exp;
};

std::optional<Sigmoid> matchSigmoid(Operation* op) {
  auto div = dyn_cast<arith::DivFOp>(op);
  if (!div || !matchPattern(div.getLhs(), m_OneFloat())) return std::nullopt;
  auto add = div.getRhs().getDefiningOp<arith::AddFOp>();
  if (!add || !matchPattern(add.getRhs(), m_OneFloat())) return std::nullopt;
  auto exp = add.getLhs().getDefiningOp<math::ExpOp>();
  // An exponential with another use stays in the body after the rewrite.
  if (!exp || !exp->hasOneUse()) return std::nullopt;
  auto neg = exp.getOperand().getDefiningOp<arith::NegFOp>();
  if (!neg) return std::nullopt;
  return Sigmoid{neg.getOperand(), exp.getOperation()};
}

// Whether a scalar is the running value of a reduction: an output of the
// linalg operation.
bool isAccumulator(linalg::LinalgOp op, Value scalar) {
  auto arg = dyn_cast<BlockArgument>(scalar);
  return arg && arg.getOwner() == op.getBlock() &&
         arg.getArgNumber() >= op.getNumDpsInputs();
}

// Whether a domain contains every scalar that an operation in the body of a
// linalg operation reads, if that operation can read a domain. Passes such as
// LinalgCanonicalizations and ActivationCanonicalizations copy the domain of a
// generic to the operations in its body. An operation that reads a value the
// body computes, such as the tanh of a GELU, must not get the range of the
// generic's inputs. The exceptions are the result of a clamp or of a float
// conversion whose range is in the domain, a sigmoid, which is read as one
// function of its input, and the running value of a maximum or minimum
// reduction, which is its initial value or an element of the input.
// Additions, subtractions and multiplications read no domain.
bool isDomainOfBody(linalg::LinalgOp op, Range domain,
                    const llvm::DenseMap<Value, Range>& ranges) {
  auto inDomain = [&](Value scalar) {
    if (constantAttrOf(op, scalar)) return true;
    std::optional<Range> range = rangeInBody(op, scalar, ranges);
    return range && range->lower >= domain.lower &&
           range->upper <= domain.upper;
  };
  // The exponential of a sigmoid comes before its division.
  llvm::SmallPtrSet<Operation*, 4> sigmoidExps;
  op.getBlock()->walk([&](Operation* inner) {
    if (std::optional<Sigmoid> sigmoid = matchSigmoid(inner))
      sigmoidExps.insert(sigmoid->exp);
  });
  WalkResult result = op.getBlock()->walk([&](Operation* inner) {
    if (isa<linalg::YieldOp, arith::ConstantOp, arith::AddFOp, arith::SubFOp,
            arith::MulFOp, arith::NegFOp>(inner) ||
        sigmoidExps.contains(inner))
      return WalkResult::advance();
    if (std::optional<Sigmoid> sigmoid = matchSigmoid(inner)) {
      return inDomain(sigmoid->input) ? WalkResult::advance()
                                      : WalkResult::interrupt();
    }
    bool isMaxOrMin = isa<arith::CmpFOp>(inner) || matchMaxOrMin(inner);
    for (Value operand : inner->getOperands()) {
      if (!isa<FloatType>(operand.getType())) continue;
      if (isMaxOrMin && isAccumulator(op, operand)) continue;
      if (!inDomain(operand)) return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return !result.wasInterrupted();
}

struct ImportUserAnnotations
    : impl::ImportUserAnnotationsBase<ImportUserAnnotations> {
  using ImportUserAnnotationsBase::ImportUserAnnotationsBase;

  void runOnOperation() override {
    for (func::FuncOp func : getOperation().getOps<func::FuncOp>()) {
      if (failed(importFunction(func))) return signalPassFailure();
    }
  }

  LogicalResult importFunction(func::FuncOp func) {
    Builder builder(func.getContext());
    llvm::DenseMap<Value, Range> ranges;

    for (unsigned i = 0; i < func.getNumArguments(); ++i) {
      Attribute attr = func.getArgAttr(i, kUserAttr);
      if (!attr) continue;
      auto annotation = dyn_cast<DictionaryAttr>(attr);
      if (!annotation) {
        return func.emitOpError()
               << "expected the " << kUserAttr << " attribute of argument " << i
               << " to be a dictionary";
      }
      FailureOr<std::optional<Range>> range = rangeOf(annotation, [&] {
        return func.emitOpError() << "expected the " << kUserAttr
                                  << " attribute of argument " << i;
      });
      if (failed(range)) return failure();
      for (NamedAttribute entry : annotation) {
        StringRef name = entry.getName().getValue();
        if (name == kDomainLower || name == kDomainUpper) continue;
        func.setArgAttr(i, entry.getName(), entry.getValue());
      }
      if (*range && !func.isExternal())
        ranges.insert({func.getArgument(i), **range});
      func.removeArgAttr(i, builder.getStringAttr(kUserAttr));
    }

    WalkResult result = func.walk([&](Operation* op) {
      // The operation reads its operands before it defines its results.
      setDomain(op, ranges, builder);
      if (failed(importResults(op, ranges))) return WalkResult::interrupt();
      // A result with no annotated range gets the range that follows from
      // the ranges of the operands.
      if (op->getNumResults() == 1 && !ranges.contains(op->getResult(0))) {
        if (std::optional<Range> range = derivedRange(op, ranges))
          ranges.insert({op->getResult(0), *range});
      }
      return WalkResult::advance();
    });
    return failure(result.wasInterrupted());
  }

  // Records the ranges that the annotation of an operation gives its results,
  // and removes the annotation.
  LogicalResult importResults(Operation* op,
                              llvm::DenseMap<Value, Range>& ranges) {
    Attribute attr = op->getAttr(kUserAttr);
    if (!attr) return success();
    auto annotations = dyn_cast<ArrayAttr>(attr);
    if (!annotations || annotations.size() > op->getNumResults() ||
        !llvm::all_of(annotations, [](Attribute annotation) {
          return isa<DictionaryAttr>(annotation);
        })) {
      return op->emitOpError()
             << "expected the " << kUserAttr
             << " attribute to be an array with a dictionary per result";
    }
    for (unsigned i = 0; i < annotations.size(); ++i) {
      FailureOr<std::optional<Range>> range =
          rangeOf(cast<DictionaryAttr>(annotations[i]), [&] {
            return op->emitOpError() << "expected the " << kUserAttr
                                     << " attribute of result " << i;
          });
      if (failed(range)) return failure();
      if (*range) ranges.insert({op->getResult(i), **range});
    }
    op->removeAttr(kUserAttr);
    return success();
  }

  // Sets the domain of a linalg operation, or of a call to an activation, to
  // the range of its annotated operands.
  void setDomain(Operation* op, const llvm::DenseMap<Value, Range>& ranges,
                 Builder& builder) {
    if (op->hasAttr(kDomainLower) || op->hasAttr(kDomainUpper)) return;
    auto call = dyn_cast<func::CallOp>(op);
    if (!isa<linalg::LinalgOp>(op) && !(call && isActivation(call.getCallee())))
      return;
    std::optional<Range> domain;
    for (Value operand : op->getOperands()) {
      auto it = ranges.find(operand);
      if (it == ranges.end()) continue;
      if (!domain) {
        domain = it->second;
        continue;
      }
      domain->lower = std::min(domain->lower, it->second.lower);
      domain->upper = std::max(domain->upper, it->second.upper);
    }
    if (!domain) return;
    // Only these operations give their domain to the operations in their
    // body.
    if (isa<linalg::GenericOp, linalg::MapOp>(op) &&
        !isDomainOfBody(cast<linalg::LinalgOp>(op), *domain, ranges)) {
      // Without a domain a function is approximated on a default interval.
      op->emitWarning() << "the range of the annotated operands is not the "
                           "domain of every operation in the body, so the "
                           "operation gets no domain";
      return;
    }
    op->setAttr(kDomainLower, builder.getF64FloatAttr(domain->lower));
    op->setAttr(kDomainUpper, builder.getF64FloatAttr(domain->upper));
  }
};

}  // namespace
}  // namespace heir
}  // namespace mlir
