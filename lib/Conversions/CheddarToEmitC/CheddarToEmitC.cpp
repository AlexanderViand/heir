#include "lib/Conversions/CheddarToEmitC/CheddarToEmitC.h"

#include <cstdint>
#include <cstdio>
#include <functional>
#include <optional>
#include <string>

#include "lib/Dialect/Cheddar/IR/CheddarAttributes.h"
#include "lib/Dialect/Cheddar/IR/CheddarDialect.h"
#include "lib/Dialect/Cheddar/IR/CheddarOps.h"
#include "lib/Dialect/Cheddar/IR/CheddarTypes.h"
#include "lib/Dialect/ModuleAttributes.h"
#include "lib/Dialect/Preprocessing/IR/PreprocessingOps.h"
#include "lib/Dialect/Preprocessing/IR/PreprocessingTypes.h"
#include "lib/Utils/TargetUtils.h"
#include "llvm/include/llvm/ADT/DenseSet.h"         // from @llvm-project
#include "llvm/include/llvm/ADT/STLExtras.h"        // from @llvm-project
#include "llvm/include/llvm/ADT/SmallVector.h"      // from @llvm-project
#include "llvm/include/llvm/ADT/StringMap.h"        // from @llvm-project
#include "llvm/include/llvm/ADT/StringSet.h"        // from @llvm-project
#include "llvm/include/llvm/ADT/StringSwitch.h"     // from @llvm-project
#include "llvm/include/llvm/ADT/Twine.h"            // from @llvm-project
#include "llvm/include/llvm/Support/raw_ostream.h"  // from @llvm-project
#include "mlir/include/mlir/Conversion/ConvertToEmitC/ToEmitCInterface.h"  // from @llvm-project
#include "mlir/include/mlir/Conversion/MemRefToEmitC/MemRefToEmitC.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Arith/IR/Arith.h"   // from @llvm-project
#include "mlir/include/mlir/Dialect/EmitC/IR/EmitC.h"   // from @llvm-project
#include "mlir/include/mlir/Dialect/Func/IR/FuncOps.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Func/Transforms/FuncConversions.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Math/IR/Math.h"      // from @llvm-project
#include "mlir/include/mlir/Dialect/MemRef/IR/MemRef.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/MemRef/Utils/MemRefUtils.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/SCF/IR/SCF.h"    // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinAttributes.h"  // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinOps.h"         // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypes.h"       // from @llvm-project
#include "mlir/include/mlir/IR/PatternMatch.h"       // from @llvm-project
#include "mlir/include/mlir/IR/SymbolTable.h"        // from @llvm-project
#include "mlir/include/mlir/IR/Value.h"              // from @llvm-project
#include "mlir/include/mlir/Interfaces/DestinationStyleOpInterface.h"  // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"           // from @llvm-project
#include "mlir/include/mlir/Support/LogicalResult.h"  // from @llvm-project
#include "mlir/include/mlir/Transforms/DialectConversion.h"  // from @llvm-project

namespace mlir::heir {

#define GEN_PASS_DEF_CHEDDAREMITCBOUNDARY
#include "lib/Conversions/CheddarToEmitC/CheddarToEmitC.h.inc"

namespace {

using ::mlir::emitc::CallOpaqueOp;
using ::mlir::emitc::LValueType;
using ::mlir::emitc::MemberCallOpaqueOp;
using ::mlir::emitc::OpaqueAttr;
using ::mlir::emitc::OpaqueType;
using ::mlir::emitc::PointerType;
using ::mlir::emitc::VariableOp;
using ::mlir::emitc::VerbatimOp;

//===----------------------------------------------------------------------===//
// Helpers
//===----------------------------------------------------------------------===//

constexpr StringLiteral kDestinationOperandAttr = "cheddar.destination_operand";

bool useCyclopsRuntime(Operation* op) {
  auto module = op->getParentOfType<ModuleOp>();
  return module && getCheddarRuntime(module) == kCheddarRuntimeCyclops;
}

template <typename OpTy>
OpTy markDestination(OpTy op, unsigned operandNumber) {
  op->setAttr(
      kDestinationOperandAttr,
      IntegerAttr::get(IntegerType::get(op.getContext(), 64), operandNumber));
  return op;
}

std::optional<unsigned> getDestinationOperand(Operation* op) {
  auto attr = op->getAttrOfType<IntegerAttr>(kDestinationOperandAttr);
  if (!attr) return std::nullopt;
  return static_cast<unsigned>(attr.getInt());
}

// The CHEDDAR payload C++ type name for a cheddar element type, or "" if `t`
// isn't a (move-only) cheddar payload type.
std::string payloadTypeName(Type t) {
  if (isa<cheddar::CiphertextType>(t)) return "Ciphertext<word>";
  if (isa<cheddar::PlaintextType>(t)) return "Plaintext<word>";
  if (isa<cheddar::ConstantType>(t)) return "Constant<word>";
  if (isa<cheddar::EvalKeyType>(t)) return "EvaluationKey<word>";
  return "";
}

// Opaque C++ element types that need lvalue/array buffer storage.
std::string opaqueBufferElementName(Type t) {
  std::string p = payloadTypeName(t);
  if (!p.empty()) return p;
  if (isa<cheddar::LinearTransformType>(t))
    return "std::shared_ptr<LinearTransform<word>>";
  if (isa<cheddar::MaxPoolType>(t)) return "std::shared_ptr<MaxPool<word>>";
  if (isa<cheddar::MaxPool2dType>(t)) return "std::shared_ptr<MaxPool2d<word>>";
  return "";
}

// The owning handle type of a rank-0 context/user-interface buffer: written by
// create_context/create_user_interface and handed back through an out-param.
std::string owningHandleTypeName(Type t) {
  if (isa<cheddar::ClientContextType>(t))
    return "std::shared_ptr<ClientContext<word>>";
  if (isa<cheddar::ContextType>(t)) return "std::shared_ptr<Context<word>>";
  if (isa<cheddar::BootContextType>(t))
    return "std::shared_ptr<BootContext<word>>";
  if (isa<cheddar::UserInterfaceType>(t))
    return "std::unique_ptr<UserInterface<word>>";
  if (isa<cheddar::LinearTransformType>(t))
    return "std::shared_ptr<LinearTransform<word>>";
  if (isa<cheddar::MaxPoolType>(t)) return "std::shared_ptr<MaxPool<word>>";
  if (isa<cheddar::MaxPool2dType>(t)) return "std::shared_ptr<MaxPool2d<word>>";
  return "";
}

std::string intLit(IntegerAttr a) { return std::to_string(a.getInt()); }

std::string floatLit(FloatAttr a) {
  // Full double precision (%.17g round-trips exactly); the default formatv
  // precision silently corrupts literal scales.
  char buf[40];
  std::snprintf(buf, sizeof(buf), "%.17g", a.getValueAsDouble());
  return std::string(buf);
}

std::string floatArrayLit(ArrayAttr a) {
  std::string s = "{";
  for (size_t i = 0; i < a.size(); ++i) {
    if (i > 0) s += ", ";
    s += floatLit(cast<FloatAttr>(a[i]));
  }
  return s + "}";
}

int64_t numElements(ArrayRef<int64_t> shape) {
  int64_t result = 1;
  for (int64_t dim : shape) result *= dim;
  return result;
}

// A rank >= 1 payload buffer: an `emitc.array` of a CHEDDAR (opaque) type.
bool isPayloadArray(Type t) {
  auto array = dyn_cast<emitc::ArrayType>(t);
  return array && isa<emitc::OpaqueType>(array.getElementType());
}

// `for (size_t _i = 0; _i < n; ++_i) <body>`, `{}` in `body` bound to `args`.
VerbatimOp elementLoop(OpBuilder& b, Location loc, int64_t n, StringRef body,
                       ValueRange args) {
  return VerbatimOp::create(
      b, loc,
      "for (size_t _i = 0; _i < " + std::to_string(n) + "; ++_i) " + body.str(),
      args);
}

SmallVector<Value> flattenIndices(OpBuilder& builder, Location loc,
                                  ArrayRef<int64_t> shape, ValueRange indices) {
  auto sizeT = emitc::SizeTType::get(builder.getContext());
  if (indices.empty())
    return {emitc::LiteralOp::create(builder, loc, sizeT, "0")};
  if (indices.size() == 1) return {indices.front()};

  Value flat = indices.front();
  for (size_t i = 1; i < indices.size(); ++i) {
    Value dim =
        emitc::LiteralOp::create(builder, loc, sizeT, std::to_string(shape[i]));
    flat = emitc::MulOp::create(builder, loc, TypeRange{flat.getType()}, flat,
                                dim);
    flat = emitc::AddOp::create(builder, loc, TypeRange{flat.getType()}, flat,
                                indices[i]);
  }
  return {flat};
}

void ensureInclude(Operation* op, OpBuilder& builder, StringRef header) {
  ModuleOp module = op->getParentOfType<ModuleOp>();
  for (auto include : module.getOps<emitc::IncludeOp>())
    if (include.getInclude() == header) return;
  OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToStart(module.getBody());
  emitc::IncludeOp::create(builder, op->getLoc(), header,
                           /*isStandardInclude=*/false);
}

// Flat `<elt>*` to a buffer's first element: the value itself if it is already
// a pointer, else `&array[0]..[0]`.
Value addressOfFirstElement(OpBuilder& b, Location loc, Value array) {
  if (isa<emitc::PointerType>(array.getType())) return array;
  auto arrayTy = cast<emitc::ArrayType>(array.getType());
  auto sizeT = emitc::SizeTType::get(b.getContext());
  SmallVector<Value> zeroIdxs;
  for (size_t i = 0; i < arrayTy.getShape().size(); ++i)
    zeroIdxs.push_back(emitc::LiteralOp::create(b, loc, sizeT, "0"));
  auto lvalueTy = emitc::LValueType::get(arrayTy.getElementType());
  Value firstElement =
      emitc::SubscriptOp::create(b, loc, lvalueTy, array, zeroIdxs);
  return emitc::AddressOfOp::create(
      b, loc, emitc::PointerType::get(arrayTy.getElementType()), firstElement);
}

// Emit `receiver.method(out, args..., extra)` (or `receiver->method(...)` for a
// pointer receiver). Trailing literal text (`extra`) is appended as one opaque
// constant arg.
void emitOutParamCall(OpBuilder& b, Location loc, Value receiver,
                      StringRef method, Value out, ValueRange args,
                      StringRef extra = "") {
  SmallVector<Value> argOperands{out};
  argOperands.append(args.begin(), args.end());
  ArrayAttr argsAttr;
  if (!extra.empty()) {
    SmallVector<Attribute> a;
    for (size_t i = 0; i < argOperands.size(); ++i)
      a.push_back(b.getIndexAttr(i));
    a.push_back(emitc::OpaqueAttr::get(b.getContext(), extra));
    argsAttr = b.getArrayAttr(a);
  }
  markDestination(
      MemberCallOpaqueOp::create(b, loc, /*resultTypes=*/TypeRange{}, receiver,
                                 b.getStringAttr(method), argsAttr,
                                 /*template_args=*/ArrayAttr{}, argOperands),
      1);
}

//===----------------------------------------------------------------------===//
// Type conversions
//===----------------------------------------------------------------------===//

// Cheddar handle/payload types and payload buffers. A payload buffer
// (`memref<!cheddar.X>`) is an `emitc.lvalue` of the payload type (rank 0) or
// an `emitc.array` of it (rank >= 1); the boundary pass re-types function
// arguments of these types.
void addCheddarEmitCTypeConversions(TypeConverter& tc, MLIRContext* ctx) {
  tc.addConversion([ctx](cheddar::ClientContextType) -> Type {
    return PointerType::get(ctx, OpaqueType::get(ctx, "ClientContext<word>"));
  });
  tc.addConversion([ctx](cheddar::DebugHandlerType) -> Type {
    return PointerType::get(
        OpaqueType::get(ctx, "const heir::cyclops::DebugSink<word>"));
  });
  tc.addConversion([ctx](cheddar::SecretSeedType) -> Type {
    return OpaqueType::get(ctx, "const std::optional<::cyclops::prng::Seed>&");
  });
  // Identity for lvalue, which the shared EmitCTypeConverter rejects.
  tc.addConversion([](emitc::LValueType t) -> Type { return t; });
  tc.addConversion([ctx](cheddar::ParameterType) -> Type {
    return OpaqueType::get(ctx, "Parameter<word>");
  });
  tc.addConversion([ctx](cheddar::ContextType) -> Type {
    return PointerType::get(ctx, OpaqueType::get(ctx, "Context<word>"));
  });
  tc.addConversion([ctx](cheddar::BootContextType) -> Type {
    return PointerType::get(ctx, OpaqueType::get(ctx, "BootContext<word>"));
  });
  tc.addConversion([ctx](cheddar::UserInterfaceType) -> Type {
    return PointerType::get(ctx, OpaqueType::get(ctx, "UserInterface<word>"));
  });
  // The non-copyable handles are only ever borrowed: as arguments and as the
  // results of the get_* accessors.
  tc.addConversion([ctx](cheddar::EncoderType) -> Type {
    return OpaqueType::get(ctx, "const Encoder<word>&");
  });
  tc.addConversion([ctx](cheddar::EvkMapType) -> Type {
    return OpaqueType::get(ctx, "const EvkMap<word>&");
  });
  tc.addConversion([ctx](cheddar::EvalKeyType) -> Type {
    return OpaqueType::get(ctx, "const EvaluationKey<word>&");
  });
  tc.addConversion([ctx](cheddar::CiphertextType) -> Type {
    return OpaqueType::get(ctx, "Ciphertext<word>");
  });
  tc.addConversion([ctx](cheddar::PlaintextType) -> Type {
    return OpaqueType::get(ctx, "Plaintext<word>");
  });
  tc.addConversion([ctx](cheddar::ConstantType) -> Type {
    return OpaqueType::get(ctx, "Constant<word>");
  });
  tc.addConversion([ctx](cheddar::LinearTransformType) -> Type {
    return OpaqueType::get(ctx, "std::shared_ptr<LinearTransform<word>>");
  });
  tc.addConversion([ctx](cheddar::MaxPoolType) -> Type {
    return OpaqueType::get(ctx, "std::shared_ptr<MaxPool<word>>");
  });
  tc.addConversion([ctx](cheddar::MaxPool2dType) -> Type {
    return OpaqueType::get(ctx, "std::shared_ptr<MaxPool2d<word>>");
  });
  tc.addConversion(
      [ctx](IndexType) -> Type { return emitc::SizeTType::get(ctx); });
  tc.addConversion([ctx](preprocessing::ResourceDirType) -> Type {
    return OpaqueType::get(ctx, "std::string_view");
  });
  // Payload buffers: the element lvalue (rank 0) or an `emitc.array` of the
  // payload type (static rank >= 1). Primitive buffers: a flat pointer,
  // whatever their storage (alloc, alloca, global, subview).
  tc.addConversion([ctx](MemRefType type) -> std::optional<Type> {
    Type eltType = type.getElementType();
    if (type.getRank() == 0) {
      std::string owning = owningHandleTypeName(eltType);
      if (!owning.empty())
        return Type(LValueType::get(OpaqueType::get(ctx, owning)));
    }
    std::string opaqueName = opaqueBufferElementName(eltType);
    bool opaqueElement = !opaqueName.empty();
    if (!opaqueElement && !isa<FloatType, IntegerType>(eltType))
      return std::nullopt;
    if (type.getRank() == 0) {
      if (opaqueElement)
        return Type(LValueType::get(OpaqueType::get(ctx, opaqueName)));
      return Type(emitc::PointerType::get(eltType));
    }
    if (!type.hasStaticShape() || llvm::is_contained(type.getShape(), 0) ||
        !memref::isStaticShapeAndContiguousRowMajor(type))
      return Type();
    if (opaqueElement)
      return Type(emitc::ArrayType::get(type.getShape(),
                                        OpaqueType::get(ctx, opaqueName)));
    return Type(emitc::PointerType::get(eltType));
  });
}

//===----------------------------------------------------------------------===//
// Conversion patterns
//===----------------------------------------------------------------------===//

// Generic destination-passing op -> a single out-parameter method call:
//   receiver->Method(dest, inputs..., extra)
template <typename Op>
struct OutParamDpsPattern : public OpConversionPattern<Op> {
  OutParamDpsPattern(const TypeConverter& tc, MLIRContext* ctx,
                     StringRef method,
                     std::function<std::string(Op)> extra = nullptr)
      : OpConversionPattern<Op>(tc, ctx),
        method(method.str()),
        extra(std::move(extra)) {}

  LogicalResult matchAndRewrite(
      Op op, typename Op::Adaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    auto dpsOp = cast<DestinationStyleOpInterface>(op.getOperation());
    unsigned initIdx = dpsOp.getDpsInitOperand(0)->getOperandNumber();
    auto operands = adaptor.getOperands();
    Value receiver = operands[0];
    Value dest = operands[initIdx];
    SmallVector<Value> inputs;
    for (unsigned i = 1; i < operands.size(); ++i)
      if (i != initIdx) inputs.push_back(operands[i]);
    std::string extraStr = extra ? extra(op) : "";
    emitOutParamCall(rewriter, op.getLoc(), receiver, method, dest, inputs,
                     extraStr);
    rewriter.eraseOp(op);
    return success();
  }

  std::string method;
  std::function<std::string(Op)> extra;
};

template <typename Op>
struct ConvertSetupAssign : public OpConversionPattern<Op> {
  ConvertSetupAssign(const TypeConverter& tc, MLIRContext* ctx,
                     StringRef rhsCallee)
      : OpConversionPattern<Op>(tc, ctx), rhsCallee(rhsCallee.str()) {}

  LogicalResult matchAndRewrite(
      Op op, typename Op::Adaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    auto operands = adaptor.getOperands();
    VerbatimOp::create(rewriter, op.getLoc(), "{} = " + rhsCallee + "({});",
                       ValueRange{operands[1], operands[0]});
    rewriter.eraseOp(op);
    return success();
  }

  std::string rhsCallee;
};

struct ConvertCreateUserInterface
    : public OpConversionPattern<cheddar::CreateUserInterfaceOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(
      cheddar::CreateUserInterfaceOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    SmallVector<Value> operands{adaptor.getOutput(), adaptor.getCtx()};
    // Seed Cyclops key material instead of sampling every coefficient directly.
    std::string args = "{}";
    if (useCyclopsRuntime(op)) args += ", true";
    // A secret seed, when it holds a value, derives the secrets.
    if (Value seed = adaptor.getSecretSeed()) {
      args += ", ::cyclops::prng::Backend::kShake128, true, {}";
      operands.push_back(seed);
    }
    VerbatimOp::create(
        rewriter, op.getLoc(),
        "{} = std::make_unique<UserInterface<word>>(" + args + ");", operands);
    rewriter.eraseOp(op);
    return success();
  }
};

// Support values derived from a context or key. The runtime header supplies
// the accessors whose spelling differs between the CHEDDAR and Cyclops APIs.
template <typename Op>
struct ConvertRuntimeAccessor : public OpConversionPattern<Op> {
  ConvertRuntimeAccessor(const TypeConverter& tc, MLIRContext* ctx,
                         StringRef callee)
      : OpConversionPattern<Op>(tc, ctx), callee(callee.str()) {}
  LogicalResult matchAndRewrite(
      Op op, typename Op::Adaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    ensureInclude(op, rewriter, "heir/runtime/CheddarRuntime.h");
    rewriter.replaceOpWithNewOp<CallOpaqueOp>(
        op, TypeRange{this->getTypeConverter()->convertType(op.getType())},
        callee, adaptor.getOperands());
    return success();
  }
  std::string callee;
};

struct ConvertGetEvkMap : public OpConversionPattern<cheddar::GetEvkMapOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(
      cheddar::GetEvkMapOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    rewriter.replaceOpWithNewOp<MemberCallOpaqueOp>(
        op, TypeRange{getTypeConverter()->convertType(op.getType())},
        adaptor.getUi(), rewriter.getStringAttr("GetEvkMap"), ArrayAttr{},
        ArrayAttr{}, ValueRange{});
    return success();
  }
};

struct ConvertMakeParameter
    : public OpConversionPattern<cheddar::MakeParameterOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(
      cheddar::MakeParameterOp op, OpAdaptor /*adaptor*/,
      ConversionPatternRewriter& rewriter) const override {
    Type resultType = typeConverter->convertType(op.getResult().getType());
    cheddar::ParameterSetAttr set = op.getParameterSet();

    std::string levels = "std::vector<std::pair<int, int>>{";
    for (auto [index, level] : llvm::enumerate(set.getLevelPairs())) {
      if (index) levels += ", ";
      levels += "{" + std::to_string(level.first) + ", " +
                std::to_string(level.second) + "}";
    }
    levels += "}";
    auto primes = [](DenseI64ArrayAttr values) {
      std::string result = "std::vector<word>{";
      if (values) {
        for (auto [index, value] : llvm::enumerate(values.asArrayRef())) {
          if (index) result += ", ";
          result += std::to_string(static_cast<uint64_t>(value)) + "ULL";
        }
      }
      return result + "}";
    };
    // The scale is a power of two below 2^64 whatever the word width is.
    std::string scale = "static_cast<double>(UINT64_C(1) << " +
                        std::to_string(set.getLogScale()) + ")";
    // The runtime's trailing constructor arguments (terminal primes, the
    // additional base, the default aux count) default to what a HEIR-generated
    // chain uses; they are spelled out only from the first one that differs.
    SmallVector<std::string> arguments = {
        std::to_string(set.getLogN()), scale,
        // Cyclops' third argument is its max encryption level, where a
        // bootstrap's ModRaise lands: the top of the chain. scale-snu's is
        // the default encryption level.
        std::to_string(useCyclopsRuntime(op)
                           ? set.getMaxLevel()
                           : set.getDefaultEncryptionLevelOrDefault()),
        levels, primes(set.getMainPrimes()), primes(set.getAuxPrimes()),
        primes(set.getTerminalPrimes()),
        "std::pair<int, int>{" +
            std::to_string(set.getAdditionalBasePair().first) + ", " +
            std::to_string(set.getAdditionalBasePair().second) + "}",
        std::to_string(set.getDefaultNumAux().value_or(-1))};
    size_t count = arguments.size();
    if (!set.getDefaultNumAux()) {
      --count;
      if (set.getAdditionalBasePair() == std::pair<int64_t, int64_t>{0, 0}) {
        --count;
        if (!set.getTerminalPrimes() || set.getTerminalPrimes().empty())
          --count;
      }
    }
    std::string args;
    for (size_t i = 0; i < count; ++i) {
      if (i) args += ", ";
      args += arguments[i];
    }

    StringRef name = "cheddar_param";
    auto statement = [&](const Twine& text) {
      VerbatimOp::create(rewriter, op.getLoc(), text.str(), ValueRange{});
    };
    statement("static Parameter<word> " + name + "(" + args + ");");
    // Setters in the runtime's own order: the dense weight first, since the
    // sparse one must stay below it.
    if (auto weight = set.getDenseHammingWeight())
      statement(name + ".SetDenseHammingWeight(" + Twine(*weight) + ");");
    if (auto weight = set.getSparseHammingWeight())
      statement(name + ".SetSparseHammingWeight(" + Twine(*weight) + ");");
    if (FloatAttr budget = set.getMaxLogPq())
      statement(name + ".SetMaxLogPQ(" + floatLit(budget) + ");");
    if (BoolAttr levelSpecific = set.getLevelSpecificKs()) {
      StringRef enabled = levelSpecific.getValue() ? "true" : "false";
      statement(name + ".SetLevelSpecificKS(" + enabled + ");");
    }
    if (auto cap = set.getMaxKeySwitchAux())
      statement(name + ".SetMaxKeySwitchAux(" + Twine(*cap) + ");");
    auto literal =
        emitc::LiteralOp::create(rewriter, op.getLoc(), resultType, name);
    rewriter.replaceOp(op, literal.getResult());
    return success();
  }
};

struct ConvertPrepareRotKey
    : public OpConversionPattern<cheddar::PrepareRotKeyOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(
      cheddar::PrepareRotKeyOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    // Cyclops takes the secret handle the key must match, in the second
    // position; scale-snu takes (distance, maxLevel). A `$ctx` operand selects
    // the Cyclops form.
    if (Value ctx = adaptor.getCtx()) {
      VerbatimOp::create(
          rewriter, op.getLoc(),
          "{}->PrepareRotationKey(" + intLit(op.getDistanceAttr()) +
              ", {}->NativeSecretId(), " + intLit(op.getMaxLevelAttr()) + ");",
          ValueRange{adaptor.getUi(), ctx});
      rewriter.eraseOp(op);
      return success();
    }
    VerbatimOp::create(rewriter, op.getLoc(),
                       "{}->PrepareRotationKey(" +
                           intLit(op.getDistanceAttr()) + ", " +
                           intLit(op.getMaxLevelAttr()) + ");",
                       ValueRange{adaptor.getUi()});
    rewriter.eraseOp(op);
    return success();
  }
};

struct ConvertPrepareLinearTransformKeys
    : public OpConversionPattern<cheddar::PrepareLinearTransformKeysOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(
      cheddar::PrepareLinearTransformKeysOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    Location loc = op.getLoc();
    Value ctx = adaptor.getCtx();
    std::string width = intLit(op.getWidthAttr());
    std::string lvl = intLit(op.getLevelAttr());
    VerbatimOp::create(rewriter, loc, "{", ValueRange{});
    VerbatimOp::create(rewriter, loc, "ConstContextPtr<word> _ltk_cp = {};",
                       ValueRange{ctx});
    VerbatimOp::create(
        rewriter, loc,
        "StripedMatrix _ltk_matrix(" + width + ", " + width + ");",
        ValueRange{});
    // Only the set of diagonal keys and the width steer the planner, so the
    // diagonals themselves stay zero.
    for (int32_t index : op.getDiagonalIndices())
      VerbatimOp::create(rewriter, loc,
                         "_ltk_matrix[" + std::to_string(index) +
                             "] = std::vector<Complex>(" + width +
                             ", Complex(0.0, 0.0));",
                         ValueRange{});
    VerbatimOp::create(
        rewriter, loc,
        "LinearTransform<word> _ltk(_ltk_cp, _ltk_matrix, " + lvl +
            ", {}->param_.GetScale(" + lvl +
            "), 0, 0, -1, PlaintextCacheConfig(), KeyMode::kInherit, "
            "PlaintextMode::kShapeOnly);",
        ValueRange{ctx});
    VerbatimOp::create(rewriter, loc, "EvkRequest _ltk_req;", ValueRange{});
    VerbatimOp::create(rewriter, loc, "_ltk.AddRequiredRotations(_ltk_req);",
                       ValueRange{});
    VerbatimOp::create(
        rewriter, loc,
        "{}->PrepareRotationKey(_ltk_req, {}->NativeSecretId());",
        ValueRange{adaptor.getUi(), ctx});
    VerbatimOp::create(rewriter, loc, "}", ValueRange{});
    rewriter.eraseOp(op);
    return success();
  }
};

// The EvalMod approximation named by the attribute, applied on top of
// Cyclops' default for the message ratio (the same resolution
// cheddar-plan-evaluation-keys performs when it plans the bootstrap keys).
void emitMod1Literal(ConversionPatternRewriter& rewriter, Location loc,
                     cheddar::EvalModAttr attr, StringRef ratio,
                     StringRef name) {
  auto statement = [&](const Twine& text) {
    VerbatimOp::create(rewriter, loc, text.str(), ValueRange{});
  };
  statement("Mod1ParametersLiteral " + name + " = BootParameter::DefaultMod1(" +
            ratio + ");");
  if (StringAttr type = attr.getType()) {
    StringRef enumerator = llvm::StringSwitch<StringRef>(type.getValue())
                               .Case("cos_hk", "kCosHK")
                               .Case("cos_hk_even", "kCosHKEven")
                               .Case("cos_cheby", "kCosCheby")
                               .Case("sin_cheby", "kSinCheby")
                               .Case("exp_complex", "kExpComplex");
    statement(name + ".type = Mod1Type::" + enumerator + ";");
  }
  if (auto degree = attr.getDegree())
    statement(name + ".degree = " + Twine(*degree) + ";");
  if (auto interval = attr.getInterval())
    statement(name + ".interval = " + Twine(*interval) + ";");
  if (auto reduction = attr.getLogIntervalReduction())
    statement(name + ".log_interval_reduction = " + Twine(*reduction) + ";");
  if (auto invDegree = attr.getInvDegree())
    statement(name + ".inv_degree = " + Twine(*invDegree) + ";");
  if (StringAttr invType = attr.getInvType()) {
    StringRef enumerator =
        invType.getValue() == "cheby" ? "kArcsineCheby" : "kArcsineTaylor";
    statement(name + ".inv_type = Mod1InvType::" + enumerator + ";");
  }
  if (FloatAttr invInterval = attr.getInvInterval())
    statement(name + ".inv_interval = " + floatLit(invInterval) + ";");
}

struct ConvertCreateBootContext
    : public OpConversionPattern<cheddar::CreateBootContextOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(
      cheddar::CreateBootContextOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    cheddar::BootstrapConfigAttr config = op.getConfig();
    std::string ratio;
    if (auto value = config.getLogMessageRatio())
      ratio = std::to_string(*value);
    else if (config.getEvalMod())
      ratio = "BootParameter::kDefaultLogMessageRatio";
    std::string arguments = "{}.max_level_, " +
                            std::to_string(config.getNumCtsLevels()) + ", " +
                            std::to_string(config.getNumStcLevels());
    if (!ratio.empty()) arguments += ", " + ratio;
    // The literal needs statements of its own; scope them with the context
    // creation.
    if (config.getEvalMod()) {
      VerbatimOp::create(rewriter, op.getLoc(), "{", ValueRange{});
      emitMod1Literal(rewriter, op.getLoc(), config.getEvalMod(), ratio,
                      "_boot_mod1");
      arguments += ", _boot_mod1";
    }
    VerbatimOp::create(
        rewriter, op.getLoc(),
        "{} = BootContext<word>::Create({}, BootParameter(" + arguments + "));",
        ValueRange{adaptor.getOutput(), adaptor.getParams(),
                   adaptor.getParams()});
    if (config.getEvalMod())
      VerbatimOp::create(rewriter, op.getLoc(), "}", ValueRange{});
    rewriter.eraseOp(op);
    return success();
  }
};

struct ConvertPrepareBootstrap
    : public OpConversionPattern<cheddar::PrepareBootstrapOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(
      cheddar::PrepareBootstrapOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    std::string slots = std::to_string(op.getNumSlots().getInt());
    Value context = adaptor.getCtx();
    VerbatimOp::create(rewriter, op.getLoc(), "{}->PrepareEvalMod();",
                       ValueRange{context});
    bool cyclops = op.getUseCyclopsRuntime().value_or(false);
    // The same preparation under two names: scale-snu calls it
    // PrepareEvalSpecialFFT, Cyclops PrepareHomomorphicDFT.
    std::string prepareDft =
        cyclops ? "PrepareHomomorphicDFT" : "PrepareEvalSpecialFFT";
    VerbatimOp::create(rewriter, op.getLoc(),
                       "{}->" + prepareDft + "(" + slots +
                           ", BootVariant::kImaginaryRemoving);",
                       ValueRange{context});
    VerbatimOp::create(rewriter, op.getLoc(), "EvkRequest boot_evk_req;",
                       ValueRange{});
    VerbatimOp::create(rewriter, op.getLoc(),
                       "{}->AddRequiredRotations(boot_evk_req, " + slots + ");",
                       ValueRange{context});
    if (cyclops) {
      VerbatimOp::create(
          rewriter, op.getLoc(),
          "{}->PrepareRotationKey(boot_evk_req, {}->NativeSecretId());",
          ValueRange{adaptor.getUi(), context});
    } else {
      VerbatimOp::create(rewriter, op.getLoc(),
                         "{}->PrepareRotationKey(boot_evk_req);",
                         ValueRange{adaptor.getUi()});
    }
    rewriter.eraseOp(op);
    return success();
  }
};

struct ConvertPrepareBootstrapContext
    : public OpConversionPattern<cheddar::PrepareBootstrapContextOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(
      cheddar::PrepareBootstrapContextOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    VerbatimOp::create(rewriter, op.getLoc(), "{}->PrepareEvalMod();",
                       ValueRange{adaptor.getCtx()});
    VerbatimOp::create(rewriter, op.getLoc(),
                       "{}->PrepareHomomorphicDFT(" +
                           intLit(op.getNumSlotsAttr()) +
                           ", BootVariant::kImaginaryRemoving);",
                       ValueRange{adaptor.getCtx()});
    rewriter.eraseOp(op);
    return success();
  }
};

// cheddar.encode: copy the message into a std::vector, then encode at CHEDDAR's
// canonical scale for the level. Cyclops' slots API takes real doubles
// (EncodeSlots); scale-snu takes Complex (Encode).
struct ConvertEncode : public OpConversionPattern<cheddar::EncodeOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(
      cheddar::EncodeOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    Value out = adaptor.getOutput();
    std::string lvl = std::to_string(op.getLevelAttr().getInt());
    Value msg = adaptor.getMessage();
    auto messageType = dyn_cast<ShapedType>(op.getMessage().getType());
    if (!messageType || !messageType.hasStaticShape())
      return rewriter.notifyMatchFailure(
          op, "encode requires a static message shape");
    int64_t n = numElements(messageType.getShape());
    bool slots = op.getUseSlotsApi().value_or(false);
    std::string vecType =
        slots ? "std::vector<double>" : "std::vector<Complex>";
    std::string method = slots ? "EncodeSlots" : "Encode";
    Value begin = addressOfFirstElement(rewriter, op.getLoc(), msg);
    Value vec = VariableOp::create(
        rewriter, op.getLoc(),
        LValueType::get(OpaqueType::get(rewriter.getContext(), vecType)),
        OpaqueAttr::get(rewriter.getContext(), ""));
    VerbatimOp::create(
        rewriter, op.getLoc(),
        "{} = " + vecType + "({}, {} + " + std::to_string(n) + ");",
        ValueRange{vec, begin, begin});
    // A Cyclops encoder rejects a plaintext whose ring differs from its own;
    // a default-constructed plaintext only has the right ring for the
    // backend's largest degree. Take the ring from the context, then tag the
    // secret the same way UserInterface::EncryptMessage does.
    if (Value ctx = adaptor.getCtx()) {
      VerbatimOp::create(rewriter, op.getLoc(),
                         "{}.MatchRing({}->NewPlaintext());",
                         ValueRange{out, ctx});
      VerbatimOp::create(rewriter, op.getLoc(),
                         "{}.SetSecretId({}->NativeSecretId());",
                         ValueRange{out, ctx});
    }
    // TODO(#2364): Use scale from op once HEIR can do precise scale tracking.
    std::string scale = "{}.GetScale(" + lvl + ")";
    SmallVector<Value> operands{adaptor.getEncoder(), out,
                                adaptor.getEncoder()};
    operands.push_back(vec);
    markDestination(
        VerbatimOp::create(
            rewriter, op.getLoc(),
            "{}." + method + "({}, " + lvl + ", " + scale + ", {});", operands),
        1);
    rewriter.eraseOp(op);
    return success();
  }
};

// cheddar.encode_constant: encode at the same canonical per-level scale.
struct ConvertEncodeConstant
    : public OpConversionPattern<cheddar::EncodeConstantOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(
      cheddar::EncodeConstantOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    std::string lvl = intLit(op.getLevelAttr());
    std::string fmt =
        "{}.EncodeConstant({}, " + lvl + ", {}.GetScale(" + lvl + "), {});";
    markDestination(VerbatimOp::create(
                        rewriter, op.getLoc(), fmt,
                        ValueRange{adaptor.getEncoder(), adaptor.getOutput(),
                                   adaptor.getEncoder(), adaptor.getValue()}),
                    1);
    rewriter.eraseOp(op);
    return success();
  }
};

// cheddar.decode: decode into a temporary vector, copy into the float
// destination buffer. Cyclops' slots API decodes straight to real doubles
// (DecodeSlots); scale-snu decodes to Complex, whose real parts are kept.
struct ConvertDecode : public OpConversionPattern<cheddar::DecodeOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(
      cheddar::DecodeOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    Value dst = adaptor.getValue();
    auto memTy = dyn_cast<MemRefType>(op.getValue().getType());
    if (!memTy || !memTy.hasStaticShape() ||
        !isa<FloatType>(memTy.getElementType()))
      return failure();
    auto pointerType = dyn_cast<emitc::PointerType>(dst.getType());
    if (!pointerType || pointerType.getPointee() != memTy.getElementType())
      return failure();
    auto shape = memTy.getShape();
    int64_t n = numElements(shape);
    auto* ctx = rewriter.getContext();
    bool slots = op.getUseSlotsApi().value_or(false);
    std::string vecType =
        slots ? "std::vector<double>" : "std::vector<Complex>";
    Value vec = VariableOp::create(
        rewriter, op.getLoc(), LValueType::get(OpaqueType::get(ctx, vecType)),
        OpaqueAttr::get(ctx, ""));
    markDestination(
        VerbatimOp::create(
            rewriter, op.getLoc(),
            slots ? "{}.DecodeSlots({}, {});" : "{}.Decode({}, {});",
            ValueRange{adaptor.getEncoder(), vec, adaptor.getPlaintext()}),
        1);
    // A cyclic decode repeats the output ring's fewer slots.
    bool cyclic = op.getCyclic().value_or(false);
    SmallVector<Value> copyOperands{dst, vec};
    if (cyclic) copyOperands.push_back(vec);
    markDestination(
        VerbatimOp::create(rewriter, op.getLoc(),
                           "for (size_t _i = 0; _i < " + std::to_string(n) +
                               "; ++_i) {}[_i] = {}.at(" +
                               (cyclic ? "_i % {}.size()" : "_i") + ")" +
                               (slots ? "" : ".real()") + ";",
                           copyOperands),
        0);
    rewriter.eraseOp(op);
    return success();
  }
};

// The output ring's encoder, which the runtime derives from the context's
// parameter set (Cyclops only).
struct ConvertOutputRingEncoder
    : public OpConversionPattern<cheddar::GetEncoderOp> {
  ConvertOutputRingEncoder(const TypeConverter& tc, MLIRContext* ctx)
      : OpConversionPattern(tc, ctx, /*benefit=*/2) {}
  LogicalResult matchAndRewrite(
      cheddar::GetEncoderOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    IntegerAttr logDegree = op.getRingLogDegreeAttr();
    if (!logDegree)
      return rewriter.notifyMatchFailure(op, "the scheme's own encoder");
    FailureOr<std::string> ring =
        outputRingLiteral(op, logDegree.getInt(), /*escapeBraces=*/false);
    if (failed(ring)) return failure();
    ensureInclude(op, rewriter, "heir/runtime/CyclopsRuntime.h");
    auto* ctx = rewriter.getContext();
    rewriter.replaceOpWithNewOp<CallOpaqueOp>(
        op, TypeRange{getTypeConverter()->convertType(op.getType())},
        "heir::cyclops::outputRingEncoder<ClientContext<word>>",
        adaptor.getOperands(),
        rewriter.getArrayAttr(
            {rewriter.getIndexAttr(0), emitc::OpaqueAttr::get(ctx, *ring)}),
        /*template_args=*/ArrayAttr{});
    return success();
  }
};

// cheddar.ring_switch: coset 0 of Cyclops' SplitToLowerRing, through the
// runtime, which builds the output ring's context once.
struct ConvertRingSwitch : public OpConversionPattern<cheddar::RingSwitchOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(
      cheddar::RingSwitchOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    FailureOr<std::string> ring = outputRingLiteral(
        op, op.getRingLogDegreeAttr().getInt(), /*escapeBraces=*/true);
    if (failed(ring)) return failure();
    ensureInclude(op, rewriter, "heir/runtime/CyclopsRuntime.h");
    markDestination(
        VerbatimOp::create(
            rewriter, op.getLoc(),
            "heir::cyclops::ringSwitch<Context<word>>(*{}, {}, {}, {}, " +
                *ring + ");",
            ValueRange{adaptor.getCtx(), adaptor.getOutput(),
                       adaptor.getInput(), adaptor.getEvkMap()}),
        1);
    rewriter.eraseOp(op);
    return success();
  }
};

// cheddar.output_ring_decrypt: the output ring's client, derived from the
// secret seed without evaluation keys, decrypts.
struct ConvertOutputRingDecrypt
    : public OpConversionPattern<cheddar::OutputRingDecryptOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(
      cheddar::OutputRingDecryptOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    FailureOr<std::string> ring = outputRingLiteral(
        op, op.getRingLogDegreeAttr().getInt(), /*escapeBraces=*/true);
    if (failed(ring)) return failure();
    ensureInclude(op, rewriter, "heir/runtime/CyclopsRuntime.h");
    markDestination(
        VerbatimOp::create(
            rewriter, op.getLoc(),
            "heir::cyclops::outputRingClient<ClientContext<word>>({}->param_, "
            "*{}, " +
                *ring +
                ", true, ::cyclops::prng::Backend::kShake128, false)"
                ".Decrypt({}, {});",
            ValueRange{adaptor.getCtx(), adaptor.getUi(), adaptor.getOutput(),
                       adaptor.getCiphertext()}),
        2);
    rewriter.eraseOp(op);
    return success();
  }
};

// Relinearize/RelinearizeRescale/HMult keyed by an evaluation-key map (the
// Cyclops runtime): the multiplication key is looked up for the op's level,
// the default key where the ring's key-switching budget holds one and the
// level-specific key otherwise, which is what the planner requested.
template <typename Op>
struct ConvertMapKeyedRelinearize : public OpConversionPattern<Op> {
  ConvertMapKeyedRelinearize(const TypeConverter& tc, MLIRContext* ctx,
                             StringRef method)
      : OpConversionPattern<Op>(tc, ctx, /*benefit=*/2), method(method.str()) {}

  LogicalResult matchAndRewrite(
      Op op, typename Op::Adaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    if (!isa<cheddar::EvkMapType>(op.getMultKey().getType()))
      return rewriter.notifyMatchFailure(op, "keyed by a fixed key");
    Value ctx = adaptor.getCtx();
    std::string code = "{}->" + method + "({}, ";
    SmallVector<Value> operands{ctx, adaptor.getOutput()};
    if constexpr (std::is_same_v<Op, cheddar::HMultOp>) {
      code += "{}, {}, ";
      operands.append({adaptor.getLhs(), adaptor.getRhs()});
    } else {
      code += "{}, ";
      operands.push_back(adaptor.getInput());
    }
    code += "{}.GetMultiplicationKey({}->NativeSecretId(), {}->param_, " +
            intLit(op.getLevelAttr()) + ", KeyMode::kDefault)";
    operands.append({adaptor.getMultKey(), ctx, ctx});
    if constexpr (std::is_same_v<Op, cheddar::HMultOp>)
      code += op.getRescale() ? ", true" : ", false";
    code += ");";
    markDestination(VerbatimOp::create(rewriter, op.getLoc(), code, operands),
                    1);
    rewriter.eraseOp(op);
    return success();
  }

  std::string method;
};

// HRot/HRotAdd/HConj/HConjAdd: look up the rotation/conjugation key inline on
// the EvkMap operand. Rotations pass the op's `level` so the best-fit key
// prepared for that level is used.
struct ConvertHRot : public OpConversionPattern<cheddar::HRotOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(
      cheddar::HRotOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    Value ctx = adaptor.getCtx();
    Value evk = adaptor.getEvk();
    Value out = adaptor.getOutput();
    Value in = adaptor.getInput();
    std::string level = intLit(op.getLevelAttr());
    if (auto sd = op.getStaticDistanceAttr()) {
      std::string d = intLit(sd);
      std::string code = "{}->HRot({}, {}, {}.GetRotationKey(" + d;
      SmallVector<Value> operands{ctx, out, in, evk};
      if (useCyclopsRuntime(op)) {
        code += ", {}->NativeSecretId(), {}->param_, " + level +
                ", KeyMode::kInherit";
        operands.append({ctx, ctx});
      }
      code += "), " + d + ");";
      markDestination(VerbatimOp::create(rewriter, op.getLoc(), code, operands),
                      1);
    } else {
      Value dyn = adaptor.getDynamicDistance();
      std::string code = "{}->HRot({}, {}, {}.GetRotationKey({}";
      SmallVector<Value> operands{ctx, out, in, evk, dyn};
      if (useCyclopsRuntime(op)) {
        code += ", {}->NativeSecretId(), {}->param_, " + level +
                ", KeyMode::kInherit";
        operands.append({ctx, ctx});
      }
      code += "), {});";
      operands.push_back(dyn);
      markDestination(VerbatimOp::create(rewriter, op.getLoc(), code, operands),
                      1);
    }
    rewriter.eraseOp(op);
    return success();
  }
};

struct ConvertHRotAdd : public OpConversionPattern<cheddar::HRotAddOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(
      cheddar::HRotAddOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    Value ctx = adaptor.getCtx();
    Value evk = adaptor.getEvk();
    std::string d = intLit(op.getDistanceAttr());
    std::string level = intLit(op.getLevelAttr());
    std::string code = "{}->HRotAdd({}, {}, {}, {}.GetRotationKey(" + d;
    SmallVector<Value> operands{ctx, adaptor.getOutput(), adaptor.getInput(),
                                adaptor.getAddend(), evk};
    if (useCyclopsRuntime(op)) {
      code += ", {}->NativeSecretId(), {}->param_, " + level +
              ", KeyMode::kInherit";
      operands.append({ctx, ctx});
    }
    code += "), " + d + ");";
    markDestination(VerbatimOp::create(rewriter, op.getLoc(), code, operands),
                    1);
    rewriter.eraseOp(op);
    return success();
  }
};

struct ConvertHConj : public OpConversionPattern<cheddar::HConjOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(
      cheddar::HConjOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    Value ctx = adaptor.getCtx();
    Value evk = adaptor.getEvk();
    std::string code = "{}->HConj({}, {}, {}.GetConjugationKey(";
    SmallVector<Value> operands{ctx, adaptor.getOutput(), adaptor.getInput(),
                                evk};
    if (useCyclopsRuntime(op)) {
      code += "{}->NativeSecretId()";
      operands.push_back(ctx);
    }
    code += "));";
    markDestination(VerbatimOp::create(rewriter, op.getLoc(), code, operands),
                    1);
    rewriter.eraseOp(op);
    return success();
  }
};

struct ConvertHConjAdd : public OpConversionPattern<cheddar::HConjAddOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(
      cheddar::HConjAddOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    Value ctx = adaptor.getCtx();
    Value evk = adaptor.getEvk();
    std::string code = "{}->HConjAdd({}, {}, {}, {}.GetConjugationKey(";
    SmallVector<Value> operands{ctx, adaptor.getOutput(), adaptor.getInput(),
                                adaptor.getAddend(), evk};
    if (useCyclopsRuntime(op)) {
      code += "{}->NativeSecretId()";
      operands.push_back(ctx);
    }
    code += "));";
    markDestination(VerbatimOp::create(rewriter, op.getLoc(), code, operands),
                    1);
    rewriter.eraseOp(op);
    return success();
  }
};

static void emitLinearTransformPreamble(OpBuilder& builder, Location loc,
                                        Value ctx, Value diagonals,
                                        ShapedType diagonalsType,
                                        DenseI32ArrayAttr diagonalIndices,
                                        DenseI32ArrayAttr sourceRowIndices) {
  int64_t width = diagonalsType.getDimSize(1);
  VerbatimOp::create(builder, loc, "{", ValueRange{});
  VerbatimOp::create(
      builder, loc,
      "ConstContextPtr<word> _lt_cp(ConstContextPtr<word>(), {});",
      ValueRange{ctx});
  VerbatimOp::create(builder, loc,
                     "StripedMatrix _lt_matrix(" + std::to_string(width) +
                         ", " + std::to_string(width) + ");",
                     ValueRange{});
  for (int64_t row = 0; row < static_cast<int64_t>(diagonalIndices.size());
       ++row) {
    int32_t index = diagonalIndices.asArrayRef()[row];
    int64_t sourceRow =
        sourceRowIndices ? sourceRowIndices.asArrayRef()[row] : row;
    if (isa<emitc::PointerType>(diagonals.getType())) {
      int64_t offset = sourceRow * width;
      VerbatimOp::create(builder, loc,
                         "_lt_matrix[" + std::to_string(index) +
                             "] = std::vector<Complex>({} + " +
                             std::to_string(offset) + ", {} + " +
                             std::to_string(offset + width) + ");",
                         ValueRange{diagonals, diagonals});
    } else {
      VerbatimOp::create(builder, loc,
                         "_lt_matrix[" + std::to_string(index) +
                             "] = std::vector<Complex>(&{}[" +
                             std::to_string(sourceRow) + "][0], &{}[" +
                             std::to_string(sourceRow) + "][0] + " +
                             std::to_string(width) + ");",
                         ValueRange{diagonals, diagonals});
    }
  }
}

static std::string linearTransformPayloadRef(Type type) {
  auto shaped = dyn_cast<ShapedType>(type);
  return shaped && shaped.hasStaticShape() && shaped.getRank() > 0 &&
                 shaped.getNumElements() == 1
             ? "{}[0]"
             : "{}";
}

// Scale-snu defaults min_ks to false, while Cyclops exposes only the
// four-argument Evaluate API.
static std::string optionalMinKsArgument(bool minKs) {
  return minKs ? ", true" : "";
}

// Cyclops keeps one plaintext period per prime instead of a full ring-degree
// plaintext, which is what dominates a prepared transform's device residency at
// logN 16, and releases the full plaintexts once the compressed buffer exists.
// msg_slot_period additionally lets Encode run a period-sized SpecialIFFT. The
// two forks' constructors are positionally incompatible -- scale-snu takes
// pre_rotation where Cyclops takes log_pt_size_per_prime -- so these arguments
// are emitted only when lwe-to-cheddar marked the op for the Cyclops runtime.
//
// The default cache config is spelled `PlaintextCacheConfig()`, not `{}`:
// emitc.verbatim reads `{}` as an operand placeholder, and value-initializing
// that aggregate is equivalent to brace-initializing it.
static std::string optionalCompactPlaintextArguments(IntegerAttr logPtSize,
                                                     int64_t width) {
  if (!logPtSize) return "";
  return ", " + std::to_string(logPtSize.getInt()) +
         ", PlaintextCacheConfig(), KeyMode::kInherit, "
         "PlaintextMode::kCompiled, " +
         std::to_string(width);
}

// Direct scale-snu LinearTransform lowering. A later optimization moves this
// construction into split preprocessing so model evaluations can reuse it.
struct ConvertLinearTransform
    : public OpConversionPattern<cheddar::LinearTransformOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(
      cheddar::LinearTransformOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    auto diagonalsType = cast<ShapedType>(op.getDiagonals().getType());
    Location loc = op.getLoc();
    Value ctx = adaptor.getCtx();
    emitLinearTransformPreamble(rewriter, loc, ctx, adaptor.getDiagonals(),
                                diagonalsType, op.getDiagonalIndicesAttr(),
                                op.getSourceRowIndicesAttr());
    VerbatimOp::create(
        rewriter, loc,
        "LinearTransform<word> _lt(_lt_cp, _lt_matrix, " +
            intLit(op.getLevelAttr()) + ", {}->param_.GetScale(" +
            intLit(op.getLevelAttr()) + "), " + intLit(op.getBsAttr()) + ", " +
            intLit(op.getGsAttr()) +
            optionalCompactPlaintextArguments(op.getLogPtSizePerPrimeAttr(),
                                              diagonalsType.getDimSize(1)) +
            ");",
        ValueRange{ctx});
    markDestination(
        VerbatimOp::create(
            rewriter, loc,
            "_lt.Evaluate(_lt_cp, " +
                linearTransformPayloadRef(op.getOutput().getType()) + ", " +
                linearTransformPayloadRef(op.getInput().getType()) + ", {}" +
                optionalMinKsArgument(op.getMinKs()) + ");",
            ValueRange{adaptor.getOutput(), adaptor.getInput(),
                       adaptor.getEvkMap()}),
        0);
    VerbatimOp::create(rewriter, loc, "}", ValueRange{});
    rewriter.eraseOp(op);
    return success();
  }
};

struct ConvertPrepareLinearTransform
    : public OpConversionPattern<cheddar::PrepareLinearTransformOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(
      cheddar::PrepareLinearTransformOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    auto diagonalsType = cast<ShapedType>(op.getDiagonals().getType());
    Location loc = op.getLoc();
    Value ctx = adaptor.getCtx();
    emitLinearTransformPreamble(rewriter, loc, ctx, adaptor.getDiagonals(),
                                diagonalsType, op.getDiagonalIndicesAttr(),
                                op.getSourceRowIndicesAttr());
    markDestination(
        VerbatimOp::create(
            rewriter, loc,
            "{} = std::make_shared<LinearTransform<word>>("
            "_lt_cp, _lt_matrix, " +
                intLit(op.getLevelAttr()) + ", {}->param_.GetScale(" +
                intLit(op.getLevelAttr()) + "), " + intLit(op.getBsAttr()) +
                ", " + intLit(op.getGsAttr()) +
                optionalCompactPlaintextArguments(op.getLogPtSizePerPrimeAttr(),
                                                  diagonalsType.getDimSize(1)) +
                ");",
            ValueRange{adaptor.getOutput(), ctx}),
        0);
    VerbatimOp::create(rewriter, loc, "}", ValueRange{});
    rewriter.eraseOp(op);
    return success();
  }
};

struct ConvertApplyPreparedLinearTransform
    : public OpConversionPattern<cheddar::ApplyPreparedLinearTransformOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(
      cheddar::ApplyPreparedLinearTransformOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    VerbatimOp::create(rewriter, op.getLoc(), "{", ValueRange{});
    VerbatimOp::create(
        rewriter, op.getLoc(),
        "ConstContextPtr<word> _lt_cp(ConstContextPtr<word>(), {});",
        ValueRange{adaptor.getCtx()});
    markDestination(
        VerbatimOp::create(
            rewriter, op.getLoc(),
            "{}->Evaluate(_lt_cp, " +
                linearTransformPayloadRef(op.getOutput().getType()) + ", " +
                linearTransformPayloadRef(op.getInput().getType()) + ", {}" +
                optionalMinKsArgument(op.getMinKs()) + ");",
            ValueRange{adaptor.getTransform(), adaptor.getOutput(),
                       adaptor.getInput(), adaptor.getEvkMap()}),
        1);
    VerbatimOp::create(rewriter, op.getLoc(), "}", ValueRange{});
    rewriter.eraseOp(op);
    return success();
  }
};

// Non-owning shared-pointer aliases of the raw BootContext*, which Cyclops'
// MaxPool takes for Compile and EvaluateMax.
void emitMaxPoolContextAliases(ConversionPatternRewriter& rewriter,
                               Location loc, Value ctx) {
  VerbatimOp::create(
      rewriter, loc,
      "ConstContextPtr<word> _mp_cp(ConstContextPtr<word>(), {});",
      ValueRange{ctx});
  VerbatimOp::create(rewriter, loc,
                     "std::shared_ptr<BootContext<word>> "
                     "_mp_bc(std::shared_ptr<BootContext<word>>(), {});",
                     ValueRange{ctx});
}

// cheddar.prepare_max_pool -> a compiled Cyclops MaxPool:
//   MaxPoolConfig cfg; (fields from the attributes; compact output, padding
//                       -value_bound, output level pinned to HEIR's plan)
//   pool = std::make_shared<MaxPool<word>>(cfg, level, scale of the level);
//   pool->Compile(cp, boot_ctx);
// cheddar-plan-evaluation-keys checks the levels against the Cyclops planner
// at compile time; the level check here fails fast if the compiled MaxPool
// disagrees.
struct ConvertPrepareMaxPool
    : public OpConversionPattern<cheddar::PrepareMaxPoolOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(
      cheddar::PrepareMaxPoolOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    // The emitted code calls Cyclops' MaxPool, which CHEDDAR does not have.
    if (!useCyclopsRuntime(op))
      return op.emitOpError("requires the Cyclops runtime");
    Location loc = op.getLoc();
    Value ctx = adaptor.getCtx();
    Value pool = adaptor.getOutput();
    std::string level = std::to_string(op.getLevel());
    std::string outLevel =
        std::to_string(op.getLevel() - op.getLevelConsumption());

    auto emit = [&](const Twine& fmt, ValueRange operands) {
      return VerbatimOp::create(rewriter, loc,
                                rewriter.getStringAttr(fmt.str()), operands);
    };

    emit("{", {});
    emitMaxPoolContextAliases(rewriter, loc, ctx);
    // Field assignments, not a brace list: emitc.verbatim reads `{}` as an
    // operand placeholder.
    emit("MaxPoolConfig _mp_cfg;", {});
    emit("_mp_cfg.total_slots = " + std::to_string(op.getNumSlots()) + ";", {});
    emit("_mp_cfg.input_length = " + std::to_string(op.getInputLength()) + ";",
         {});
    emit("_mp_cfg.window_size = " + std::to_string(op.getWindowSize()) + ";",
         {});
    emit("_mp_cfg.stride = " + std::to_string(op.getStride()) + ";", {});
    emit("_mp_cfg.dilation = " + std::to_string(op.getDilation()) + ";", {});
    std::string valueBound = floatLit(op.getValueBoundAttr());
    emit("_mp_cfg.value_bound = " + valueBound + ";", {});
    emit("_mp_cfg.pad_value = -" + valueBound + ";", {});
    emit("_mp_cfg.compact_output = true;", {});
    emit(Twine("_mp_cfg.ceil_mode = ") + (op.getCeilMode() ? "true" : "false") +
             ";",
         {});
    // Pin the output to HEIR's planned level drop: Cyclops' natural drop can
    // be lower at some bootstrap end levels (getMaxPoolRequirements).
    emit("_mp_cfg.output_level = " + outLevel + ";", {});
    // Cyclops requires the canonical scale of the input level, and checks the
    // input's level and scale in EvaluateMax.
    markDestination(emit("{} = std::make_shared<MaxPool<word>>(_mp_cfg, " +
                             level + ", {}->param_.GetScale(" + level + "));",
                         ValueRange{pool, ctx}),
                    0);
    emit("{}->Compile(_mp_cp, _mp_bc);", {pool});
    emit("AssertTrue({}->GetOutputLevel() == " + outLevel +
             ", \"MaxPool: the output level differs from HEIR's level "
             "model\");",
         {pool});
    emit("}", {});
    rewriter.eraseOp(op);
    return success();
  }
};

// cheddar.prepare_max_pool_2d -> a compiled Cyclops MaxPool2d, as
// ConvertPrepareMaxPool does for a 1-D pool:
//   MaxPool2dConfig cfg; (fields from the attributes; dense input, compact
//                         output, padding value -value_bound, output level
//                         pinned to HEIR's plan)
//   pool = std::make_shared<MaxPool2d<word>>(cfg, level, scale of the level);
//   pool->Compile(cp, boot_ctx);
struct ConvertPrepareMaxPool2d
    : public OpConversionPattern<cheddar::PrepareMaxPool2dOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(
      cheddar::PrepareMaxPool2dOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    if (!useCyclopsRuntime(op))
      return op.emitOpError("requires the Cyclops runtime");
    Location loc = op.getLoc();
    Value ctx = adaptor.getCtx();
    Value pool = adaptor.getOutput();
    std::string level = std::to_string(op.getLevel());
    std::string outLevel =
        std::to_string(op.getLevel() - op.getLevelConsumption());

    auto emit = [&](const Twine& fmt, ValueRange operands) {
      return VerbatimOp::create(rewriter, loc,
                                rewriter.getStringAttr(fmt.str()), operands);
    };
    auto field = [&](StringRef name, int64_t value) {
      emit("_mp_cfg." + name + " = " + std::to_string(value) + ";", {});
    };

    emit("{", {});
    emitMaxPoolContextAliases(rewriter, loc, ctx);
    emit("MaxPool2dConfig _mp_cfg;", {});
    field("total_slots", op.getNumSlots());
    field("channels", op.getChannels());
    field("height", op.getHeight());
    field("width", op.getWidth());
    field("kernel_height", op.getKernelHeight());
    field("kernel_width", op.getKernelWidth());
    field("stride", op.getStride());
    field("padding", op.getPadding());
    field("dilation", op.getDilation());
    std::string valueBound = floatLit(op.getValueBoundAttr());
    emit("_mp_cfg.value_bound = " + valueBound + ";", {});
    emit("_mp_cfg.pad_value = -" + valueBound + ";", {});
    emit("_mp_cfg.compact_output = true;", {});
    emit("_mp_cfg.output_level = " + outLevel + ";", {});
    markDestination(emit("{} = std::make_shared<MaxPool2d<word>>(_mp_cfg, " +
                             level + ", {}->param_.GetScale(" + level + "));",
                         ValueRange{pool, ctx}),
                    0);
    emit("{}->Compile(_mp_cp, _mp_bc);", {pool});
    emit("AssertTrue({}->GetOutputLevel() == " + outLevel +
             ", \"MaxPool2d: the output level differs from HEIR's level "
             "model\");",
         {pool});
    emit("}", {});
    rewriter.eraseOp(op);
    return success();
  }
};

// cheddar.apply_prepared_max_pool -> pool->EvaluateMax(cp, out, in, evk,
// boot_ctx).
struct ConvertApplyPreparedMaxPool
    : public OpConversionPattern<cheddar::ApplyPreparedMaxPoolOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(
      cheddar::ApplyPreparedMaxPoolOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    if (!useCyclopsRuntime(op))
      return op.emitOpError("requires the Cyclops runtime");
    Location loc = op.getLoc();
    VerbatimOp::create(rewriter, loc, "{", ValueRange{});
    emitMaxPoolContextAliases(rewriter, loc, adaptor.getCtx());
    markDestination(
        VerbatimOp::create(
            rewriter, loc,
            "{}->EvaluateMax(_mp_cp, " +
                linearTransformPayloadRef(op.getOutput().getType()) + ", " +
                linearTransformPayloadRef(op.getInput().getType()) +
                ", {}, _mp_bc);",
            ValueRange{adaptor.getPool(), adaptor.getOutput(),
                       adaptor.getInput(), adaptor.getEvkMap()}),
        1);
    VerbatimOp::create(rewriter, loc, "}", ValueRange{});
    rewriter.eraseOp(op);
    return success();
  }
};

// cheddar.eval_poly -> CHEDDAR's EvalPoly<word> class, used like EvalMod does:
// the level and the input scale come from the input ciphertext, and the target
// scale is the canonical scale of the level the evaluation lands on. Emitted as
// verbatim statements (member calls on lvalue receivers, `ctx->param_`) in a
// `{ }` block so the EvalPoly and its GPU power basis die right after Evaluate.
struct ConvertEvalPoly : public OpConversionPattern<cheddar::EvalPolyOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(
      cheddar::EvalPolyOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    Location loc = op.getLoc();
    Value ctxV = adaptor.getCtx();
    Value in = adaptor.getInput();
    Value out = adaptor.getOutput();
    Value evk = adaptor.getEvkMap();
    int64_t levelConsumption = op.getLevelConsumptionAttr().getInt();

    auto emit = [&](const Twine& fmt, ValueRange operands) {
      VerbatimOp::create(rewriter, loc, rewriter.getStringAttr(fmt.str()),
                         operands);
    };

    emit("{", {});
    // Compile/Evaluate take a ConstContextPtr (shared_ptr<const Context>); wrap
    // the raw Context* in a non-owning alias (it does not own the context).
    emit("ConstContextPtr<word> _ep_cp(ConstContextPtr<word>(), {});", {ctxV});
    // level + input scale taken from the actual input ciphertext.
    emit("int _ep_lvl = {}->param_.NPToLevel({}.GetNP());", {ctxV, in});
    emit("double _ep_is = {}.GetScale();", {in});
    // target scale: the canonical scale of the level the evaluation lands on.
    emit("double _ep_ts = {}->param_.GetScale(_ep_lvl - " +
             Twine(levelConsumption) + ");",
         {ctxV});
    // Construct (no operands -> the coefficient brace-list is emitted
    // verbatim).
    std::string parity =
        op.getSelectMultKeyAtUseLevel() ? "PolynomialParity::kFull, " : "";
    emit("EvalPoly<word> _ep(std::vector<double>" +
             floatArrayLit(op.getCoefficientsAttr()) + ", " + parity +
             "_ep_lvl, _ep_is, _ep_ts, true);",
         {});
    emit("_ep.Compile(_ep_cp);", {});
    // Cyclops resolves the multiplication key at each level the evaluation
    // relinearizes at: the default key where the ring holds one, the
    // level-specific key otherwise.
    StringRef evaluate =
        op.getSelectMultKeyAtUseLevel()
            ? "_ep.Evaluate(_ep_cp, {}, {}, MultKeySelector<word>({}, "
              "KeyMode::kDefault));"
            : "_ep.Evaluate(_ep_cp, {}, {}, {}.GetMultiplicationKey());";
    markDestination(
        VerbatimOp::create(rewriter, loc, rewriter.getStringAttr(evaluate),
                           ValueRange{out, in, evk}),
        0);
    emit("}", {});

    rewriter.eraseOp(op);
    return success();
  }
};

// A `__heir_debug_*` call (see LWEToCheddar) -> a free C++ call
// `__heir_debug(encoder, ui, ct, "name", "metadata")` (`ct, N` for a buffer of
// N ciphertexts), the name/metadata taken from the
// `debug.name`/`debug.metadata` attributes.
// `__heir_debug(encoder, ui, ct, "name", "metadata")`, the name/metadata
// taken from the `debug.name`/`debug.metadata` attributes.
struct ConvertDebugCall : public OpConversionPattern<func::CallOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(
      func::CallOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    if (!isDebugPort(op.getCallee())) return failure();
    auto* ctx = rewriter.getContext();
    auto escape = [](StringRef s) {
      std::string out = "\"";
      for (char c : s) {
        if (c == '"' || c == '\\') out += '\\';
        out += c;
      }
      out += '"';
      return out;
    };
    std::string name;
    if (auto n = op->getAttrOfType<StringAttr>("debug.name"))
      name = escape(n.getValue());
    else
      name = "\"\"";
    std::string metadata;
    if (auto m = op->getAttrOfType<StringAttr>("debug.metadata"))
      metadata = escape(m.getValue());
    else
      metadata = "\"\"";
    SmallVector<Value> operands(adaptor.getOperands().begin(),
                                adaptor.getOperands().end());
    SmallVector<Attribute> args;
    for (size_t i = 0; i < operands.size(); ++i) {
      args.push_back(rewriter.getIndexAttr(i));
      // A payload buffer decays to a pointer; pass its element count along.
      auto buffer = dyn_cast<MemRefType>(op.getOperand(i).getType());
      if (buffer && buffer.getRank() > 0 &&
          !payloadTypeName(buffer.getElementType()).empty())
        args.push_back(emitc::OpaqueAttr::get(
            ctx, std::to_string(numElements(buffer.getShape()))));
    }
    args.push_back(emitc::OpaqueAttr::get(ctx, name));
    args.push_back(emitc::OpaqueAttr::get(ctx, metadata));
    CallOpaqueOp::create(
        rewriter, op.getLoc(), TypeRange{},
        rewriter.getStringAttr(
            isa<cheddar::DebugHandlerType>(op.getOperand(0).getType())
                ? "heir::cyclops::emitCheckpoint"
                : "__heir_debug"),
        operands, rewriter.getArrayAttr(args),
        /*template_args=*/ArrayAttr{});
    rewriter.eraseOp(op);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// memref op patterns (payload + float)
//===----------------------------------------------------------------------===//

// memref.alloc of a payload buffer -> a local variable; the payload owns
// its device memory.
struct ConvertAllocLocal : public OpConversionPattern<mlir::memref::AllocOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(
      mlir::memref::AllocOp op, OpAdaptor /*adaptor*/,
      ConversionPatternRewriter& rewriter) const override {
    Type converted = getTypeConverter()->convertType(op.getType());
    if (!converted ||
        (!isa<emitc::LValueType>(converted) && !isPayloadArray(converted)))
      return failure();
    auto variable = emitc::VariableOp::create(
        rewriter, op.getLoc(), converted,
        emitc::OpaqueAttr::get(rewriter.getContext(), ""));
    rewriter.replaceOp(op, variable);
    return success();
  }
};

// preprocessing.load_resource -> `heir::loadResource<T>(path, data, n)`
// from heir/runtime/CleartextResource.h.
struct ConvertLoadResource
    : public OpConversionPattern<preprocessing::LoadResourceOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(
      preprocessing::LoadResourceOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    auto memrefType = dyn_cast<MemRefType>(op.getDestination().getType());
    if (!memrefType) return failure();
    auto pointerType =
        dyn_cast<emitc::PointerType>(adaptor.getDestination().getType());
    if (!pointerType || pointerType.getPointee() != memrefType.getElementType())
      return failure();
    ensureInclude(op, rewriter, "heir/runtime/CleartextResource.h");
    std::string path = "\"";
    for (char c : op.getPath()) {
      if (c == '"' || c == '\\') path += '\\';
      path += c;
    }
    path += '"';
    // heir::loadResource([directory,] path, data, count)
    SmallVector<Value> operands;
    SmallVector<Attribute> args;
    if (Value directory = adaptor.getDirectory()) {
      operands.push_back(directory);
      args.push_back(rewriter.getIndexAttr(0));
    }
    args.push_back(emitc::OpaqueAttr::get(rewriter.getContext(), path));
    operands.push_back(adaptor.getDestination());
    args.push_back(rewriter.getIndexAttr(operands.size() - 1));
    args.push_back(emitc::OpaqueAttr::get(
        rewriter.getContext(),
        std::to_string(numElements(memrefType.getShape()))));
    emitc::CallOpaqueOp::create(
        rewriter, op.getLoc(), TypeRange{}, "heir::loadResource", operands,
        rewriter.getArrayAttr(args),
        rewriter.getArrayAttr({TypeAttr::get(memrefType.getElementType())}));
    rewriter.eraseOp(op);
    return success();
  }
};

// memref.load through a flat primitive pointer.
struct ConvertLoadPointer : public OpConversionPattern<mlir::memref::LoadOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(
      mlir::memref::LoadOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    auto pointerType =
        dyn_cast<emitc::PointerType>(adaptor.getMemref().getType());
    if (!pointerType) return failure();

    Type elementType = op.getMemRefType().getElementType();
    if (pointerType.getPointee() != elementType ||
        !isa<FloatType, IntegerType>(elementType))
      return failure();

    SmallVector<Value> indices =
        flattenIndices(rewriter, op.getLoc(), op.getMemRefType().getShape(),
                       adaptor.getIndices());
    auto subscript = emitc::SubscriptOp::create(
        rewriter, op.getLoc(), emitc::LValueType::get(elementType),
        adaptor.getMemref(), indices);
    auto loaded = emitc::LoadOp::create(rewriter, op.getLoc(), elementType,
                                        subscript.getResult());
    rewriter.replaceOp(op, loaded);
    return success();
  }
};

// memref.collapse_shape / memref.expand_shape of a primitive buffer. A
// contiguous row-major buffer is a flat pointer in both shapes, so the reshape
// is the pointer itself. This relies on every pattern that produces such a
// pointer from an offset layout (e.g. ConvertSubViewToPointer) having applied
// the offset already.
template <typename ReshapeOp>
struct ConvertReshapePointer : public OpConversionPattern<ReshapeOp> {
  using OpConversionPattern<ReshapeOp>::OpConversionPattern;
  LogicalResult matchAndRewrite(
      ReshapeOp op, typename ReshapeOp::Adaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    auto pointerType = dyn_cast<emitc::PointerType>(adaptor.getSrc().getType());
    Type resultType =
        this->getTypeConverter()->convertType(op.getResult().getType());
    if (!pointerType || resultType != pointerType)
      return rewriter.notifyMatchFailure(op, "not a flat primitive pointer");
    rewriter.replaceOp(op, adaptor.getSrc());
    return success();
  }
};

// memref.dealloc of a payload -> `v = T();`, releasing the device buffer at
// last use instead of at scope exit (peak memory would otherwise be the sum
// of all intermediates). `v = {}` does not compile: the constructors are
// explicit.
struct EraseDealloc : public OpConversionPattern<mlir::memref::DeallocOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(
      mlir::memref::DeallocOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    Type memTy = adaptor.getMemref().getType();
    if (isPayloadArray(memTy)) {
      auto array = cast<emitc::ArrayType>(memTy);
      if (array.getRank() == 1)
        elementLoop(
            rewriter, op.getLoc(), array.getShape()[0],
            "{}[_i] = " +
                cast<OpaqueType>(array.getElementType()).getValue().str() +
                "();",
            ValueRange{adaptor.getMemref()});
      rewriter.eraseOp(op);
      return success();
    }
    if (auto l = dyn_cast<emitc::LValueType>(memTy)) {
      if (auto opaque = dyn_cast<emitc::OpaqueType>(l.getValueType())) {
        std::string reset = "{} = " + opaque.getValue().str() + "();";
        VerbatimOp::create(rewriter, op.getLoc(), reset,
                           ValueRange{adaptor.getMemref()});
      }
      // Other lvalues are scope-bound values with nothing to free.
      rewriter.eraseOp(op);
      return success();
    }
    // A primitive heap buffer.
    if (isa<emitc::PointerType>(memTy)) {
      emitc::CallOpaqueOp::create(rewriter, op.getLoc(), TypeRange{}, "free",
                                  ValueRange{adaptor.getMemref()});
      rewriter.eraseOp(op);
      return success();
    }
    return failure();
  }
};

// memref.load on a payload buffer -> `base[i...]`, kept as an lvalue
// (payloads are move-only).
struct ConvertLoadArray : public OpConversionPattern<mlir::memref::LoadOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(
      mlir::memref::LoadOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    Type baseTy = adaptor.getMemref().getType();
    if (!isa<emitc::LValueType>(baseTy) && !isPayloadArray(baseTy))
      return failure();
    Type elt =
        getTypeConverter()->convertType(op.getMemRefType().getElementType());
    if (!elt) return failure();
    // A rank-0 payload memref converts to the element lvalue itself.
    if (adaptor.getIndices().empty()) {
      if (isa<emitc::OpaqueType>(elt)) {
        rewriter.replaceOp(op, adaptor.getMemref());
        return success();
      }
      return failure();
    }
    auto sub = emitc::SubscriptOp::create(
        rewriter, op.getLoc(), emitc::LValueType::get(elt), adaptor.getMemref(),
        adaptor.getIndices());
    if (isa<emitc::OpaqueType>(elt)) {
      rewriter.replaceOp(op, sub.getResult());  // payload: lvalue, no copy
      return success();
    }
    auto loaded =
        emitc::LoadOp::create(rewriter, op.getLoc(), elt, sub.getResult());
    rewriter.replaceOp(op, loaded);
    return success();
  }
};

// Look through the materialization cast the driver inserts between an
// `lvalue<opaque T>` producer and an `opaque T` use.
static Value unwrapSingleUnrealizedCast(Value v) {
  if (auto cast = v.getDefiningOp<mlir::UnrealizedConversionCastOp>();
      cast && cast.getInputs().size() == 1 &&
      isa<emitc::LValueType>(cast.getInputs()[0].getType()))
    return cast.getInputs()[0];
  return v;
}

// True for a cheddar element type that is moved, not copied, out of a dead
// temporary: the payloads, prepared transforms and the owning setup handles.
bool isMoveOnlyElement(Type elementType) {
  return !opaqueBufferElementName(elementType).empty() ||
         !owningHandleTypeName(elementType).empty();
}

// A copy whose source is a temporary allocated in the same block and never
// used again (its deallocation aside). Nothing can observe the temporary
// after the copy, so transferring its storage is indistinguishable from
// copying it.
bool isCopyFromDeadLocal(mlir::memref::CopyOp copy) {
  if (copy.getSource() == copy.getTarget()) return false;
  auto alloc = copy.getSource().getDefiningOp<mlir::memref::AllocOp>();
  if (!alloc || alloc->getBlock() != copy->getBlock()) return false;
  for (Operation* user : alloc->getUsers()) {
    if (user == copy || isa<mlir::memref::DeallocOp>(user)) continue;
    // Anything that could hand out an alias of the temporary (a view, a
    // buffer-typed result, a region terminator yielding it) disqualifies
    // it.
    if (isa<ViewLikeOpInterface>(user) ||
        user->hasTrait<OpTrait::IsTerminator>() ||
        llvm::any_of(user->getResultTypes(),
                     [](Type t) { return isa<BaseMemRefType>(t); }))
      return false;
    Operation* ancestor = copy->getBlock()->findAncestorOpInBlock(*user);
    if (!ancestor || !ancestor->isBeforeInBlock(copy)) return false;
  }
  return true;
}

// A copy out of a dead local temporary moves instead: `dst =
// std::move(tmp)`. This is the shape One-Shot Bufferize leaves when a value
// needed a fresh buffer (its destination was still live) and is then placed
// into the result.
struct MoveCopyFromDeadLocal
    : public OpConversionPattern<mlir::memref::CopyOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(
      mlir::memref::CopyOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    auto sourceType = cast<MemRefType>(op.getSource().getType());
    if (!isMoveOnlyElement(sourceType.getElementType()) ||
        !isCopyFromDeadLocal(op))
      return failure();
    Value dst = adaptor.getTarget();
    Value src = adaptor.getSource();
    if (isPayloadArray(dst.getType())) {
      auto array = cast<emitc::ArrayType>(dst.getType());
      if (array.getRank() != 1)
        return rewriter.notifyMatchFailure(op, "expected a rank-1 array");
      markDestination(
          elementLoop(rewriter, op.getLoc(), array.getShape()[0],
                      "{}[_i] = std::move({}[_i]);", ValueRange{dst, src}),
          0);
    } else {
      markDestination(
          VerbatimOp::create(rewriter, op.getLoc(), "{} = std::move({});",
                             ValueRange{dst, src}),
          0);
    }
    rewriter.eraseOp(op);
    return success();
  }
};

// Any other payload copy is a real copy: ciphertexts use CHEDDAR's deep
// copy, the other payload types have none.
struct ConvertPayloadCopy : public OpConversionPattern<mlir::memref::CopyOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(
      mlir::memref::CopyOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    auto sourceType = cast<MemRefType>(op.getSource().getType());
    Type elementType = sourceType.getElementType();
    if (opaqueBufferElementName(elementType).empty()) return failure();
    if (op.getSource() == op.getTarget()) {
      rewriter.eraseOp(op);
      return success();
    }
    if (!isa<cheddar::CiphertextType>(elementType))
      return op.emitOpError("no deep copy for ") << elementType;
    if (sourceType.getRank() > 1)
      return op.emitOpError("cannot copy a payload buffer of rank > 1");

    Value context;
    if (auto function = op->getParentOfType<func::FuncOp>()) {
      for (BlockArgument argument : function.getArguments()) {
        auto kind = function.getArgAttrOfType<StringAttr>(
            argument.getArgNumber(), cheddar::kSupportArgAttrName);
        if (kind &&
            (kind.getValue() == cheddar::ContextType::getMnemonic() ||
             kind.getValue() == cheddar::BootContextType::getMnemonic())) {
          context = argument;
          break;
        }
      }
    }
    if (!context)
      return op.emitOpError(
          "cannot deep-copy a Cheddar ciphertext without a context "
          "argument");

    if (sourceType.getRank() == 1) {
      markDestination(
          elementLoop(
              rewriter, op.getLoc(), sourceType.getShape()[0],
              "{}->Copy({}[_i], {}[_i]);",
              ValueRange{context, adaptor.getTarget(), adaptor.getSource()}),
          1);
    } else {
      emitOutParamCall(rewriter, op.getLoc(), context, "Copy",
                       adaptor.getTarget(), ValueRange{adaptor.getSource()});
    }
    rewriter.eraseOp(op);
    return success();
  }
};

// memref.store: assign through the flat pointer (primitive) or into the
// element lvalue (payload).
struct ConvertStoreArray : public OpConversionPattern<mlir::memref::StoreOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(
      mlir::memref::StoreOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    Type baseTy = adaptor.getMemref().getType();
    bool isPointer = isa<emitc::PointerType>(baseTy);
    if (!isPointer && !isa<emitc::LValueType>(baseTy) &&
        !isPayloadArray(baseTy))
      return failure();
    Type elt =
        getTypeConverter()->convertType(op.getMemRefType().getElementType());
    if (!elt) return failure();
    // Rank-0: the payload lvalue itself; a primitive pointer still
    // subscripts.
    if (!isPointer && adaptor.getIndices().empty()) {
      if (isa<emitc::LValueType>(baseTy) && isa<emitc::OpaqueType>(elt)) {
        markDestination(
            VerbatimOp::create(
                rewriter, op.getLoc(), "{} = {};",
                ValueRange{adaptor.getMemref(),
                           unwrapSingleUnrealizedCast(adaptor.getValue())}),
            0);
        rewriter.eraseOp(op);
        return success();
      }
      return failure();
    }
    SmallVector<Value> indices =
        isPointer ? flattenIndices(rewriter, op.getLoc(),
                                   op.getMemRefType().getShape(),
                                   adaptor.getIndices())
                  : SmallVector<Value>(adaptor.getIndices().begin(),
                                       adaptor.getIndices().end());
    auto sub = emitc::SubscriptOp::create(rewriter, op.getLoc(),
                                          emitc::LValueType::get(elt),
                                          adaptor.getMemref(), indices);
    if (isa<emitc::OpaqueType>(elt)) {
      markDestination(
          VerbatimOp::create(
              rewriter, op.getLoc(), "{} = {};",
              ValueRange{sub.getResult(),
                         unwrapSingleUnrealizedCast(adaptor.getValue())}),
          0);
    } else {
      emitc::AssignOp::create(rewriter, op.getLoc(), sub.getResult(),
                              adaptor.getValue());
    }
    rewriter.eraseOp(op);
    return success();
  }
};

// memref.subview selecting one element of a payload array -> `base[o...]`.
struct ConvertSubViewSubscript
    : public OpConversionPattern<mlir::memref::SubViewOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(
      mlir::memref::SubViewOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    Value base = adaptor.getSource();
    if (!isPayloadArray(base.getType())) return failure();
    Type resultTy = getTypeConverter()->convertType(op.getType());
    if (!isa_and_present<emitc::LValueType>(resultTy))
      return rewriter.notifyMatchFailure(
          op, "payload subview must select a single element");
    for (int64_t stride : op.getStaticStrides())
      if (stride != 1)
        return rewriter.notifyMatchFailure(op, "expected unit strides");
    auto sizeT = emitc::SizeTType::get(getContext());
    SmallVector<Value> idx;
    unsigned dynCursor = 0;
    for (OpFoldResult offset : op.getMixedOffsets()) {
      if (isa<Value>(offset)) {
        idx.push_back(adaptor.getOffsets()[dynCursor++]);
      } else {
        int64_t o = cast<IntegerAttr>(cast<Attribute>(offset)).getInt();
        idx.push_back(emitc::LiteralOp::create(rewriter, op.getLoc(), sizeT,
                                               std::to_string(o)));
      }
    }
    rewriter.replaceOp(op, emitc::SubscriptOp::create(rewriter, op.getLoc(),
                                                      resultTy, base, idx));
    return success();
  }
};

// memref.cast between layouts of the same payload buffer is a no-op in C++.
struct ConvertPayloadCast : public OpConversionPattern<mlir::memref::CastOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(
      mlir::memref::CastOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    auto resTy = dyn_cast<MemRefType>(op.getType());
    if (!resTy || !isa<cheddar::CiphertextType, cheddar::PlaintextType,
                       cheddar::ConstantType>(resTy.getElementType()))
      return failure();
    rewriter.replaceOp(op, adaptor.getSource());
    return success();
  }
};

// memref.subview producing a contiguous cleartext slice -> pointer
// arithmetic using the source memref's actual static strides.
struct ConvertSubViewToPointer
    : public OpConversionPattern<mlir::memref::SubViewOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(
      mlir::memref::SubViewOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    Value base = adaptor.getSource();
    auto pointerTy = dyn_cast<emitc::PointerType>(base.getType());
    Type elementType = pointerTy ? pointerTy.getPointee() : Type{};
    if (!isa_and_present<FloatType, IntegerType>(elementType)) return failure();
    auto resultType = cast<MemRefType>(op.getType());
    if (!memref::isStaticShapeAndContiguousRowMajor(resultType))
      return rewriter.notifyMatchFailure(op,
                                         "float subview must be contiguous");
    auto offsets = op.getStaticOffsets();
    auto sourceType = op.getSourceType();
    if (static_cast<int64_t>(offsets.size()) != sourceType.getRank())
      return failure();
    for (int64_t o : offsets)
      if (ShapedType::isDynamic(o)) return failure();
    SmallVector<int64_t> sourceStrides;
    int64_t sourceOffset;
    if (failed(sourceType.getStridesAndOffset(sourceStrides, sourceOffset)) ||
        sourceOffset != 0 ||
        llvm::is_contained(sourceStrides, ShapedType::kDynamic))
      return failure();
    int64_t linearOffset = 0;
    for (int64_t i = 0; i < sourceType.getRank(); ++i)
      linearOffset += offsets[i] * sourceStrides[i];
    if (linearOffset == 0) {
      rewriter.replaceOp(op, base);
      return success();
    }
    auto literal = emitc::LiteralOp::create(
        rewriter, op.getLoc(),
        emitc::OpaqueType::get(getContext(), "std::ptrdiff_t"),
        std::to_string(linearOffset));
    auto offset = emitc::AddOp::create(
        rewriter, op.getLoc(), TypeRange{base.getType()}, base, literal);
    rewriter.replaceOp(op, offset.getResult());
    return success();
  }
};

// memref.copy between flat primitive pointers -> an element-wise loop.
struct ConvertMemRefCopyPrimitive
    : public OpConversionPattern<mlir::memref::CopyOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(
      mlir::memref::CopyOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    Value src = adaptor.getSource();
    Value tgt = adaptor.getTarget();
    auto primitiveOperand = [](Value v) -> bool {
      if (auto p = dyn_cast<emitc::PointerType>(v.getType()))
        return isa<FloatType, IntegerType>(p.getPointee());
      return false;
    };
    if (!primitiveOperand(src) || !primitiveOperand(tgt) ||
        src.getType() != tgt.getType())
      return failure();
    auto sourceType = cast<MemRefType>(op.getSource().getType());
    if (!sourceType.hasStaticShape())
      return rewriter.notifyMatchFailure(
          op, "primitive copy requires static shape");
    int64_t n = numElements(sourceType.getShape());
    // Flat pointers, so a result out-param target is valid too.
    Value tgtPtr = addressOfFirstElement(rewriter, op.getLoc(), tgt);
    Value srcPtr = addressOfFirstElement(rewriter, op.getLoc(), src);
    std::string fmt = "for (size_t _i = 0; _i < " + std::to_string(n) +
                      "; ++_i) ({})[_i] = ({})[_i];";
    markDestination(VerbatimOp::create(rewriter, op.getLoc(), fmt,
                                       ValueRange{tgtPtr, srcPtr}),
                    0);
    rewriter.eraseOp(op);
    return success();
  }
};

bool isPositiveZeroSplat(Attribute attr) {
  auto elements = dyn_cast_if_present<ElementsAttr>(attr);
  if (!elements || !elements.isSplat()) return false;

  Attribute splat = elements.getSplatValue<Attribute>();
  if (auto floatAttr = dyn_cast<FloatAttr>(splat))
    return floatAttr.getValue().isPosZero();
  if (auto intAttr = dyn_cast<IntegerAttr>(splat))
    return intAttr.getValue().isZero();
  return false;
}

// Upstream ConvertGlobal, minus its rejection of the `alignment` attribute
// that bufferized constants carry; the global is C-array storage behind the
// flat pointer handle.
struct ConvertGlobalDropAlign
    : public OpConversionPattern<mlir::memref::GlobalOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(
      mlir::memref::GlobalOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    MemRefType type = op.getType();
    if (!type.hasStaticShape() ||
        !isa<FloatType, IntegerType>(type.getElementType()))
      return failure();
    Type storageType = type.getRank() == 0
                           ? type.getElementType()
                           : Type(emitc::ArrayType::get(type.getShape(),
                                                        type.getElementType()));
    auto vis = SymbolTable::getSymbolVisibility(op);
    if (vis != SymbolTable::Visibility::Public &&
        vis != SymbolTable::Visibility::Private)
      return failure();
    bool staticSpecifier = vis == SymbolTable::Visibility::Private;
    Attribute initialValue = adaptor.getInitialValueAttr();
    if (auto resource =
            dyn_cast_if_present<DenseResourceElementsAttr>(initialValue)) {
      initialValue = DenseElementsAttr::getFromRawBuffer(resource.getType(),
                                                         resource.getData());
    }
    if (type.getRank() == 0) {
      if (!op.getInitialValue()) return failure();
      auto elements = dyn_cast<ElementsAttr>(*op.getInitialValue());
      if (!elements) return failure();
      initialValue = elements.getSplatValue<Attribute>();
    }
    if (isa_and_present<UnitAttr>(initialValue)) initialValue = {};
    // Static storage is zero-initialized: drop a positive-zero splat
    // initializer.
    if (staticSpecifier && isPositiveZeroSplat(initialValue)) initialValue = {};
    // Non-const: the memref handle is a non-const pointer.
    auto global = emitc::GlobalOp::create(
        rewriter, op.getLoc(), adaptor.getSymName(),
        /*sym_visibility=*/StringAttr{}, storageType, initialValue,
        /*externSpecifier=*/!staticSpecifier, staticSpecifier,
        /*constSpecifier=*/false);
    rewriter.replaceOp(op, global);
    return success();
  }
};

// memref.get_global -> pointer to the global's first element.
struct ConvertGetGlobalPointer
    : public OpConversionPattern<mlir::memref::GetGlobalOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(
      mlir::memref::GetGlobalOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    MemRefType type = op.getType();
    if (!type.hasStaticShape() ||
        !isa<FloatType, IntegerType>(type.getElementType()))
      return failure();
    auto pointerType = dyn_cast_if_present<emitc::PointerType>(
        getTypeConverter()->convertType(type));
    if (!pointerType || pointerType.getPointee() != type.getElementType())
      return failure();
    if (type.getRank() == 0) {
      auto lvalueType = emitc::LValueType::get(type.getElementType());
      Value global = emitc::GetGlobalOp::create(
          rewriter, op.getLoc(), lvalueType, adaptor.getNameAttr());
      rewriter.replaceOp(op, emitc::AddressOfOp::create(rewriter, op.getLoc(),
                                                        pointerType, global));
      return success();
    }
    auto arrayType =
        emitc::ArrayType::get(type.getShape(), type.getElementType());
    Value global = emitc::GetGlobalOp::create(rewriter, op.getLoc(), arrayType,
                                              adaptor.getNameAttr());
    rewriter.replaceOp(op,
                       addressOfFirstElement(rewriter, op.getLoc(), global));
    return success();
  }
};

//===----------------------------------------------------------------------===//
// ConvertToEmitC dialect interface
//===----------------------------------------------------------------------===//

// Legality, type conversions and patterns for `--convert-to-emitc`.
struct CheddarToEmitCDialectInterface : public ConvertToEmitCPatternInterface {
  CheddarToEmitCDialectInterface(Dialect* dialect)
      : ConvertToEmitCPatternInterface(dialect) {}

  void populateConvertToEmitCConversionPatterns(
      ConversionTarget& target, TypeConverter& typeConverter,
      RewritePatternSet& patterns,
      std::optional<bool> /*lowerToCpp*/) const final {
    MLIRContext* ctx = patterns.getContext();
    addCheddarEmitCTypeConversions(typeConverter, ctx);

    // Keep func.func; convert only its signature (checking body legality
    // here would be circular).
    populateFunctionOpInterfaceTypeConversionPattern<func::FuncOp>(
        patterns, typeConverter);
    target.addDynamicallyLegalOp<func::FuncOp>(
        [&typeConverter](func::FuncOp op) {
          return typeConverter.isSignatureLegal(op.getFunctionType());
        });
    populateReturnOpTypeConversionPattern(patterns, typeConverter);
    target.addDynamicallyLegalOp<func::ReturnOp>(
        [&typeConverter](func::ReturnOp op) {
          return typeConverter.isLegal(op);
        });
    populateCallOpTypeConversionPattern(patterns, typeConverter);
    target.addDynamicallyLegalOp<func::CallOp>(
        [&typeConverter](func::CallOp op) {
          // __heir_debug_* calls are rewritten by ConvertDebugCall.
          return !isDebugPort(op.getCallee()) && typeConverter.isLegal(op);
        });
    patterns.add<ConvertDebugCall>(typeConverter, ctx, /*benefit=*/2);

    target.addIllegalDialect<cheddar::CheddarDialect>();
    target.addIllegalDialect<arith::ArithDialect>();
    target.addDynamicallyLegalDialect<mlir::memref::MemRefDialect>(
        [&typeConverter](Operation* op) { return typeConverter.isLegal(op); });
    // memref.global has no operands/results, so isLegal() would always
    // pass.
    target.addIllegalOp<mlir::memref::GlobalOp>();
    target.addIllegalOp<preprocessing::LoadResourceOp>();

    // Stock MemRefToEmitC patterns at default benefit; ours below win at 2.
    mlir::populateMemRefToEmitCConversionPatterns(patterns, typeConverter);

    patterns.add<
        ConvertAllocLocal, EraseDealloc, ConvertLoadPointer, ConvertLoadArray,
        ConvertStoreArray, ConvertMemRefCopyPrimitive, ConvertSubViewSubscript,
        ConvertSubViewToPointer, ConvertPayloadCast, ConvertGlobalDropAlign,
        ConvertGetGlobalPointer, ConvertLoadResource,
        ConvertReshapePointer<mlir::memref::CollapseShapeOp>,
        ConvertReshapePointer<mlir::memref::ExpandShapeOp>>(typeConverter, ctx,
                                                            /*benefit=*/2);
    patterns.add<ConvertPayloadCopy>(typeConverter, ctx, /*benefit=*/3);
    patterns.add<MoveCopyFromDeadLocal>(typeConverter, ctx, /*benefit=*/4);

    patterns.add<
        ConvertMakeParameter, ConvertPrepareRotKey, ConvertCreateBootContext,
        ConvertPrepareBootstrap, ConvertPrepareBootstrapContext, ConvertEncode,
        ConvertEncodeConstant, ConvertDecode, ConvertHRot, ConvertHRotAdd,
        ConvertHConj, ConvertHConjAdd, ConvertLinearTransform,
        ConvertPrepareLinearTransform, ConvertApplyPreparedLinearTransform,
        ConvertEvalPoly, ConvertPrepareMaxPool, ConvertPrepareMaxPool2d,
        ConvertApplyPreparedMaxPool, ConvertPrepareLinearTransformKeys,
        ConvertGetEvkMap, ConvertCreateUserInterface, ConvertOutputRingEncoder,
        ConvertRingSwitch, ConvertOutputRingDecrypt>(typeConverter, ctx);
    patterns.add<ConvertMapKeyedRelinearize<cheddar::RelinearizeOp>>(
        typeConverter, ctx, "Relinearize");
    patterns.add<ConvertMapKeyedRelinearize<cheddar::RelinearizeRescaleOp>>(
        typeConverter, ctx, "RelinearizeRescale");
    patterns.add<ConvertMapKeyedRelinearize<cheddar::HMultOp>>(typeConverter,
                                                               ctx, "HMult");
    patterns.add<ConvertRuntimeAccessor<cheddar::GetEncoderOp>>(
        typeConverter, ctx, "heir::getEncoder");
    patterns.add<ConvertRuntimeAccessor<cheddar::GetMultKeyOp>>(
        typeConverter, ctx, "heir::multiplicationKey");
    patterns.add<ConvertSetupAssign<cheddar::CreateContextOp>>(
        typeConverter, ctx, "Context<word>::Create");
    patterns.add<ConvertSetupAssign<cheddar::CreateClientContextOp>>(
        typeConverter, ctx, "ClientContext<word>::Create");

    auto addDps = [&](StringRef name, auto opTag,
                      std::function<std::string(decltype(opTag))> extra =
                          nullptr) {
      using Op = decltype(opTag);
      patterns.add<OutParamDpsPattern<Op>>(typeConverter, ctx, name, extra);
    };
    addDps("Add", cheddar::AddOp{});
    addDps("Sub", cheddar::SubOp{});
    addDps("Mult", cheddar::MultOp{});
    addDps("Add", cheddar::AddPlainOp{});
    addDps("Sub", cheddar::SubPlainOp{});
    addDps("Mult", cheddar::MultPlainOp{});
    addDps("Add", cheddar::AddConstOp{});
    addDps("Mult", cheddar::MultConstOp{});
    addDps("Neg", cheddar::NegOp{});
    addDps("Rescale", cheddar::RescaleOp{});
    addDps("Relinearize", cheddar::RelinearizeOp{});
    addDps("RelinearizeRescale", cheddar::RelinearizeRescaleOp{});
    addDps("Encrypt", cheddar::EncryptOp{});
    addDps("Decrypt", cheddar::DecryptOp{});
    addDps("MadUnsafe", cheddar::MadUnsafeOp{});
    addDps("Boot", cheddar::BootOp{});
    addDps("LevelDown", cheddar::LevelDownOp{}, [](cheddar::LevelDownOp op) {
      return intLit(op.getTargetLevelAttr());
    });
    addDps("HMult", cheddar::HMultOp{}, [](cheddar::HMultOp op) {
      return op.getRescale() ? std::string("true") : std::string("false");
    });
  }
};

//===----------------------------------------------------------------------===//
// cheddar-emitc-boundary pass
//===----------------------------------------------------------------------===//

// Scalar payload argument: `T&` (written) / `const T&` (read-only). Payload
// array argument: stays an `emitc.array` of `T` (printed `T name[N]`) when
// written, becomes an `emitc.array` of `const T` when read-only. The
// non-copyable handle types (Encoder, EvkMap, EvaluationKey) are `const T&`.
// array argument: stays an `emitc.array` (printed `T name[N]`) when
// written; a read-only rank-1 one becomes `const T* const` (an
// `emitc.opaque` may not end in `*`, and `emitc.ptr` cannot carry const).
Type referenceArgType(MLIRContext* ctx, Type converted, bool written) {
  if (isPayloadArray(converted)) {
    if (written) return {};
    auto array = cast<emitc::ArrayType>(converted);
    return emitc::ArrayType::get(
        array.getShape(),
        OpaqueType::get(
            ctx,
            "const " +
                cast<OpaqueType>(array.getElementType()).getValue().str()));
  }
  if (auto l = dyn_cast<emitc::LValueType>(converted)) {
    auto o = dyn_cast<emitc::OpaqueType>(l.getValueType());
    if (!o) return {};
    std::string base = o.getValue().str();
    return OpaqueType::get(ctx,
                           written ? (base + "&") : ("const " + base + "&"));
  }
  return {};
}

// Is `root` (or a subscript/cast of it) a marked destination, or passed to
// a written callee argument?
bool valueWrittenAsDest(
    Value root,
    const llvm::StringMap<SmallVector<bool>>& writtenFunctionArguments) {
  SmallVector<Value> worklist{root};
  llvm::DenseSet<Value> visited;
  while (!worklist.empty()) {
    Value value = worklist.pop_back_val();
    if (!visited.insert(value).second) continue;
    for (OpOperand& use : value.getUses()) {
      Operation* owner = use.getOwner();
      unsigned operandNumber = use.getOperandNumber();
      if (getDestinationOperand(owner) == operandNumber) return true;
      if (auto call = dyn_cast<func::CallOp>(owner)) {
        auto it = writtenFunctionArguments.find(call.getCallee());
        if (it != writtenFunctionArguments.end() &&
            operandNumber < it->second.size() && it->second[operandNumber])
          return true;
      }
      if (auto subscript = dyn_cast<emitc::SubscriptOp>(owner);
          subscript && operandNumber == 0)
        worklist.push_back(subscript.getResult());
      if (auto cast = dyn_cast<UnrealizedConversionCastOp>(owner);
          cast && cast->getNumResults() == 1)
        worklist.push_back(cast->getResult(0));
    }
  }
  return false;
}

struct CheddarEmitCBoundary
    : public impl::CheddarEmitCBoundaryBase<CheddarEmitCBoundary> {
  using CheddarEmitCBoundaryBase::CheddarEmitCBoundaryBase;

  void runOnOperation() override {
    auto* ctx = &getContext();
    ModuleOp module = getOperation();

    // Standard headers used by the emitted C++.
    OpBuilder b(ctx);
    b.setInsertionPointToStart(module.getBody());
    for (StringRef header :
         {"array", "cmath", "cstdlib", "fstream", "utility", "vector"})
      emitc::IncludeOp::create(b, module.getLoc(), header,
                               /*isStandardInclude=*/true);

    // Erase the external `__heir_debug_*` declarations: their calls were
    // rewritten and the Cpp emitter cannot print a bodyless func.func.
    SmallVector<func::FuncOp> debugDecls;
    getOperation()->walk([&](func::FuncOp fn) {
      if (fn.isExternal() && isDebugPort(fn.getName()))
        debugDecls.push_back(fn);
    });
    for (func::FuncOp fn : debugDecls) fn.erase();

    // Written arguments: seeded from `bufferize.result`, closed over call
    // edges.
    llvm::StringMap<SmallVector<bool>> writtenFunctionArguments;
    getOperation()->walk([&](func::FuncOp fn) {
      if (fn.isExternal()) return;
      SmallVector<bool> written(fn.getNumArguments(), false);
      for (unsigned i = 0; i < fn.getNumArguments(); ++i)
        written[i] = static_cast<bool>(fn.getArgAttr(i, "bufferize.result"));
      writtenFunctionArguments[fn.getName()] = std::move(written);
    });
    bool changedWritten;
    do {
      changedWritten = false;
      getOperation()->walk([&](func::FuncOp fn) {
        if (fn.isExternal()) return;
        SmallVector<bool>& written = writtenFunctionArguments[fn.getName()];
        for (unsigned i = 0; i < fn.getNumArguments(); ++i) {
          if (written[i]) continue;
          if (valueWrittenAsDest(fn.getArgument(i), writtenFunctionArguments)) {
            written[i] = true;
            changedWritten = true;
          }
        }
      });
    } while (changedWritten);

    // Payload lvalue arguments -> C++ references, mutable iff written.
    llvm::StringSet<> refified;
    getOperation()->walk([&](func::FuncOp fn) {
      if (fn.isExternal()) return;
      Block& entry = fn.getBody().front();
      SmallVector<Type> inputs(fn.getFunctionType().getInputs().begin(),
                               fn.getFunctionType().getInputs().end());
      bool changed = false;
      for (unsigned i = 0; i < inputs.size(); ++i) {
        bool written = writtenFunctionArguments[fn.getName()][i];
        Type ref = referenceArgType(ctx, inputs[i], written);
        if (!ref) continue;
        inputs[i] = ref;
        entry.getArgument(i).setType(ref);
        // Subscripts of a re-typed array argument yield its (const) element.
        if (auto array = dyn_cast<emitc::ArrayType>(ref))
          for (Operation* user : entry.getArgument(i).getUsers())
            if (auto subscript = dyn_cast<emitc::SubscriptOp>(user))
              subscript.getResult().setType(
                  emitc::LValueType::get(array.getElementType()));
        changed = true;
      }
      if (changed) {
        fn.setType(
            FunctionType::get(ctx, inputs, fn.getFunctionType().getResults()));
        refified.insert(fn.getName());
      }
    });

    // Calls to re-typed callees no longer type-check as func.call.
    SmallVector<func::CallOp> callsToRewrite;
    getOperation()->walk([&](func::CallOp call) {
      if (refified.contains(call.getCallee())) callsToRewrite.push_back(call);
    });
    for (func::CallOp call : callsToRewrite) {
      OpBuilder b(call);
      auto rewritten = CallOpaqueOp::create(
          b, call.getLoc(), call.getResultTypes(),
          b.getStringAttr(call.getCallee()), /*args=*/ArrayAttr{},
          /*templateArgs=*/ArrayAttr{}, call.getOperands());
      call.replaceAllUsesWith(rewritten.getResults());
      call.erase();
    }

    getOperation()->walk(
        [](Operation* op) { op->removeAttr(kDestinationOperandAttr); });

    // Strip leftover tensor_ext.* boundary metadata (references the
    // unregistered tensor_ext dialect, which mlir-to-cpp can't parse).
    getOperation()->walk([](func::FuncOp fn) {
      auto stripTensorExt =
          [](DictionaryAttr d) -> std::optional<SmallVector<NamedAttribute>> {
        if (!d) return std::nullopt;
        SmallVector<NamedAttribute> kept;
        for (NamedAttribute a : d)
          if (!a.getName().strref().starts_with("tensor_ext."))
            kept.push_back(a);
        if (kept.size() == d.size()) return std::nullopt;
        return kept;
      };
      for (unsigned i = 0, e = fn.getNumArguments(); i < e; ++i)
        if (auto kept = stripTensorExt(fn.getArgAttrDict(i)))
          fn.setArgAttrs(i, *kept);
      for (unsigned i = 0, e = fn.getNumResults(); i < e; ++i)
        if (auto kept = stripTensorExt(fn.getResultAttrDict(i)))
          fn.setResultAttrs(i, *kept);
    });
  }
};

}  // namespace

FailureOr<std::string> outputRingLiteral(Operation* op, int64_t logDegree,
                                         bool escapeBraces) {
  std::string fields = std::to_string(logDegree);
  if (op->getParentOfType<ModuleOp>()->hasAttr(
          cheddar::kRingProfilesAttrName)) {
    cheddar::RingProfileAttr profile = cheddar::getRingProfile(op, logDegree);
    if (!profile)
      return op->emitOpError()
             << "the module's ring profiles have none for logN " << logDegree;
    fields += ", " + std::to_string(profile.getHammingWeight()) + ", " +
              floatLit(profile.getMaxLogPq());
  }
  return std::string("::heir::cyclops::OutputRing{") +
         (escapeBraces ? "{" : "") + fields + "}";
}

void registerCheddarConvertToEmitCInterface(DialectRegistry& registry) {
  registry.addExtension(
      +[](MLIRContext* ctx, cheddar::CheddarDialect* dialect) {
        dialect->addInterfaces<CheddarToEmitCDialectInterface>();
      });
}

}  // namespace mlir::heir
