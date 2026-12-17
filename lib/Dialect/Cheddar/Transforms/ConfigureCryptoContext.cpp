#include "lib/Dialect/Cheddar/Transforms/ConfigureCryptoContext.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>

#include "lib/Analysis/RotationAnalysis/RotationAnalysis.h"
#include "lib/Dialect/CKKS/IR/CKKSAttributes.h"
#include "lib/Dialect/CKKS/IR/CKKSDialect.h"
#include "lib/Dialect/Cheddar/IR/CheddarAttributes.h"
#include "lib/Dialect/Cheddar/IR/CheddarOps.h"
#include "lib/Dialect/Cheddar/IR/CheddarTypes.h"
#include "lib/Dialect/ModuleAttributes.h"
#include "lib/Utils/TransformUtils.h"
#include "llvm/include/llvm/ADT/DenseMap.h"              // from @llvm-project
#include "llvm/include/llvm/ADT/STLExtras.h"             // from @llvm-project
#include "llvm/include/llvm/ADT/SmallVector.h"           // from @llvm-project
#include "mlir/include/mlir/Dialect/Func/IR/FuncOps.h"   // from @llvm-project
#include "mlir/include/mlir/Dialect/Tensor/IR/Tensor.h"  // from @llvm-project
#include "mlir/include/mlir/IR/Builders.h"               // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinAttributes.h"      // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinOps.h"             // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypes.h"           // from @llvm-project
#include "mlir/include/mlir/IR/SymbolTable.h"            // from @llvm-project
#include "mlir/include/mlir/Pass/PassManager.h"          // from @llvm-project
#include "mlir/include/mlir/Transforms/Passes.h"         // from @llvm-project

namespace mlir::heir::cheddar {

#define GEN_PASS_DEF_CHEDDARCONFIGURECRYPTOCONTEXT
#include "lib/Dialect/Cheddar/Transforms/ConfigureCryptoContext.h.inc"

namespace {

// scale-snu CHEDDAR's pinned BootParameter consumes eight levels in EvalMod:
// ceil(log2(31 minimax coefficients)) + three double-angle steps. Its
// BootContext requires Parameter::default_encryption_level_ to equal the
// resulting SlotToCoeff start level.
constexpr int64_t kBootstrapEvalModLevels = 8;
constexpr int64_t kMinBootstrapSlots = 256;
// Reserve eight bits between the message and q0 to keep the sine-based
// EvalMod approximation accurate on normalized bootstrap inputs. Parameter
// generation supplies at least 50-bit CtS/EvalMod primes so rounding noise
// remains small when the message is scaled back up after the bootstrap.
constexpr int64_t kGeneratedChainLogMessageRatio = 8;

struct LinearTransformKeyShape {
  DenseI32ArrayAttr indices;
  int64_t width;
  int64_t level;
  int64_t bs;
  int64_t gs;
};

SmallVector<LinearTransformKeyShape> collectLinearTransformKeyShapes(
    ModuleOp moduleOp) {
  SmallVector<LinearTransformKeyShape> shapes;
  llvm::SmallDenseSet<std::tuple<Attribute, int64_t, int64_t, int64_t, int64_t>>
      seen;
  auto record = [&](DenseI32ArrayAttr indices, int64_t width, int64_t level,
                    int64_t bs, int64_t gs) {
    if (!seen.insert({indices, width, level, bs, gs}).second) return;
    shapes.push_back({indices, width, level, bs, gs});
  };
  moduleOp->walk([&](Operation* op) {
    if (auto transform = dyn_cast<LinearTransformOp>(op)) {
      auto diagonals = cast<ShapedType>(transform.getDiagonals().getType());
      record(transform.getDiagonalIndicesAttr(), diagonals.getDimSize(1),
             transform.getLevel().getInt(), transform.getBs().getInt(),
             transform.getGs().getInt());
    } else if (auto prepare = dyn_cast<PrepareLinearTransformOp>(op)) {
      record(prepare.getDiagonalIndicesAttr(), prepare.getWidth().getInt(),
             prepare.getLevel().getInt(), prepare.getBs().getInt(),
             prepare.getGs().getInt());
    }
  });
  return shapes;
}

// One distinct prepared max pool, for Cyclops' MaxPool and MaxPool2d key
// planners (see kMaxPoolKeysAttrName).
SmallVector<DictionaryAttr> collectMaxPoolKeyShapes(ModuleOp moduleOp) {
  SmallVector<DictionaryAttr> shapes;
  llvm::SmallDenseSet<Attribute> seen;
  moduleOp->walk([&](PrepareMaxPool2dOp op) {
    Builder b(op.getContext());
    auto shape = b.getDictionaryAttr({
        b.getNamedAttr(kMaxPoolKindFieldName, b.getStringAttr(kMaxPool2dKind)),
        b.getNamedAttr("num_slots", op.getNumSlotsAttr()),
        b.getNamedAttr("channels", op.getChannelsAttr()),
        b.getNamedAttr("height", op.getHeightAttr()),
        b.getNamedAttr("width", op.getWidthAttr()),
        b.getNamedAttr("kernel_height", op.getKernelHeightAttr()),
        b.getNamedAttr("kernel_width", op.getKernelWidthAttr()),
        b.getNamedAttr("stride", op.getStrideAttr()),
        b.getNamedAttr("padding", op.getPaddingAttr()),
        b.getNamedAttr("dilation", op.getDilationAttr()),
        b.getNamedAttr("value_bound", op.getValueBoundAttr()),
        b.getNamedAttr("level", op.getLevelAttr()),
        b.getNamedAttr("level_consumption", op.getLevelConsumptionAttr()),
    });
    if (seen.insert(shape).second) shapes.push_back(shape);
  });
  moduleOp->walk([&](PrepareMaxPoolOp op) {
    Builder b(op.getContext());
    auto shape = b.getDictionaryAttr({
        b.getNamedAttr(kMaxPoolKindFieldName, b.getStringAttr(kMaxPoolKind)),
        b.getNamedAttr("num_slots", op.getNumSlotsAttr()),
        b.getNamedAttr("input_length", op.getInputLengthAttr()),
        b.getNamedAttr("window_size", op.getWindowSizeAttr()),
        b.getNamedAttr("stride", op.getStrideAttr()),
        b.getNamedAttr("dilation", op.getDilationAttr()),
        b.getNamedAttr("ceil_mode", op.getCeilModeAttr()),
        b.getNamedAttr("value_bound", op.getValueBoundAttr()),
        b.getNamedAttr("level", op.getLevelAttr()),
        b.getNamedAttr("level_consumption", op.getLevelConsumptionAttr()),
    });
    if (seen.insert(shape).second) shapes.push_back(shape);
  });
  return shapes;
}

// The levels the program relinearizes at, for the Cyclops client's key
// request: the ops keyed by the evaluation-key map and the levels a polynomial
// evaluation descends through.
SmallVector<int64_t> collectMultiplicationKeyLevels(ModuleOp moduleOp) {
  llvm::SmallDenseSet<int64_t> levels;
  auto record = [&](IntegerAttr level) {
    if (level) levels.insert(level.getInt());
  };
  moduleOp->walk([&](Operation* op) {
    if (auto relin = dyn_cast<RelinearizeOp>(op)) {
      record(relin.getLevelAttr());
    } else if (auto relin = dyn_cast<RelinearizeRescaleOp>(op)) {
      record(relin.getLevelAttr());
    } else if (auto mult = dyn_cast<HMultOp>(op)) {
      record(mult.getLevelAttr());
    } else if (auto poly = dyn_cast<EvalPolyOp>(op)) {
      if (IntegerAttr top = poly.getLevelAttr())
        for (int64_t level =
                 top.getInt() - poly.getLevelConsumption().getInt() + 1;
             level <= top.getInt(); ++level)
          if (level >= 0) levels.insert(level);
    }
  });
  SmallVector<int64_t> sorted(levels.begin(), levels.end());
  llvm::sort(sorted);
  return sorted;
}

// Build setup and key-generation functions in destination-passing tensor form:
//   %p   = cheddar.make_parameter ...
//   %ctx = cheddar.create_context %p, %ctx_init
//   return %ctx
//
//   %ui0 = cheddar.create_user_interface %ctx, %ui_init
//   %ui1 = cheddar.prepare_rot_key %ui0 {distance, maxLevel}   // per distance
//   return %ctx, %uiN
// The parameter set describes the runtime Parameter; the rotation distances
// come from the shared RotationAnalysis (the same way the lattigo and openfhe
// backends discover which keys to generate). The two tensor results become
// owning context/user_interface out-params during Cheddar bufferization, and
// the cheddar-to-emitc boundary re-types them to owning smart-pointer
// references.
// When the program bootstraps (`bootstrap` is set), the generated configure
// builds a BootContext (and runs the one-time bootstrap precompute + rotation
// key request) instead of a plain Context: the entry then takes a
// `!cheddar.boot_context`. `bootstrapNumSlots` is the number of slots used to
// prepare the bootstrap.
void buildConfigureFuncs(ModuleOp moduleOp, func::FuncOp entry,
                         ParameterSetAttr parameterSet,
                         ArrayRef<std::pair<int64_t, int64_t>> rotationKeys,
                         BootstrapConfigAttr bootstrap,
                         int64_t bootstrapNumSlots, bool useCyclopsRuntime,
                         ArrayRef<LinearTransformKeyShape> transformShapes,
                         ArrayRef<DictionaryAttr> maxPoolShapes) {
  MLIRContext* ctx = moduleOp.getContext();
  bool bootstraps = bootstrap != nullptr;

  OpBuilder builder(ctx);
  builder.setInsertionPointToEnd(moduleOp.getBody());
  Location loc = entry.getLoc();

  // Bootstrapping programs hand back an owning BootContext; others a Context.
  Type ctxElt = bootstraps ? Type(BootContextType::get(ctx))
                           : Type(ContextType::get(ctx));
  auto ctxTensor = RankedTensorType::get({}, ctxElt);
  auto uiTensor = RankedTensorType::get({}, UserInterfaceType::get(ctx));
  auto roleAttr = builder.getDictionaryAttr({builder.getNamedAttr(
      kClientHelperFuncName, builder.getStringAttr(entry.getSymName()))});

  std::string setupName = (entry.getSymName() + "__setup").str();
  auto setupType = FunctionType::get(ctx, {}, {ctxTensor});
  auto setupFunc = func::FuncOp::create(builder, loc, setupName, setupType);
  setupFunc.setPublic();
  setInterfaceRole(setupFunc,
                   useCyclopsRuntime ? kServerSetupRole : kClientSetupRole,
                   roleAttr);

  Block* bodyBlock = setupFunc.addEntryBlock();
  builder.setInsertionPointToStart(bodyBlock);

  auto i64 = [&](int64_t v) { return builder.getI64IntegerAttr(v); };
  Value params = MakeParameterOp::create(builder, loc, ParameterType::get(ctx),
                                         parameterSet)
                     .getParams();
  // Shape-only DPS destinations. Cheddar bufferization connects these to the
  // caller-provided result destinations before One-Shot Bufferize.
  Value ctxInit = tensor::EmptyOp::create(builder, loc, ctxTensor.getShape(),
                                          ctxTensor.getElementType());
  Value context =
      bootstraps
          ? CreateBootContextOp::create(builder, loc, TypeRange{ctxTensor},
                                        params, bootstrap, ctxInit)
                ->getResult(0)
          : CreateContextOp::create(builder, loc, TypeRange{ctxTensor},
                                    ValueRange{params, ctxInit})
                ->getResult(0);
  if (useCyclopsRuntime && bootstraps) {
    context =
        PrepareBootstrapContextOp::create(builder, loc, TypeRange{ctxTensor},
                                          context, i64(bootstrapNumSlots))
            ->getResult(0);
  }
  func::ReturnOp::create(builder, loc, context);

  if (useCyclopsRuntime) {
    setupFunc.setSymName(entry.getSymName().str() + "__server_setup");
    builder.setInsertionPointToEnd(moduleOp.getBody());
    ctxTensor = RankedTensorType::get({}, ClientContextType::get(ctx));
    auto clientSetup = func::FuncOp::create(
        builder, loc, setupName, FunctionType::get(ctx, {}, {ctxTensor}));
    setInterfaceRole(clientSetup, kClientSetupRole, roleAttr);
    builder.setInsertionPointToStart(clientSetup.addEntryBlock());
    Value clientParams = builder.clone(*params.getDefiningOp())->getResult(0);
    Value init = tensor::EmptyOp::create(builder, loc, ctxTensor.getShape(),
                                         ctxTensor.getElementType());
    Value clientContext =
        CreateClientContextOp::create(builder, loc, TypeRange{ctxTensor},
                                      clientParams, init)
            ->getResult(0);
    SmallVector<int64_t> requests;
    for (auto [distance, level] : rotationKeys) {
      requests.push_back(distance);
      requests.push_back(level);
    }
    clientSetup->setAttr(kRotationKeysAttrName,
                         builder.getDenseI64ArrayAttr(requests));
    clientSetup->setAttr(
        kMultiplicationKeysAttrName,
        builder.getDenseI64ArrayAttr(collectMultiplicationKeyLevels(moduleOp)));
    SmallVector<Attribute> shapes;
    for (const LinearTransformKeyShape& shape : transformShapes) {
      shapes.push_back(builder.getDictionaryAttr({
          builder.getNamedAttr("indices", shape.indices),
          builder.getNamedAttr("width", i64(shape.width)),
          builder.getNamedAttr("level", i64(shape.level)),
          builder.getNamedAttr("bs", i64(shape.bs)),
          builder.getNamedAttr("gs", i64(shape.gs)),
      }));
    }
    clientSetup->setAttr(kLinearTransformKeysAttrName,
                         builder.getArrayAttr(shapes));
    if (!maxPoolShapes.empty())
      clientSetup->setAttr(kMaxPoolKeysAttrName,
                           builder.getArrayAttr(SmallVector<Attribute>(
                               maxPoolShapes.begin(), maxPoolShapes.end())));
    SmallVector<int64_t> outputRings;
    moduleOp->walk([&](RingSwitchOp op) {
      int64_t logDegree = op.getRingLogDegree();
      if (!llvm::is_contained(outputRings, logDegree))
        outputRings.push_back(logDegree);
    });
    if (!outputRings.empty()) {
      llvm::sort(outputRings);
      clientSetup->setAttr(kOutputRingLogDegreesAttrName,
                           builder.getDenseI64ArrayAttr(outputRings));
    }
    if (bootstraps) {
      clientSetup->setAttr(kBootstrapSlotsAttrName, i64(bootstrapNumSlots));
      clientSetup->setAttr(kBootstrapConfigAttrName, bootstrap);
    }
    func::ReturnOp::create(builder, loc, clientContext);
  }

  builder.setInsertionPointToEnd(moduleOp.getBody());
  std::string keygenName = (entry.getSymName() + "__keygen").str();
  // The Cyclops keygen also takes the optional seed to derive secrets from.
  SmallVector<Type> keygenInputs{ctxTensor};
  if (useCyclopsRuntime) keygenInputs.push_back(SecretSeedType::get(ctx));
  auto keygenType = FunctionType::get(ctx, keygenInputs, {ctxTensor, uiTensor});
  auto keygenFunc = func::FuncOp::create(builder, loc, keygenName, keygenType);
  keygenFunc.setPublic();
  setInterfaceRole(keygenFunc, kClientKeygenRole, roleAttr);
  bodyBlock = keygenFunc.addEntryBlock();
  builder.setInsertionPointToStart(bodyBlock);
  context = keygenFunc.getArgument(0);
  Value secretSeed = useCyclopsRuntime ? keygenFunc.getArgument(1) : Value();
  Value uiInit = tensor::EmptyOp::create(builder, loc, uiTensor.getShape(),
                                         uiTensor.getElementType());
  Value ui = CreateUserInterfaceOp::create(builder, loc, TypeRange{uiTensor},
                                           context, secretSeed, uiInit)
                 ->getResult(0);
  // With the Cyclops runtime the client derives the complete compiled key
  // request from setup metadata, so this lowered keygen prepares nothing here.
  if (!useCyclopsRuntime) {
    for (auto [distance, level] : rotationKeys)
      ui = PrepareRotKeyOp::create(builder, loc, TypeRange{uiTensor}, Value(),
                                   ui, i64(distance), i64(level))
               ->getResult(0);
    // A runtime-planned transform contributes no distances above; ask the
    // runtime instead, once per distinct transform shape.
    for (const LinearTransformKeyShape& shape : transformShapes) {
      if (shape.bs != 0 || shape.gs != 0) continue;
      ui = PrepareLinearTransformKeysOp::create(
               builder, loc, TypeRange{uiTensor}, context, ui, shape.indices,
               i64(shape.width), i64(shape.level))
               ->getResult(0);
    }
  }
  if (bootstraps && !useCyclopsRuntime) {
    auto prepare = PrepareBootstrapOp::create(
        builder, loc, TypeRange{ctxTensor, uiTensor}, context, ui,
        i64(bootstrapNumSlots),
        useCyclopsRuntime ? builder.getUnitAttr() : UnitAttr{});
    context = prepare->getResult(0);
    ui = prepare->getResult(1);
  }
  func::ReturnOp::create(builder, loc, ValueRange{context, ui});

  if (useCyclopsRuntime) return;

  // Keep the combined setup and key-generation entry point.
  builder.setInsertionPointToEnd(moduleOp.getBody());
  auto configureType = FunctionType::get(ctx, {}, {ctxTensor, uiTensor});
  std::string configureName = (entry.getSymName() + "__configure").str();
  auto configureFunc =
      func::FuncOp::create(builder, loc, configureName, configureType);
  configureFunc.setPublic();
  bodyBlock = configureFunc.addEntryBlock();
  builder.setInsertionPointToStart(bodyBlock);
  auto setupCall = func::CallOp::create(builder, loc, setupFunc, ValueRange{});
  auto keygenCall =
      func::CallOp::create(builder, loc, keygenFunc, setupCall.getResult(0));
  func::ReturnOp::create(builder, loc, keygenCall.getResults());
}

// LWE debug lowering previously added secret-key arguments. Cyclops callbacks
// no longer use them. Remove only unused keys, preserving the public entry's
// logical arguments (RemoveDeadValues skips public functions).
LogicalResult dropUnusedDebugKeys(ModuleOp module) {
  bool changed = true;
  while (changed) {
    changed = false;
    for (auto function : module.getOps<func::FuncOp>()) {
      if (function.isExternal()) continue;
      for (unsigned i = function.getNumArguments(); i-- > 0;) {
        BlockArgument argument = function.getArgument(i);
        if (!argument.use_empty() ||
            !isa<UserInterfaceType>(argument.getType()))
          continue;
        module.walk([&](func::CallOp call) {
          if (call.getCallee() == function.getSymName()) call->eraseOperand(i);
        });
        if (failed(function.eraseArgument(i))) return failure();
        changed = true;
      }
    }
  }
  return success();
}

}  // namespace

struct CheddarConfigureCryptoContext
    : public impl::CheddarConfigureCryptoContextBase<
          CheddarConfigureCryptoContext> {
  using CheddarConfigureCryptoContextBase::CheddarConfigureCryptoContextBase;

  // The runtime parameters of a module whose chain was generated by HEIR: the
  // CKKS Q primes are the main primes, one per level, and the P primes the
  // aux pool. A bootstrapping program pins fresh encryptions below the chain
  // top (the boot-circuit primes sit above it) and sets the secret-key
  // hamming weights CHEDDAR's BootContext requires.
  FailureOr<ParameterSetAttr> parameterSetFromSchemeParam(
      func::FuncOp entry, ckks::SchemeParamAttr schemeParam, bool bootstraps,
      BootstrapConfigAttr& bootstrap) {
    MLIRContext* ctx = &getContext();
    DenseI64ArrayAttr Q = schemeParam.getQ();
    DenseI64ArrayAttr P = schemeParam.getP();
    if (!Q || Q.size() == 0 || !P || P.size() == 0) {
      entry->getParentOfType<ModuleOp>().emitError(
          "CHEDDAR context configuration requires non-empty CKKS Q and P "
          "modulus chains");
      return failure();
    }
    std::optional<int64_t> defaultEncLevel;
    std::optional<int64_t> denseHammingWeight;
    std::optional<int64_t> sparseHammingWeight;
    if (bootstraps) {
      int64_t bootNumCts = numCtsLevels;
      int64_t bootNumStc = numStcLevels;
      auto moduleOp = entry->getParentOfType<ModuleOp>();
      if (auto attr =
              moduleOp->getAttrOfType<IntegerAttr>("cheddar.boot.num_cts"))
        bootNumCts = attr.getInt();
      if (auto attr =
              moduleOp->getAttrOfType<IntegerAttr>("cheddar.boot.num_stc"))
        bootNumStc = attr.getInt();
      if (bootNumCts < 0 || bootNumStc < 0) {
        entry.emitOpError(
            "CHEDDAR bootstrap CtS and StC level counts must be non-negative");
        return failure();
      }
      defaultEncLevel = static_cast<int64_t>(Q.size()) - 1 - bootNumCts -
                        kBootstrapEvalModLevels;
      int64_t bootstrapEndLevel = *defaultEncLevel - bootNumStc;
      if (*defaultEncLevel < 0 || bootstrapEndLevel < 0) {
        entry.emitOpError()
            << "CHEDDAR bootstrap modulus chain is too short: " << Q.size()
            << " Q primes cannot cover " << bootNumCts << " CtS + "
            << kBootstrapEvalModLevels << " EvalMod + " << bootNumStc
            << " StC levels";
        return failure();
      }
      denseHammingWeight = int64_t{1} << (schemeParam.getLogN() - 1);
      sparseHammingWeight = 32;
      int64_t ratio = logMessageRatio < 0 ? kGeneratedChainLogMessageRatio
                                          : logMessageRatio;
      bootstrap = BootstrapConfigAttr::get(ctx, bootNumCts, bootNumStc,
                                           kBootstrapEvalModLevels, ratio,
                                           EvalModAttr());
    }
    return ParameterSetAttr::get(
        ctx, schemeParam.getLogN(), schemeParam.getLogDefaultScale(), Q, P,
        /*terminalPrimes=*/DenseI64ArrayAttr(),
        /*levelConfig=*/DenseI64ArrayAttr(),
        /*wordBits=*/std::nullopt, defaultEncLevel,
        /*additionalBase=*/DenseI64ArrayAttr(), /*defaultNumAux=*/std::nullopt,
        /*levelSpecificKs=*/BoolAttr(), /*maxKeySwitchAux=*/std::nullopt,
        /*maxLogPq=*/FloatAttr(), denseHammingWeight, sparseHammingWeight);
  }

  // The runtime parameters of a module whose chain was imported from a
  // CHEDDAR parameter file (see generate-param-ckks): the file's layout is
  // taken as is; only the message headroom may be overridden by the option.
  FailureOr<ParameterSetAttr> parameterSetFromModule(
      func::FuncOp entry, ParameterSetAttr parameterSet, bool bootstraps,
      BootstrapConfigAttr& bootstrap) {
    // scale-snu's Parameter has no key-switching policy setters, and its
    // BootParameter takes no EvalMod approximation.
    if (!useCyclopsRuntime &&
        (parameterSet.getDefaultNumAux() || parameterSet.getLevelSpecificKs() ||
         parameterSet.getMaxKeySwitchAux() || parameterSet.getMaxLogPq() ||
         (bootstrap && bootstrap.getEvalMod()))) {
      entry.emitOpError(
          "a Cyclops parameter set requires the Cyclops runtime "
          "(use-cyclops-runtime=true)");
      return failure();
    }
    if (!bootstraps) {
      bootstrap = nullptr;
      return parameterSet;
    }
    if (!bootstrap) {
      entry.emitOpError(
          "program bootstraps, but the parameter set carries no bootstrap "
          "chain");
      return failure();
    }
    if (!useCyclopsRuntime &&
        bootstrap.getNumEvalModLevels() != kBootstrapEvalModLevels) {
      entry.emitOpError() << "scale-snu CHEDDAR's EvalMod consumes "
                          << kBootstrapEvalModLevels
                          << " levels, but the parameter set reserves "
                          << bootstrap.getNumEvalModLevels();
      return failure();
    }
    // The bootstrap lands SlotToCoeff's levels below where SlotToCoeff
    // starts. scale-snu's BootContext requires the default encryption level
    // to be that start; Cyclops' accepts any level in between.
    int64_t stcStart = parameterSet.getMaxLevel() -
                       bootstrap.getNumCtsLevels() -
                       bootstrap.getNumEvalModLevels();
    int64_t endLevel = stcStart - bootstrap.getNumStcLevels();
    int64_t defaultLevel = parameterSet.getDefaultEncryptionLevelOrDefault();
    if (useCyclopsRuntime ? (defaultLevel < endLevel || defaultLevel > stcStart)
                          : defaultLevel != stcStart) {
      entry.emitOpError() << "the default encryption level " << defaultLevel
                          << " does not fit the bootstrap, whose SlotToCoeff "
                             "runs from level "
                          << stcStart << " down to level " << endLevel;
      return failure();
    }
    if (logMessageRatio >= 0)
      bootstrap = BootstrapConfigAttr::get(
          &getContext(), bootstrap.getNumCtsLevels(),
          bootstrap.getNumStcLevels(), bootstrap.getNumEvalModLevels(),
          logMessageRatio, bootstrap.getEvalMod());
    return parameterSet;
  }

  void runOnOperation() override {
    auto moduleOp = cast<ModuleOp>(getOperation());
    MLIRContext* ctx = &getContext();

    // RotationAnalysis requires -sccp to have propagated constants so the
    // rotation indices are statically detectable (mirrors the lattigo/openfhe
    // configure passes).
    OpPassManager pipeline("builtin.module");
    pipeline.addPass(createSCCPPass());
    pipeline.addPass(createCanonicalizerPass());
    if (failed(runPipeline(pipeline, moduleOp))) {
      signalPassFailure();
      return;
    }

    auto schemeParamAttr = moduleOp->getAttrOfType<ckks::SchemeParamAttr>(
        ckks::CKKSDialect::kSchemeParamAttrName);
    auto importedParameterSet =
        moduleOp->getAttrOfType<ParameterSetAttr>(kParameterSetAttrName);
    if (!schemeParamAttr && !importedParameterSet) return;

    auto entry = detectEntryFunction(moduleOp, entryFunction);
    if (!entry) {
      signalPassFailure();
      return;
    }
    for (StringRef suffix :
         {"__setup", "__server_setup", "__keygen", "__configure"}) {
      std::string functionName = (entry.getSymName() + suffix).str();
      if (moduleOp.lookupSymbol<func::FuncOp>(functionName)) {
        entry.emitOpError()
            << "configuration function @" << functionName << " already exists";
        signalPassFailure();
        return;
      }
    }

    RotationAnalysis rotationAnalysis;
    if (failed(rotationAnalysis.run(moduleOp))) {
      entry.emitOpError("failed to compute static rotation indices");
      signalPassFailure();
      return;
    }
    bool bootstraps = false;
    // A max pool bootstraps its comparisons internally.
    moduleOp.walk([&](Operation* op) {
      if (isa<BootOp, ApplyPreparedMaxPoolOp>(op)) bootstraps = true;
    });
    int64_t bootstrapNumSlots = 0;
    if (bootstraps) {
      auto slotsAttr =
          moduleOp->getAttrOfType<IntegerAttr>(kRequestedSlotCountAttrName);
      if (!slotsAttr) {
        entry.emitOpError(
            "bootstrapping program is missing the scheme.requested_slot_count "
            "module attribute needed to configure the boot context");
        signalPassFailure();
        return;
      }
      // EvalSpecialFFT requires at least 256 slots. BootContext supports
      // bootstrapping a smaller ciphertext with a larger prepared transform.
      bootstrapNumSlots = std::max(slotsAttr.getInt(), kMinBootstrapSlots);
    }

    BootstrapConfigAttr bootstrap =
        moduleOp->getAttrOfType<BootstrapConfigAttr>(kBootstrapConfigAttrName);
    FailureOr<ParameterSetAttr> parameterSet =
        importedParameterSet
            ? parameterSetFromModule(entry, importedParameterSet, bootstraps,
                                     bootstrap)
            : parameterSetFromSchemeParam(entry, schemeParamAttr, bootstraps,
                                          bootstrap);
    if (failed(parameterSet)) {
      signalPassFailure();
      return;
    }
    int64_t defaultEncLevel =
        parameterSet->getDefaultEncryptionLevelOrDefault();

    SmallVector<std::pair<int64_t, int64_t>> rotationKeys;
    if (prepareRotationKeysAtUseLevels) {
      WalkResult result = moduleOp.walk([&](RotationOpInterface rotationOp) {
        auto level = rotationOp->getAttrOfType<IntegerAttr>("level");
        if (!level) {
          rotationOp.emitOpError(
              "requires a level attribute when preparing rotation keys at "
              "operation use levels");
          return WalkResult::interrupt();
        }
        for (int64_t distance :
             rotationAnalysis.getRotationIndices(rotationOp)) {
          rotationKeys.emplace_back(distance, level.getInt());
        }
        return WalkResult::advance();
      });
      if (result.wasInterrupted()) {
        signalPassFailure();
        return;
      }
    } else {
      for (int64_t distance : rotationAnalysis.getRotationIndices())
        rotationKeys.emplace_back(distance, defaultEncLevel);
    }
    llvm::sort(rotationKeys, [](const auto& lhs, const auto& rhs) {
      if (lhs.first != rhs.first) return lhs.first < rhs.first;
      return lhs.second > rhs.second;
    });
    rotationKeys.erase(std::unique(rotationKeys.begin(), rotationKeys.end()),
                       rotationKeys.end());

    auto i64Attr = [&](int64_t value) {
      return IntegerAttr::get(IntegerType::get(ctx, 64), value);
    };
    moduleOp->setAttr("cheddar.logN", i64Attr(parameterSet->getLogN()));
    moduleOp->setAttr("cheddar.logDefaultScale",
                      i64Attr(parameterSet->getLogScale()));
    moduleOp->setAttr(kWordBitsAttrName,
                      i64Attr(parameterSet->getWordBitsOrDefault()));
    if (schemeParamAttr) {
      moduleOp->setAttr("cheddar.Q", schemeParamAttr.getQ());
      moduleOp->setAttr("cheddar.P", schemeParamAttr.getP());
    }
    buildConfigureFuncs(moduleOp, entry, *parameterSet, rotationKeys, bootstrap,
                        bootstrapNumSlots, useCyclopsRuntime,
                        collectLinearTransformKeyShapes(moduleOp),
                        collectMaxPoolKeyShapes(moduleOp));

    if (useCyclopsRuntime) {
      if (failed(dropUnusedDebugKeys(moduleOp))) {
        signalPassFailure();
        return;
      }
    }

    moduleOp->removeAttr(ckks::CKKSDialect::kSchemeParamAttrName);
    moduleOp->removeAttr("scheme.ckks");
    moduleOp->removeAttr(kParameterSetAttrName);
    moduleOp->removeAttr(kBootstrapConfigAttrName);
  }
};

}  // namespace mlir::heir::cheddar
