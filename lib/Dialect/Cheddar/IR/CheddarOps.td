#ifndef LIB_DIALECT_CHEDDAR_IR_CHEDDAROPS_TD_
#define LIB_DIALECT_CHEDDAR_IR_CHEDDAROPS_TD_

include "CheddarAttributes.td"
include "CheddarDialect.td"
include "CheddarTypes.td"
include "mlir/IR/OpBase.td"
include "mlir/IR/BuiltinAttributes.td"
include "mlir/Interfaces/DestinationStyleOpInterface.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "lib/Dialect/HEIRInterfaces.td"

class Cheddar_Op<string mnemonic, list<Trait> traits = []> :
        Op<Cheddar_Dialect, mnemonic, traits> {
  let assemblyFormat = [{
    operands attr-dict `:` functional-type(operands, results)
  }];
}

// The CHEDDAR payload types are move-only and the C++ API is destination-passing
// (`ctx->Add(out, a, b)`). To match that, every payload-producing op is modeled
// as a destination-passing-style (DPS) op on builtin tensors: a scalar payload
// is a rank-0 `tensor<!cheddar.X>`, the trailing `$output` operand is the
// destination (init), and the result is tied 1:1 to it. The op is valid both
// in tensor form (one or more results, pre-bufferization) and in buffer form
// (operands are `memref<!cheddar.X>`, zero results, post one-shot-bufferize).
// `getDpsInitsMutable` points at the init operand named by `initName` (the
// `$output` of most ops; `decode` writes `$value`, `mad_unsafe` its
// `$accumulator` for a true in-place update).
class Cheddar_DpsOp<string mnemonic, list<Trait> traits = [],
                    string initName = "Output", int initCount = 1,
                    bit readsInit = 0> :
        Cheddar_Op<mnemonic, traits # [DestinationStyleOpInterface,
            DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let extraClassDeclaration = [{
    ::mlir::MutableOperandRange getDpsInitsMutable() {
      return ::mlir::MutableOperandRange(
          getOperation(), get}] # initName # [{Mutable().getOperandNumber(),
          }] # !cast<string>(initCount) # [{);
    }
    static constexpr bool readsDpsInit() { return }] #
        !if(readsInit, "true", "false") # [{; }
  }];
  // Operand-aware memory effects (linalg-style): only memref operands carry
  // effects, so the tensor form stays value-semantics/side-effect-free (and
  // DCE/CSE-able) while the bufferized memref form reports read/write. The DPS
  // init memref is written; other memref operands are read. This lets the stock
  // ownership-based buffer-deallocation analyze the bufferized cheddar ops and
  // free intermediate GPU buffers at their last use. (Defined out-of-line: the
  // declaration comes from DeclareOpInterfaceMethods<MemoryEffectsOpInterface>.)
  let extraClassDefinition = [{
    void $cppClass::getEffects(::llvm::SmallVectorImpl<
        ::mlir::SideEffects::EffectInstance<::mlir::MemoryEffects::Effect>>
            &effects) {
      for (::mlir::OpOperand &operand : getOperation()->getOpOperands()) {
        if (!::llvm::isa<::mlir::MemRefType>(operand.get().getType()))
          continue;
        bool isInit = isDpsInit(&operand);
        if (!isInit || readsDpsInit())
          effects.emplace_back(::mlir::MemoryEffects::Read::get(), &operand,
                               ::mlir::SideEffects::DefaultResource::get());
        if (isInit)
          effects.emplace_back(::mlir::MemoryEffects::Write::get(), &operand,
                               ::mlir::SideEffects::DefaultResource::get());
      }
    }
  }];
}

class Cheddar_ReadWriteDpsOp<string mnemonic, list<Trait> traits = [],
                             string initName = "Output",
                             int initCount = 1> :
    Cheddar_DpsOp<mnemonic, traits, initName, initCount,
                  /*readsInit=*/1>;

// Payload operands and results are constrained by their cheddar element type.
// `*Like` accepts a tensor or memref (valid pre- and post-bufferization);
// `*Result` is a variadic ranked tensor (present in tensor form, absent in
// buffer form).
def Cheddar_CtLike : TensorOrMemRef<[Cheddar_Ciphertext]>;
def Cheddar_PtLike : TensorOrMemRef<[Cheddar_Plaintext]>;
def Cheddar_ConstLike : TensorOrMemRef<[Cheddar_Constant]>;
def Cheddar_FloatLike : TensorOrMemRef<[AnyFloat, AnyComplex]>;

def Cheddar_CtResult : Variadic<RankedTensorOf<[Cheddar_Ciphertext]>>;
def Cheddar_PtResult : Variadic<RankedTensorOf<[Cheddar_Plaintext]>>;
def Cheddar_ConstResult : Variadic<RankedTensorOf<[Cheddar_Constant]>>;
def Cheddar_LinearTransformLike :
    TensorOrMemRef<[Cheddar_LinearTransform]>;
def Cheddar_LinearTransformResult :
    Variadic<RankedTensorOf<[Cheddar_LinearTransform]>>;
def Cheddar_MaxPoolLike : TensorOrMemRef<[Cheddar_MaxPool]>;
def Cheddar_MaxPoolResult : Variadic<RankedTensorOf<[Cheddar_MaxPool]>>;
def Cheddar_MaxPool2dLike : TensorOrMemRef<[Cheddar_MaxPool2d]>;
def Cheddar_MaxPool2dResult : Variadic<RankedTensorOf<[Cheddar_MaxPool2d]>>;
// A prepared 1-D or 2-D pool, for the apply op only. Each prepare op keeps its
// own type, so that its destination matches the pool that it constructs.
def Cheddar_AnyMaxPoolLike :
    TensorOrMemRef<[Cheddar_MaxPool, Cheddar_MaxPool2d]>;

// Owning setup-handle destinations. The `create_*` setup ops are
// destination-passing like the payload ops: in tensor form they produce an SSA
// result (the owning context / user_interface, consumed downstream) and carry a
// trailing `$output` init operand that is the bufferization destination hint.
// After bufferization the result is a `memref<!cheddar.{context,user_interface}>`
// out-param, which `cheddar-emitc-boundary` re-types to the owning C++
// smart-pointer references
// (`std::shared_ptr<Context<word>>&` / `std::unique_ptr<UserInterface<word>>&`),
// distinguishing them from the borrowed raw-pointer handles the
// compute/encrypt/decrypt funcs take.
def Cheddar_ContextLike : TensorOrMemRef<[Cheddar_Context]>;
def Cheddar_UserInterfaceLike : TensorOrMemRef<[Cheddar_UserInterface]>;
def Cheddar_ContextResult : Variadic<RankedTensorOf<[Cheddar_Context]>>;
def Cheddar_UserInterfaceResult : Variadic<RankedTensorOf<[Cheddar_UserInterface]>>;

// A BootContext is an owning setup handle just like Context (it lowers to
// `std::shared_ptr<BootContext<word>>`); bootstrapping programs create one of
// these instead of a plain Context. `AnyOwningContextLike` accepts either, used
// by ops (e.g. create_user_interface) that work off whichever context the
// program selected.
def Cheddar_BootContextLike : TensorOrMemRef<[Cheddar_BootContext]>;
// The setup/keygen ops run before the context handle is split by kind, so they
// accept either in tensor or memref form.
def Cheddar_AnyContextLike :
    TensorOrMemRef<[Cheddar_Context, Cheddar_BootContext]>;
def Cheddar_BootContextResult : Variadic<RankedTensorOf<[Cheddar_BootContext]>>;
def Cheddar_AnyOwningContextLike :
    TensorOrMemRef<[Cheddar_ClientContext, Cheddar_Context, Cheddar_BootContext]>;

//===----------------------------------------------------------------------===//
// Setup operations
//===----------------------------------------------------------------------===//

def Cheddar_CreateClientContextOp : Cheddar_DpsOp<"create_client_context"> {
  let summary = "Create a Cyclops CPU client context";
  let arguments = (ins Cheddar_Parameter:$params,
      TensorOrMemRef<[Cheddar_ClientContext]>:$output);
  let results = (outs Variadic<RankedTensorOf<[Cheddar_ClientContext]>>:$result);
}

def Cheddar_PrepareBootstrapContextOp :
    Cheddar_ReadWriteDpsOp<"prepare_bootstrap_context", [], "Ctx"> {
  let summary = "Prepare Cyclops bootstrap tables without generating keys";
  let arguments = (ins Cheddar_BootContextLike:$ctx,
                       Builtin_IntegerAttr:$numSlots);
  let results = (outs Cheddar_BootContextResult:$result);
}

def Cheddar_CreateContextOp : Cheddar_DpsOp<"create_context"> {
  let summary = "Create a CHEDDAR context from parameters";
  let description = [{
    Creates a CHEDDAR Context<word> from a Parameter object (DPS). The result is
    the owning context (the main server-side computation engine); `$output` is
    the destination buffer hint. After bufferization the destination is a
    `memref<!cheddar.context>` re-typed to `std::shared_ptr<Context<word>>&` at
    the emitc boundary, so a generated `__configure` hands the context back
    through an out-param: `ctx_out = Context<word>::Create(params)`.
  }];
  let arguments = (ins Cheddar_Parameter:$params, Cheddar_ContextLike:$output);
  let results = (outs Cheddar_ContextResult:$result);
}

def Cheddar_CreateUserInterfaceOp : Cheddar_DpsOp<"create_user_interface"> {
  let summary = "Create a CHEDDAR UserInterface for key gen and encrypt/decrypt";
  let description = [{
    Creates a UserInterface<word> from an owning context (DPS). The result is the
    owning user_interface; `$output` is the destination buffer hint (becomes a
    `std::unique_ptr<UserInterface<word>>&` out-param at the boundary):
    `ui_out = std::make_unique<UserInterface<word>>(ctx)`.

    The optional `$secret_seed` (Cyclops client contexts only) is passed to
    the constructor, which derives the secrets from it when it holds a value.
  }];
  let arguments = (ins Cheddar_AnyOwningContextLike:$ctx,
                       Optional<Cheddar_SecretSeed>:$secret_seed,
                       Cheddar_UserInterfaceLike:$output);
  let results = (outs Cheddar_UserInterfaceResult:$result);
  let hasVerifier = 1;
}

def Cheddar_CreateBootContextOp : Cheddar_DpsOp<"create_boot_context"> {
  let summary = "Create a CHEDDAR bootstrapping context from parameters";
  let description = [{
    Creates a `BootContext<word>` from a Parameter object (DPS), for programs
    that bootstrap. `config` carries the inputs of the runtime's
    `BootParameter`: the CoeffToSlot/SlotToCoeff level budgets, the EvalMod
    depth, the message headroom and the EvalMod approximation (see
    `#cheddar.bootstrap_config`). `$output` is the destination buffer hint;
    after bufferization the result becomes a `memref<!cheddar.boot_context>`
    re-typed to `std::shared_ptr<BootContext<word>>&` at the emitc boundary:
    `ctx_out = BootContext<word>::Create(params, BootParameter(params.max_level_, numCtsLevels, numStcLevels, logMessageRatio[, evalMod]))`.
  }];
  let arguments = (ins
    Cheddar_Parameter:$params,
    Cheddar_BootstrapConfigAttr:$config,
    Cheddar_BootContextLike:$output
  );
  let results = (outs Cheddar_BootContextResult:$result);
}

def Cheddar_PrepareBootstrapOp : Cheddar_ReadWriteDpsOp<
    "prepare_bootstrap", [SameVariadicResultSize], "Ctx", 2> {
  let summary = "Run the one-time bootstrap precompute and rotation-key setup";
  let description = [{
    Performs the one-time bootstrapping preparation on a `!cheddar.boot_context`
    and threads the resulting rotation keys into the UserInterface. Both
    `$ctx` and `$ui` are read-write DPS destinations. Emits the canonical
    CHEDDAR sequence:
      ctx->PrepareEvalMod();
      ctx->PrepareEvalSpecialFFT(numSlots);
      EvkRequest req; ctx->AddRequiredRotations(req, numSlots);
      ui->PrepareRotationKey(req);
    `numSlots` is the number of slots the bootstrap refreshes (full-slot boot
    uses the context's slot count). Must run after the boot context + user
    interface are created and (for programs that also rotate outside boot) after
    the program's own `prepare_rot_key`s, so all keys land in one EvkMap.
    `useCyclopsRuntime` selects Cyclops' two spellings of that sequence: it
    names the homomorphic DFT preparation `PrepareHomomorphicDFT`, and the last
    call names the secret the keys belong to
    (`ui->PrepareRotationKey(req, ctx->NativeSecretId())`); see `prepare_rot_key`.
  }];
  let arguments = (ins
    Cheddar_BootContextLike:$ctx,
    Cheddar_UserInterfaceLike:$ui,
    Builtin_IntegerAttr:$numSlots,
    OptionalAttr<UnitAttr>:$useCyclopsRuntime
  );
  let results = (outs
    Cheddar_BootContextResult:$ctxResult,
    Cheddar_UserInterfaceResult:$uiResult
  );
}

def Cheddar_GetEncoderOp : Cheddar_Op<"get_encoder", [Pure]> {
  let summary = "Get the encoder from a CHEDDAR context";
  let description = [{
    Returns a reference to the context's encoder (context->encoder_). With
    `ringLogDegree`, returns the encoder of the output ring of degree
    2^ringLogDegree that `cheddar.ring_switch` moves results to (Cyclops only).
  }];
  let arguments = (ins
    Cheddar_AnyClientContext:$ctx,
    OptionalAttr<I64Attr>:$ringLogDegree
  );
  let results = (outs Cheddar_Encoder:$encoder);
}

def Cheddar_GetEvkMapOp : Cheddar_Op<"get_evk_map", [Pure]> {
  let summary = "Get the evaluation key map from a UserInterface";
  let description = [{
    Returns the EvkMap from the UserInterface (ui.GetEvkMap()).
  }];
  let arguments = (ins Cheddar_UserInterface:$ui);
  let results = (outs Cheddar_EvkMap:$evkMap);
}

def Cheddar_GetMultKeyOp : Cheddar_Op<"get_mult_key", [Pure]> {
  let summary = "Get the multiplication evaluation key";
  let description = [{
    Returns the multiplication key from an evaluation-key map. A runtime that
    keys evaluation keys by secret looks it up with the context's secret.
  }];
  let arguments = (ins Cheddar_EvkMap:$evkMap, Cheddar_AnyContext:$ctx);
  let results = (outs Cheddar_EvalKey:$key);
}

def Cheddar_PrepareRotKeyOp : Cheddar_ReadWriteDpsOp<
    "prepare_rot_key", [], "Ui"> {
  let summary = "Generate a rotation key for a given distance";
  let description = [{
    Calls `ui->PrepareRotationKey(distance, maxLevel)` to generate a rotation
    key, mutating the UserInterface in place. DPS: `$ui` is the in-place
    destination and the result is the updated UserInterface (threaded to the
    next setup op / the configure return). Must be called before using rotation
    with that distance; `maxLevel` is the maximum ciphertext level at which the
    key will be used.

    Cyclops indexes every evaluation key by the secret it must match, so its
    `PrepareRotationKey` takes that handle and has no two-argument overload.
    The optional `$ctx` operand supplies it (`ctx->NativeSecretId()`), and its
    presence is what selects the Cyclops form.
  }];
  let arguments = (ins
    Optional<Cheddar_AnyContextLike>:$ctx,
    Cheddar_UserInterfaceLike:$ui,
    Builtin_IntegerAttr:$distance,
    Builtin_IntegerAttr:$maxLevel
  );
  let results = (outs Cheddar_UserInterfaceResult:$result);
}

def Cheddar_PrepareLinearTransformKeysOp : Cheddar_ReadWriteDpsOp<
    "prepare_linear_transform_keys", [], "Ui"> {
  let summary = "Generate the rotation keys a linear transform will ask for";
  let description = [{
    Generates the rotation keys that one linear transform shape needs, for a
    runtime that plans its own baby/giant split.

    Cyclops' BSGS planner chooses the split from the matrix's diagonal
    rotations and width alone, and offers no way to pin that choice, so the
    compiler cannot predict which rotations the transform will perform. It can
    ask, though: a `PlaintextMode::kShapeOnly` transform records the BSGS index
    structure and skips every plaintext encoding, so building one over a
    zero-valued matrix with the same diagonal indices and width reproduces the
    real transform's split at negligible cost. `AddRequiredRotations` then
    reports exactly the rotations the real transform will use.

    This runs in key generation, where the UserInterface (and therefore the
    secret) lives; the real transform is built later, in preprocessing, which
    holds only the public key.

    DPS: `$ui` is the in-place destination and the result is the updated
    UserInterface.
  }];
  let arguments = (ins
    Cheddar_AnyContextLike:$ctx,
    Cheddar_UserInterfaceLike:$ui,
    DenseI32ArrayAttr:$diagonal_indices,
    Builtin_IntegerAttr:$width,
    Builtin_IntegerAttr:$level
  );
  let results = (outs Cheddar_UserInterfaceResult:$result);
  let hasVerifier = 1;
}

def Cheddar_MakeParameterOp : Cheddar_Op<"make_parameter", [Pure]> {
  let summary = "Construct a CHEDDAR Parameter from a parameter set";
  let description = [{
    Builds a `cheddar::Parameter<word>` from a `#cheddar.parameter_set`: the
    ring, the base scale, the main/terminal/aux prime pools and the level
    layout, plus the optional key-switching policy and hamming weights the
    runtime exposes as setters. The attribute is the single description of the
    runtime parameters: the emitter prints its constructor call from it and
    `cheddar-plan-evaluation-keys` builds the identical object at compile time
    to plan the evaluation keys. This is the single setup op that produces the
    `!cheddar.parameter` consumed by `cheddar.create_context`, so a generated
    `__configure` is self-contained.
  }];
  let arguments = (ins Cheddar_ParameterSetAttr:$parameterSet);
  let results = (outs Cheddar_Parameter:$params);
  let assemblyFormat = "attr-dict `:` type($params)";
}

//===----------------------------------------------------------------------===//
// Encode / Encrypt / Decrypt operations
//===----------------------------------------------------------------------===//

def Cheddar_EncodeOp : Cheddar_DpsOp<"encode", [PlaintextEncodeOpInterface]> {
  let summary = "Encode a message vector into a CHEDDAR plaintext";
  let description = [{
    Calls encoder.Encode(pt, level, scale, message). The message is a vector
    of complex numbers (or reals). `logScale` preserves HEIR's logarithmic
    scale metadata for future use. `$output` is the destination plaintext.
    `useSlotsApi` selects Cyclops' real-message EncodeSlots(pt, level, scale,
    reals) in place of scale-snu's complex-message Encode.

    Cyclops containers start untagged and every operation that needs a secret
    rejects an untagged one, so a plaintext that will be encrypted must be
    tagged first. The optional `$ctx` operand names that secret
    (`pt.SetSecretId(ctx->NativeSecretId())`, the same tag
    `UserInterface::EncryptMessage` applies), and its presence is what emits
    the tag.
  }];
  let arguments = (ins
    Optional<Cheddar_AnyClientContext>:$ctx,
    Cheddar_Encoder:$encoder,
    Cheddar_FloatLike:$message,
    Cheddar_PtLike:$output,
    Builtin_IntegerAttr:$level,
    OptionalAttr<Builtin_IntegerAttr>:$logScale,
    OptionalAttr<UnitAttr>:$useSlotsApi
  );
  let results = (outs Cheddar_PtResult:$result);
}

def Cheddar_EncodeConstantOp : Cheddar_DpsOp<"encode_constant"> {
  let summary = "Encode a scalar double into a CHEDDAR constant";
  let description = [{
    Calls encoder.EncodeConstant(constant, level, encoder.GetScale(level),
    number).
    The result is in RNS form for efficient ciphertext-scalar ops.
    CHEDDAR derives the exact RNS scale from the target level. `$output` is the
    destination constant.
  }];
  let arguments = (ins
    Cheddar_Encoder:$encoder,
    AnyFloat:$value,
    Cheddar_ConstLike:$output,
    Builtin_IntegerAttr:$level
  );
  let results = (outs Cheddar_ConstResult:$result);
}

def Cheddar_DecodeOp : Cheddar_DpsOp<"decode", [], "Value"> {
  let summary = "Decode a CHEDDAR plaintext back to a message vector";
  let description = [{
    Calls encoder.Decode(message, pt). `value` is the destination buffer the
    decoded message is written into (the DPS init); the DPS interface verifier
    ties it 1:1 to the `decoded` result (same type).
    `useSlotsApi` selects Cyclops' real-message DecodeSlots(reals, pt) in
    place of scale-snu's complex-message Decode. `cyclic` repeats the decoded
    slots to fill `value`, for a plaintext of a smaller output ring that holds
    fewer slots than the message has values (its layout repeats with the
    ring's slot count).
  }];
  let arguments = (ins
    Cheddar_Encoder:$encoder,
    Cheddar_PtLike:$plaintext,
    Cheddar_FloatLike:$value,
    OptionalAttr<UnitAttr>:$useSlotsApi,
    OptionalAttr<UnitAttr>:$cyclic
  );
  let results = (outs Variadic<AnyRankedTensor>:$decoded);
}

def Cheddar_EncryptOp : Cheddar_DpsOp<"encrypt"> {
  let summary = "Encrypt a plaintext into a ciphertext";
  let description = [{
    Calls ui.Encrypt(ct, pt). Test-only operation. `$output` is the destination
    ciphertext.
  }];
  let arguments = (ins
    Cheddar_UserInterface:$ui,
    Cheddar_PtLike:$plaintext,
    Cheddar_CtLike:$output
  );
  let results = (outs Cheddar_CtResult:$result);
}

def Cheddar_DecryptOp : Cheddar_DpsOp<"decrypt"> {
  let summary = "Decrypt a ciphertext into a plaintext";
  let description = [{
    Calls ui.Decrypt(pt, ct). Test-only operation. `$output` is the destination
    plaintext.
  }];
  let arguments = (ins
    Cheddar_UserInterface:$ui,
    Cheddar_CtLike:$ciphertext,
    Cheddar_PtLike:$output
  );
  let results = (outs Cheddar_PtResult:$result);
}

def Cheddar_OutputRingDecryptOp : Cheddar_DpsOp<"output_ring_decrypt"> {
  let summary = "Decrypt a ciphertext of a smaller output ring";
  let description = [{
    Decrypts a ciphertext that `cheddar.ring_switch` moved to the standard
    ring of degree 2^ringLogDegree. The client of that ring is rebuilt from
    `ui`'s secret seed and the output ring's parameters, derived from `ctx`'s
    (Cyclops only). `$output` is the destination plaintext.
  }];
  let arguments = (ins
    Cheddar_AnyClientContext:$ctx,
    Cheddar_UserInterface:$ui,
    Cheddar_CtLike:$ciphertext,
    Cheddar_PtLike:$output,
    I64Attr:$ringLogDegree
  );
  let results = (outs Cheddar_PtResult:$result);
}

//===----------------------------------------------------------------------===//
// Arithmetic operations
//===----------------------------------------------------------------------===//

class Cheddar_BinaryCtCtOp<string mnemonic, list<Trait> traits = []>
    : Cheddar_DpsOp<mnemonic, traits> {
  let arguments = (ins
    Cheddar_AnyContext:$ctx,
    Cheddar_CtLike:$lhs,
    Cheddar_CtLike:$rhs,
    Cheddar_CtLike:$output
  );
  let results = (outs Cheddar_CtResult:$result);
}

def Cheddar_AddOp : Cheddar_BinaryCtCtOp<"add"> {
  let summary = "Add two ciphertexts";
  let description = [{
    Calls context->Add(res, a, b).
  }];
}

def Cheddar_SubOp : Cheddar_BinaryCtCtOp<"sub"> {
  let summary = "Subtract two ciphertexts";
  let description = [{
    Calls context->Sub(res, a, b).
  }];
}

def Cheddar_MultOp : Cheddar_BinaryCtCtOp<"mult", [IncreasesMulDepthOpInterface]> {
  let summary = "Multiply two ciphertexts (tensor product, no relin/rescale)";
  let description = [{
    Calls context->Mult(res, a, b). Produces a degree-3 ciphertext.
    Does NOT include relinearization or rescaling.
  }];
}

def Cheddar_AddPlainOp : Cheddar_DpsOp<"add_plain"> {
  let summary = "Add a plaintext to a ciphertext";
  let arguments = (ins
    Cheddar_AnyContext:$ctx,
    Cheddar_CtLike:$ciphertext,
    Cheddar_PtLike:$plaintext,
    Cheddar_CtLike:$output
  );
  let results = (outs Cheddar_CtResult:$result);
}

def Cheddar_SubPlainOp : Cheddar_DpsOp<"sub_plain"> {
  let summary = "Subtract a plaintext from a ciphertext";
  let arguments = (ins
    Cheddar_AnyContext:$ctx,
    Cheddar_CtLike:$ciphertext,
    Cheddar_PtLike:$plaintext,
    Cheddar_CtLike:$output
  );
  let results = (outs Cheddar_CtResult:$result);
}

def Cheddar_MultPlainOp : Cheddar_DpsOp<"mult_plain"> {
  let summary = "Multiply a ciphertext by a plaintext (no rescale)";
  let arguments = (ins
    Cheddar_AnyContext:$ctx,
    Cheddar_CtLike:$ciphertext,
    Cheddar_PtLike:$plaintext,
    Cheddar_CtLike:$output
  );
  let results = (outs Cheddar_CtResult:$result);
}

def Cheddar_AddConstOp : Cheddar_DpsOp<"add_const"> {
  let summary = "Add a constant to a ciphertext";
  let arguments = (ins
    Cheddar_AnyContext:$ctx,
    Cheddar_CtLike:$ciphertext,
    Cheddar_ConstLike:$constant,
    Cheddar_CtLike:$output
  );
  let results = (outs Cheddar_CtResult:$result);
}

def Cheddar_MultConstOp : Cheddar_DpsOp<"mult_const"> {
  let summary = "Multiply a ciphertext by a constant (no rescale)";
  let arguments = (ins
    Cheddar_AnyContext:$ctx,
    Cheddar_CtLike:$ciphertext,
    Cheddar_ConstLike:$constant,
    Cheddar_CtLike:$output
  );
  let results = (outs Cheddar_CtResult:$result);
}

def Cheddar_NegOp : Cheddar_DpsOp<"neg"> {
  let summary = "Negate a ciphertext";
  let description = [{
    Calls context->Neg(res, a).
  }];
  let arguments = (ins
    Cheddar_AnyContext:$ctx,
    Cheddar_CtLike:$input,
    Cheddar_CtLike:$output
  );
  let results = (outs Cheddar_CtResult:$result);
}

def Cheddar_RescaleOp : Cheddar_DpsOp<"rescale"> {
  let summary = "Rescale a ciphertext (drop one level)";
  let description = [{
    Calls context->Rescale(res, a). Reduces the ciphertext level by 1.
  }];
  let arguments = (ins
    Cheddar_AnyContext:$ctx,
    Cheddar_CtLike:$input,
    Cheddar_CtLike:$output
  );
  let results = (outs Cheddar_CtResult:$result);
}

def Cheddar_LevelDownOp : Cheddar_DpsOp<"level_down"> {
  let summary = "Reduce ciphertext to a target level";
  let description = [{
    Calls context->LevelDown(res, a, target_level).
  }];
  let arguments = (ins
    Cheddar_AnyContext:$ctx,
    Cheddar_CtLike:$input,
    Cheddar_CtLike:$output,
    Builtin_IntegerAttr:$targetLevel
  );
  let results = (outs Cheddar_CtResult:$result);
}

def Cheddar_RingSwitchOp : Cheddar_DpsOp<"ring_switch"> {
  let summary = "Move a ciphertext to a smaller output ring";
  let description = [{
    Moves a ciphertext to the standard ring of degree 2^ringLogDegree, at most
    16 times smaller, with one key switch (Cyclops' SplitToLowerRing, keeping
    coset 0). The output ring has the context's primes and only its level 0;
    the input must be at level 0. The ring-switch key is looked up in
    `evkMap`. Cyclops only.
  }];
  let arguments = (ins
    Cheddar_AnyContext:$ctx,
    Cheddar_CtLike:$input,
    Cheddar_EvkMap:$evkMap,
    Cheddar_CtLike:$output,
    I64Attr:$ringLogDegree
  );
  let results = (outs Cheddar_CtResult:$result);
}

//===----------------------------------------------------------------------===//
// Key-switching operations
//===----------------------------------------------------------------------===//

// Where a relinearization takes its multiplication key from: the runtime's
// one default key (`!cheddar.eval_key`, scale-snu CHEDDAR), or the
// evaluation-key map the Cyclops runtime resolves the key from at the op's
// `level` (a ring whose key-switching budget holds no default key has one key
// per level instead).
def Cheddar_MultKeySource : AnyTypeOf<[Cheddar_EvalKey, Cheddar_EvkMap]>;

def Cheddar_RelinearizeOp : Cheddar_DpsOp<"relinearize"> {
  let summary = "Relinearize a ciphertext (without rescale)";
  let description = [{
    Calls context->Relinearize(res, a, mult_key). With an evaluation-key map
    as `multKey`, the key is looked up for the input's `level`.
  }];
  let arguments = (ins
    Cheddar_AnyContext:$ctx,
    Cheddar_CtLike:$input,
    Cheddar_MultKeySource:$multKey,
    Cheddar_CtLike:$output,
    OptionalAttr<Builtin_IntegerAttr>:$level
  );
  let results = (outs Cheddar_CtResult:$result);
  let hasVerifier = 1;
}

def Cheddar_RelinearizeRescaleOp : Cheddar_DpsOp<"relinearize_rescale"> {
  let summary = "Fused relinearize + rescale";
  let description = [{
    Calls context->RelinearizeRescale(res, a, mult_key). Faster than
    separate Relinearize + Rescale. With an evaluation-key map as `multKey`,
    the key is looked up for the input's `level`.
  }];
  let arguments = (ins
    Cheddar_AnyContext:$ctx,
    Cheddar_CtLike:$input,
    Cheddar_MultKeySource:$multKey,
    Cheddar_CtLike:$output,
    OptionalAttr<Builtin_IntegerAttr>:$level
  );
  let results = (outs Cheddar_CtResult:$result);
  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// Compound (fused) operations -- high-performance GPU kernels
//===----------------------------------------------------------------------===//

def Cheddar_HMultOp : Cheddar_DpsOp<"hmult", [IncreasesMulDepthOpInterface]> {
  let summary = "Fused multiply + relinearize (+ optional rescale)";
  let description = [{
    Calls context->HMult(res, a, b, mult_key, rescale).
    Single fused GPU kernel launch. The `rescale` attribute controls whether
    rescaling is included (default: true). With an evaluation-key map as
    `multKey`, the key is looked up for the operands' `level`.
  }];
  let arguments = (ins
    Cheddar_AnyContext:$ctx,
    Cheddar_CtLike:$lhs,
    Cheddar_CtLike:$rhs,
    Cheddar_MultKeySource:$multKey,
    Cheddar_CtLike:$output,
    DefaultValuedAttr<BoolAttr, "true">:$rescale,
    OptionalAttr<Builtin_IntegerAttr>:$level
  );
  let results = (outs Cheddar_CtResult:$result);
  let hasVerifier = 1;
}

def Cheddar_HRotOp : Cheddar_DpsOp<"hrot", [
  DeclareOpInterfaceMethods<RotationOpInterface>
]> {
  let summary = "Fused key-switch + rotation";
  let description = [{
    Calls context->HRot(res, a, rot_key, distance). The rotation key is looked
    up from the `$evk` EvkMap operand using `distance`.
    `level` is the modulus level at which the rotation executes.
    Single fused GPU kernel. Supports both static and dynamic distances.
  }];
  let arguments = (ins
    Cheddar_AnyContext:$ctx,
    Cheddar_EvkMap:$evk,
    Cheddar_CtLike:$input,
    Cheddar_CtLike:$output,
    Optional<AnySignlessIntegerOrIndex>:$dynamic_distance,
    OptionalAttr<Builtin_IntegerAttr>:$static_distance,
    Builtin_IntegerAttr:$level
  );
  let results = (outs Cheddar_CtResult:$result);
  let hasVerifier = 1;
}

def Cheddar_HRotAddOp : Cheddar_DpsOp<"hrot_add", [
  DeclareOpInterfaceMethods<RotationOpInterface>
]> {
  let summary = "Fused rotation + addition";
  let description = [{
    Computes res = rotate(a, distance) + b in a single fused GPU kernel.
    Calls context->HRotAdd(res, a, b, rot_key, distance). The rotation key
    is looked up from the `$evk` EvkMap operand using `distance`.
    `level` is the modulus level at which the rotation executes.
  }];
  let arguments = (ins
    Cheddar_AnyContext:$ctx,
    Cheddar_EvkMap:$evk,
    Cheddar_CtLike:$input,
    Cheddar_CtLike:$addend,
    Cheddar_CtLike:$output,
    Builtin_IntegerAttr:$distance,
    Builtin_IntegerAttr:$level
  );
  let results = (outs Cheddar_CtResult:$result);
}

def Cheddar_HConjOp : Cheddar_DpsOp<"hconj"> {
  let summary = "Fused key-switch + conjugation";
  let description = [{
    Calls context->HConj(res, a, conj_key). The conjugation key is looked
    up from the `$evk` EvkMap operand.
  }];
  let arguments = (ins
    Cheddar_AnyContext:$ctx,
    Cheddar_EvkMap:$evk,
    Cheddar_CtLike:$input,
    Cheddar_CtLike:$output
  );
  let results = (outs Cheddar_CtResult:$result);
}

def Cheddar_HConjAddOp : Cheddar_DpsOp<"hconj_add"> {
  let summary = "Fused conjugation + addition";
  let description = [{
    Computes res = conj(a) + b in a single fused GPU kernel.
    Calls context->HConjAdd(res, a, b, conj_key). The conjugation key is
    looked up from the `$evk` EvkMap operand.
  }];
  let arguments = (ins
    Cheddar_AnyContext:$ctx,
    Cheddar_EvkMap:$evk,
    Cheddar_CtLike:$input,
    Cheddar_CtLike:$addend,
    Cheddar_CtLike:$output
  );
  let results = (outs Cheddar_CtResult:$result);
}

def Cheddar_MadUnsafeOp : Cheddar_ReadWriteDpsOp<
    "mad_unsafe", [], "Accumulator"> {
  let summary = "Fused multiply-accumulate with constant (no rescale)";
  let description = [{
    Computes res += a * constant (in-place accumulation).
    Calls context->MadUnsafe(res, a, constant). The `$accumulator` operand is
    the in-place destination (the DPS init); the result is tied to it.

    Note: this op would typically be called `mac`,
    the current name reflects the spelling in Cheddar
    (`MadUnsafe`).
  }];
  let arguments = (ins
    Cheddar_AnyContext:$ctx,
    Cheddar_CtLike:$accumulator,
    Cheddar_CtLike:$input,
    Cheddar_ConstLike:$constant
  );
  let results = (outs Cheddar_CtResult:$result);
}

//===----------------------------------------------------------------------===//
// Extension operations (bootstrapping, linear transforms, poly eval)
//===----------------------------------------------------------------------===//

def Cheddar_BootOp : Cheddar_DpsOp<"boot", [ResetsMulDepthOpInterface]> {
  let summary = "Bootstrap a ciphertext";
  let description = [{
    Calls boot_ctx->Boot(res, input, evk_map).
    Refreshes the ciphertext noise budget.

    Requires a `!cheddar.boot_context` (not a plain `!cheddar.context`): `Boot`
    is a BootContext method, so this op statically guarantees the context it
    runs on is a BootContext and the emitter needs no downcast.
  }];
  let arguments = (ins
    Cheddar_BootContext:$ctx,
    Cheddar_CtLike:$input,
    Cheddar_EvkMap:$evkMap,
    Cheddar_CtLike:$output
  );
  let results = (outs Cheddar_CtResult:$result);
}

def Cheddar_LinearTransformOp : Cheddar_DpsOp<"linear_transform", [
  DeclareOpInterfaceMethods<RotationOpInterface>
]> {
  let summary = "Apply a linear transform on a ciphertext";
  let description = [{
    Applies a matrix-vector product using CHEDDAR's LinearTransform extension
    with BSGS optimization and hoisting.

    The `diagonals` input is a 2D tensor where each row is a non-zero diagonal.
    The `diagonal_indices` attribute specifies which diagonal each row
    represents. If `source_row_indices` is present, diagonal
    `diagonal_indices[i]` is read from row `source_row_indices[i]`.
    The `level` attribute specifies the modulus level for the operation.
    `min_ks` selects scale-snu's minimum-key-switch evaluation when the baby-
    and giant-step rotations are complete arithmetic progressions.
    `log_pt_size_per_prime`, when present, is Cyclops' compact plaintext period:
    the encoded diagonals repeat every `2^log_pt_size_per_prime` words per prime,
    so it stores one period instead of a full ring-degree plaintext.

    `bs` and `gs` are both zero when the runtime plans the split itself
    The rotation keys are then requested at key-generation time by
    `cheddar.prepare_linear_transform_keys`, not derived from this op.
  }];
  let arguments = (ins
    Cheddar_AnyContext:$ctx,
    Cheddar_CtLike:$input,
    Cheddar_EvkMap:$evkMap,
    TensorOrMemRef<[AnyFloat]>:$diagonals,
    Cheddar_CtLike:$output,
    DenseI32ArrayAttr:$diagonal_indices,
    OptionalAttr<DenseI32ArrayAttr>:$source_row_indices,
    Builtin_IntegerAttr:$level,
    Builtin_IntegerAttr:$bs,
    Builtin_IntegerAttr:$gs,
    DefaultValuedAttr<BoolAttr, "false">:$min_ks,
    OptionalAttr<Builtin_IntegerAttr>:$log_pt_size_per_prime
  );
  let results = (outs Cheddar_CtResult:$result);
  let hasVerifier = 1;
}

def Cheddar_PrepareLinearTransformOp :
    Cheddar_DpsOp<"prepare_linear_transform", [
      DeclareOpInterfaceMethods<RotationOpInterface>
    ]> {
  let summary = "Compile and encode a reusable linear transform";
  let description = [{
    Packs cleartext diagonals into a StripedMatrix and constructs the scale-snu
    LinearTransform object. This data-independent work belongs in split
    preprocessing and is reused by encrypted evaluation.
    If `source_row_indices` is present, diagonal `diagonal_indices[i]` is read
    from row `source_row_indices[i]`.
    `min_ks` records the key-switch strategy chosen by the source lowering.
    `log_pt_size_per_prime`, when present, is Cyclops' compact plaintext period:
    the encoded diagonals repeat every `2^log_pt_size_per_prime` words per prime,
    so it stores one period instead of a full ring-degree plaintext.

    `bs` and `gs` are both zero when the runtime plans the split itself
    (Cyclops: its BSGS planner owns that choice and offers no way to pin it).
    The rotation keys are then requested at key-generation time by
    `cheddar.prepare_linear_transform_keys`, not derived from this op.
  }];
  let arguments = (ins
    Cheddar_AnyContext:$ctx,
    TensorOrMemRef<[AnyFloat]>:$diagonals,
    Cheddar_LinearTransformLike:$output,
    DenseI32ArrayAttr:$diagonal_indices,
    OptionalAttr<DenseI32ArrayAttr>:$source_row_indices,
    Builtin_IntegerAttr:$width,
    Builtin_IntegerAttr:$level,
    Builtin_IntegerAttr:$bs,
    Builtin_IntegerAttr:$gs,
    DefaultValuedAttr<BoolAttr, "false">:$min_ks,
    OptionalAttr<Builtin_IntegerAttr>:$log_pt_size_per_prime
  );
  let results = (outs Cheddar_LinearTransformResult:$result);
  let hasVerifier = 1;
}

def Cheddar_ApplyPreparedLinearTransformOp :
    Cheddar_DpsOp<"apply_prepared_linear_transform"> {
  let summary = "Evaluate a precompiled linear transform";
  let description = [{
    Applies a LinearTransform prepared by `cheddar.prepare_linear_transform`.
    No diagonal packing or encoding is performed by this operation.
    `min_ks` must match the strategy used to plan keys for the prepared
    transform.
  }];
  let arguments = (ins
    Cheddar_AnyContext:$ctx,
    Cheddar_CtLike:$input,
    Cheddar_EvkMap:$evkMap,
    Cheddar_LinearTransformLike:$transform,
    Cheddar_CtLike:$output,
    DefaultValuedAttr<BoolAttr, "false">:$min_ks
  );
  let results = (outs Cheddar_CtResult:$result);
}

def Cheddar_EvalPolyOp : Cheddar_DpsOp<"eval_poly"> {
  let summary = "Evaluate a polynomial on a ciphertext";
  let description = [{
    Evaluates a polynomial (e.g., Chebyshev approximation) on an encrypted
    input using CHEDDAR's EvalPoly extension.
    `levelConsumption` is copied from the upstream
    `kernel.eval_chebyshev` level interface and drives CHEDDAR's target-scale
    recurrence. `level` is the input's level: the evaluation relinearizes at
    the `levelConsumption` levels below it, which is where the Cyclops runtime
    needs multiplication keys.
  }];
  let arguments = (ins
    Cheddar_AnyContext:$ctx,
    Cheddar_CtLike:$input,
    Cheddar_EvkMap:$evkMap,
    Cheddar_CtLike:$output,
    F64ArrayAttr:$coefficients,
    Builtin_IntegerAttr:$levelConsumption,
    OptionalAttr<UnitAttr>:$selectMultKeyAtUseLevel,
    OptionalAttr<Builtin_IntegerAttr>:$level
  );
  let results = (outs Cheddar_CtResult:$result);
  let hasVerifier = 1;
}

def Cheddar_PrepareMaxPoolOp : Cheddar_DpsOp<"prepare_max_pool"> {
  let summary = "Construct and compile a reusable Cyclops MaxPool";
  let description = [{
    Constructs Cyclops' `MaxPool<word>` (Cyclops runtime only) with a
    `MaxPoolConfig` built from the attributes, compact output, a padding value
    of `-value_bound` and the output level pinned to `level -
    levelConsumption`, and compiles it on the boot context. See
    `kernel.max_pool` for the semantics. The work does not depend on the
    input, so it belongs in split preprocessing, and
    `cheddar.apply_prepared_max_pool` reuses the result.

    `level` is the input level, and `levelConsumption` is the level drop of
    the `kernel.max_pool` level interface: the result of the apply is that many
    levels below the input. The key planner reads both.
  }];
  let arguments = (ins
    Cheddar_BootContext:$ctx,
    Cheddar_MaxPoolLike:$output,
    I64Attr:$num_slots,
    I64Attr:$input_length,
    I64Attr:$window_size,
    I64Attr:$stride,
    I64Attr:$dilation,
    BoolAttr:$ceil_mode,
    F64Attr:$value_bound,
    I64Attr:$level,
    I64Attr:$levelConsumption
  );
  let results = (outs Cheddar_MaxPoolResult:$result);
  let hasVerifier = 1;
}

def Cheddar_PrepareMaxPool2dOp : Cheddar_DpsOp<"prepare_max_pool_2d"> {
  let summary = "Construct and compile a reusable Cyclops MaxPool2d";
  let description = [{
    Constructs Cyclops' `MaxPool2d<word>` (Cyclops runtime only) with a
    `MaxPool2dConfig` built from the attributes, the dense input layout,
    compact output, a padding value of `-value_bound` and the output level
    pinned to `level - levelConsumption`, and compiles it on the boot
    context, as `cheddar.prepare_max_pool` does for a 1-D pool. See
    `kernel.max_pool_2d` for the semantics. `cheddar.apply_prepared_max_pool`
    applies the result.
  }];
  let arguments = (ins
    Cheddar_BootContext:$ctx,
    Cheddar_MaxPool2dLike:$output,
    I64Attr:$num_slots,
    I64Attr:$channels,
    I64Attr:$height,
    I64Attr:$width,
    I64Attr:$kernel_height,
    I64Attr:$kernel_width,
    I64Attr:$stride,
    I64Attr:$padding,
    I64Attr:$dilation,
    F64Attr:$value_bound,
    I64Attr:$level,
    I64Attr:$levelConsumption
  );
  let results = (outs Cheddar_MaxPool2dResult:$result);
  let hasVerifier = 1;
}

def Cheddar_ApplyPreparedMaxPoolOp :
    Cheddar_DpsOp<"apply_prepared_max_pool"> {
  let summary = "Max pool a ciphertext with a prepared Cyclops MaxPool";
  let description = [{
    Calls `MaxPool<word>::EvaluateMax` or `MaxPool2d<word>::EvaluateMax` of a
    pool prepared by `cheddar.prepare_max_pool` or
    `cheddar.prepare_max_pool_2d`. The pool bootstraps its comparisons, so it
    requires a `!cheddar.boot_context`.
  }];
  let arguments = (ins
    Cheddar_BootContext:$ctx,
    Cheddar_CtLike:$input,
    Cheddar_EvkMap:$evkMap,
    Cheddar_AnyMaxPoolLike:$pool,
    Cheddar_CtLike:$output
  );
  let results = (outs Cheddar_CtResult:$result);
}

#endif  // LIB_DIALECT_CHEDDAR_IR_CHEDDAROPS_TD_
