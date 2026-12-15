#ifndef LIB_DIALECT_CHEDDAR_IR_CHEDDARTYPES_TD_
#define LIB_DIALECT_CHEDDAR_IR_CHEDDARTYPES_TD_

include "CheddarDialect.td"

include "lib/Dialect/HEIRInterfaces.td"
include "mlir/IR/BuiltinTypeInterfaces.td"
include "mlir/IR/DialectBase.td"
include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/OpAsmInterface.td"

// A base class for all types in this dialect
class Cheddar_Type<string name, string typeMnemonic, list<Trait> traits = []>
    : TypeDef<Cheddar_Dialect, name,
              traits # [OpAsmTypeInterface, MemRefElementTypeInterface]> {
  let mnemonic = typeMnemonic;
  let genMnemonicAlias = 1;

  string asmName = ?;
  let extraClassDeclaration = [{
    // OpAsmTypeInterface method
    void getAsmName(::mlir::OpAsmSetNameFn setNameFn) const {
      setNameFn("}] # asmName # [{");
    }
  }];
}

// Context types

def Cheddar_ClientContext : Cheddar_Type<"ClientContext", "client_context"> {
  let description = [{Cyclops CPU context for encoding and client operations.}];
  let asmName = "client_ctx";
}

def Cheddar_DebugHandler : Cheddar_Type<"DebugHandler", "debug_handler"> {
  let description = [{Borrowed callback for ciphertext checkpoints.}];
  let asmName = "debug_handler";
}

def Cheddar_Context : Cheddar_Type<"Context", "context"> {
  let description = [{
    This type represents a CHEDDAR Context, the main server-side computation
    engine. Created via Context::Create(param).
  }];
  let asmName = "ctx";
}

def Cheddar_BootContext : Cheddar_Type<"BootContext", "boot_context"> {
  let description = [{
    This type represents a CHEDDAR BootContext: a Context extended with
    bootstrapping support, created via BootContext::Create(param, boot_param).
    A BootContext is-a Context in CHEDDAR, so it is accepted anywhere a Context
    is via the `Cheddar_AnyContext` constraint; only `cheddar.boot` requires it
    specifically (so the emitter can call `BootContext::Boot` with no downcast).
  }];
  let asmName = "boot_ctx";
}

// Most server-side ops run on either a plain Context or a BootContext (the
// latter derives from the former in CHEDDAR). `cheddar.boot` is the exception:
// it requires a Cheddar_BootContext.
def Cheddar_AnyContext : AnyTypeOf<[Cheddar_Context, Cheddar_BootContext]>;
def Cheddar_AnyClientContext :
    AnyTypeOf<[Cheddar_ClientContext, Cheddar_Context, Cheddar_BootContext]>;

def Cheddar_Parameter : Cheddar_Type<"Parameter", "parameter"> {
  let description = [{
    This type represents a CHEDDAR Parameter object, constructed from a JSON
    file or programmatically.
  }];
  let asmName = "param";
}

def Cheddar_Encoder : Cheddar_Type<"Encoder", "encoder"> {
  let description = [{
    This type represents the CHEDDAR Encoder, accessed via context->encoder_.
    Used for encoding/decoding plaintext values.
  }];
  let asmName = "encoder";
}

def Cheddar_UserInterface : Cheddar_Type<"UserInterface", "user_interface"> {
  let description = [{
    This type represents the CHEDDAR UserInterface, used for key generation,
    encryption, and decryption. Note: this is for test purposes only and is
    not security-hardened.
  }];
  let asmName = "ui";
}

def Cheddar_SecretSeed : Cheddar_Type<"SecretSeed", "secret_seed"> {
  let description = [{
    Borrowed optional seed a Cyclops UserInterface derives its secrets from;
    when empty, the secrets are sampled.
  }];
  let asmName = "secret_seed";
}

// Data types

def Cheddar_Ciphertext : Cheddar_Type<"Ciphertext", "ciphertext", [SecretTypeInterface]> {
  let description = [{
    This type represents a CHEDDAR Ciphertext<word>. Move-only, lives on GPU.
  }];
  let asmName = "ct";
}

def Cheddar_Plaintext : Cheddar_Type<"Plaintext", "plaintext"> {
  let description = [{
    This type represents a CHEDDAR Plaintext<word>. Contains an NTT-applied
    encoded message.
  }];
  let asmName = "pt";
}

def Cheddar_Constant : Cheddar_Type<"Constant", "constant"> {
  let description = [{
    This type represents a CHEDDAR Constant<word>. A scalar in RNS form,
    used for efficient ciphertext-scalar operations.
  }];
  let asmName = "const";
}

def Cheddar_LinearTransform :
    Cheddar_Type<"LinearTransform", "linear_transform"> {
  let description = [{
    A reusable scale-snu CHEDDAR LinearTransform object. It owns the encoded
    diagonal plaintexts and is prepared once before encrypted evaluation.
  }];
  let asmName = "lintrans";
}

def Cheddar_MaxPool : Cheddar_Type<"MaxPool", "max_pool"> {
  let description = [{
    A compiled Cyclops `MaxPool<word>` object (Cyclops runtime only). It owns
    the encoded selection matrices of its gather and compaction stages, and is
    prepared once before encrypted evaluation.
  }];
  let asmName = "maxpool";
}

def Cheddar_MaxPool2d : Cheddar_Type<"MaxPool2d", "max_pool_2d"> {
  let description = [{
    A compiled Cyclops `MaxPool2d<word>` object (Cyclops runtime only): the
    one or two MaxPool passes of a 2-D max pool, prepared once before
    encrypted evaluation.
  }];
  let asmName = "maxpool2d";
}

// Key types

def Cheddar_EvalKey : Cheddar_Type<"EvalKey", "eval_key"> {
  let description = [{
    This type represents a single CHEDDAR EvaluationKey<word>.
  }];
  let asmName = "evk";
}

def Cheddar_EvkMap : Cheddar_Type<"EvkMap", "evk_map"> {
  let description = [{
    This type represents a CHEDDAR EvkMap<word>, which bundles all evaluation
    keys (multiplication, rotation, conjugation, etc.) into a single map.
  }];
  let asmName = "evk_map";
}

// Type aliases for op constraints
def Cheddar_CiphertextOrPlaintext : AnyTypeOf<[Cheddar_Ciphertext, Cheddar_Plaintext]>;

#endif  // LIB_DIALECT_CHEDDAR_IR_CHEDDARTYPES_TD_
