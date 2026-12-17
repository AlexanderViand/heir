#ifndef LIB_CONVERSIONS_CHEDDARTOEMITC_CHEDDARTOEMITC_H_
#define LIB_CONVERSIONS_CHEDDARTOEMITC_CHEDDARTOEMITC_H_

#include <cstdint>
#include <string>

#include "mlir/include/mlir/IR/DialectRegistry.h"  // from @llvm-project
#include "mlir/include/mlir/IR/Operation.h"        // from @llvm-project
#include "mlir/include/mlir/Pass/Pass.h"           // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"        // from @llvm-project

namespace mlir::heir {

// Attaches the cheddar `ConvertToEmitCPatternInterface`, so that
// `--convert-to-emitc` lowers cheddar ops to EmitC.
void registerCheddarConvertToEmitCInterface(DialectRegistry& registry);

// The Cyclops runtime's OutputRing for the ring of degree 2^logDegree a result
// of `op`'s module leaves in: the degree and, when the module records the
// parameter file's ring profiles, that degree's secret. Fails, with an error
// at `op`, when profiles are recorded but none for that degree. With
// `escapeBraces`, the braces are doubled for an emitc.verbatim with operands.
FailureOr<std::string> outputRingLiteral(Operation* op, int64_t logDegree,
                                         bool escapeBraces);

#define GEN_PASS_DECL
#include "lib/Conversions/CheddarToEmitC/CheddarToEmitC.h.inc"

#define GEN_PASS_REGISTRATION
#include "lib/Conversions/CheddarToEmitC/CheddarToEmitC.h.inc"

}  // namespace mlir::heir

#endif  // LIB_CONVERSIONS_CHEDDARTOEMITC_CHEDDARTOEMITC_H_
