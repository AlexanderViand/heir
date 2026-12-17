#include "lib/Target/Cheddar/CyclopsParams.h"

#include <cstddef>
#include <cstdint>

#include "cyclops_planner.h"  // from @heir//bazel/cyclops:planner
#include "lib/Dialect/Cheddar/IR/CheddarAttributes.h"
#include "lib/Target/Cheddar/CyclopsPlanner.h"
#include "llvm/include/llvm/ADT/STLFunctionalExtras.h"  // from @llvm-project
#include "llvm/include/llvm/ADT/SmallVector.h"          // from @llvm-project
#include "llvm/include/llvm/ADT/StringRef.h"            // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinAttributes.h"     // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"             // from @llvm-project

namespace mlir {
namespace heir {
namespace cheddar {

namespace {

const uint64_t* primesOf(DenseI64ArrayAttr primes) {
  return primes ? reinterpret_cast<const uint64_t*>(primes.asArrayRef().data())
                : nullptr;
}

size_t sizeOf(DenseI64ArrayAttr primes) { return primes ? primes.size() : 0; }

}  // namespace

CyclopsParams createCyclopsParams(
    const CyclopsPlanner& api, ParameterSetAttr parameterSet,
    llvm::function_ref<void(llvm::StringRef)> report) {
  char* error = nullptr;
  // Reports a failed planner call; NULL error means allocation failed.
  auto failed = [&](bool ok) {
    if (ok) return false;
    report(error ? error : "out of memory");
    api.cyclops_free_error(error);
    return true;
  };
  CyclopsParams none(nullptr, api.cyclops_params_free);

  SmallVector<int32_t> levels;
  for (auto [numMain, numTerminal] : parameterSet.getLevelPairs())
    levels.append(
        {static_cast<int32_t>(numMain), static_cast<int32_t>(numTerminal)});
  auto [baseMain, baseTerminal] = parameterSet.getAdditionalBasePair();
  const int32_t additionalBase[2] = {static_cast<int32_t>(baseMain),
                                     static_cast<int32_t>(baseTerminal)};
  CyclopsParams params(
      api.cyclops_params_create(
          parameterSet.getLogN(),
          static_cast<double>(uint64_t{1} << parameterSet.getLogScale()),
          // Cyclops' max encryption level is where a bootstrap's ModRaise
          // lands: the top of the chain, as Cyclops' own parameter loader
          // sets it for a ring that bootstraps.
          parameterSet.getMaxLevel(), levels.data(), levels.size() / 2,
          primesOf(parameterSet.getMainPrimes()),
          sizeOf(parameterSet.getMainPrimes()),
          primesOf(parameterSet.getAuxPrimes()),
          sizeOf(parameterSet.getAuxPrimes()),
          primesOf(parameterSet.getTerminalPrimes()),
          sizeOf(parameterSet.getTerminalPrimes()), additionalBase,
          static_cast<int>(parameterSet.getDefaultNumAux().value_or(-1)),
          CYCLOPS_RING_STANDARD,
          static_cast<int>(parameterSet.getWordBitsOrDefault()), &error),
      api.cyclops_params_free);
  if (failed(params != nullptr)) return none;
  // The dense weight goes first: the sparse one must stay below it.
  if (auto weight = parameterSet.getDenseHammingWeight())
    if (failed(api.cyclops_params_set_dense_hamming_weight(
                   params.get(), *weight, &error) == 0))
      return none;
  if (auto weight = parameterSet.getSparseHammingWeight())
    if (failed(api.cyclops_params_set_sparse_hamming_weight(
                   params.get(), *weight, &error) == 0))
      return none;
  if (FloatAttr budget = parameterSet.getMaxLogPq())
    if (failed(api.cyclops_params_set_max_log_pq(
                   params.get(), budget.getValueAsDouble(), &error) == 0))
      return none;
  if (BoolAttr levelSpecific = parameterSet.getLevelSpecificKs())
    if (failed(api.cyclops_params_set_level_specific_ks(
                   params.get(), levelSpecific.getValue(), &error) == 0))
      return none;
  if (auto cap = parameterSet.getMaxKeySwitchAux())
    if (failed(api.cyclops_params_set_max_key_switch_aux(params.get(), *cap,
                                                         &error) == 0))
      return none;
  return params;
}

}  // namespace cheddar
}  // namespace heir
}  // namespace mlir
