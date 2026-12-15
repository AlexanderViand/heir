#ifndef LIB_TRANSFORMS_IMPORTUSERANNOTATIONS_IMPORTUSERANNOTATIONS_H_
#define LIB_TRANSFORMS_IMPORTUSERANNOTATIONS_IMPORTUSERANNOTATIONS_H_

#include "mlir/include/mlir/Pass/Pass.h"  // from @llvm-project

namespace mlir {
namespace heir {

#define GEN_PASS_DECL
#include "lib/Transforms/ImportUserAnnotations/ImportUserAnnotations.h.inc"

#define GEN_PASS_REGISTRATION
#include "lib/Transforms/ImportUserAnnotations/ImportUserAnnotations.h.inc"

}  // namespace heir
}  // namespace mlir

#endif  // LIB_TRANSFORMS_IMPORTUSERANNOTATIONS_IMPORTUSERANNOTATIONS_H_
