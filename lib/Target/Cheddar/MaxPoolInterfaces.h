#ifndef LIB_TARGET_CHEDDAR_MAXPOOLINTERFACES_H_
#define LIB_TARGET_CHEDDAR_MAXPOOLINTERFACES_H_

namespace mlir {
class DialectRegistry;

namespace heir {
namespace cheddar {

// Attaches the level model of Cyclops' MaxPool and MaxPool2d, which comes from
// the Cyclops planner library: ReducesLevelOpInterface and
// BootstrapsInternallyOpInterface to kernel.max_pool and kernel.max_pool_2d,
// and ReducesLevelOpInterface to linalg.pooling_ncw_max and
// linalg.pooling_nchw_max. The Kernel dialect only promises these interfaces,
// so that it does not depend on Cyclops. verifyLevelModel reports a pool that
// the planner rejects.
void registerMaxPoolInterfaceExternalModels(DialectRegistry& registry);

}  // namespace cheddar
}  // namespace heir
}  // namespace mlir

#endif  // LIB_TARGET_CHEDDAR_MAXPOOLINTERFACES_H_
