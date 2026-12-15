#include "lib/Target/Cheddar/MaxPoolPlan.h"

#include <algorithm>
#include <cstdint>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <tuple>
#include <utility>

#include "lib/Target/Cheddar/CyclopsPlanner.h"
#include "lib/Target/Cheddar/MaxPoolCyclopsConfig.h"
#include "lib/Utils/MaxPoolUtils.h"

namespace mlir {
namespace heir {
namespace cheddar {

namespace {

struct CachedRequirements {
  std::optional<MaxPoolRequirements> requirements;
  std::string error;
};

// Cyclops selects the fold copies of a pool for each bootstrap end level, so
// the stages, the level drop and the minimum input level can change with the
// end level. HEIR selects the end level after its level analysis, so it takes
// the largest values over the end levels that Cyclops' own search covers, and
// pins the output level.
// Above that range, each fold round fits, so the selection does not change.
constexpr int kHighestEndLevel = 32;

CachedRequirements computeRequirements(const MaxPoolShape& shape) {
  const CyclopsPlanner& planner = getCyclopsPlanner();
  if (!planner.maxPoolError.empty())
    return {std::nullopt,
            "the max pool level plan needs libcyclops_planner with the MaxPool "
            "functions on the library path: " +
                planner.maxPoolError};
  std::optional<cyclops_max_pool_config> config =
      toCyclopsMaxPoolConfig(planner, shape);
  if (!config)
    return {std::nullopt,
            "a field does not fit a 32-bit int, or value_bound is not "
            "positive"};
  char* error = nullptr;
  // Takes the planner's message for a failed call.
  auto plannerError = [&] {
    std::string message = error ? error : "out of memory";
    planner.cyclops_free_error(error);
    error = nullptr;
    return CachedRequirements{std::nullopt, message};
  };

  int minimumEnd = -1;
  if (planner.cyclops_max_pool_minimum_bootstrap_end_level(&*config,
                                                           &minimumEnd, &error))
    return plannerError();
  if (minimumEnd < 0)
    return {std::nullopt, "no bootstrap end level up to 32 is enough"};
  MaxPoolRequirements requirements{0, 0, minimumEnd};
  for (int end = minimumEnd; end <= kHighestEndLevel; ++end) {
    int minimumInput = -1;
    if (planner.cyclops_max_pool_minimum_input_level(&*config, end,
                                                     &minimumInput, &error))
      return plannerError();
    int fits = 0;
    cyclops_max_pool_levels levels;
    if (minimumInput >= 0 &&
        planner.cyclops_max_pool_plan_levels(&*config, minimumInput, end, &fits,
                                             &levels, &error))
      return plannerError();
    if (!fits)
      return {std::nullopt, "no input level is enough at bootstrap end level " +
                                std::to_string(end)};
    requirements.levelDrop = std::max(
        requirements.levelDrop, minimumInput - levels.natural_output_level);
    requirements.minimumInputLevel =
        std::max(requirements.minimumInputLevel, minimumInput);
  }
  // An input comes from a bootstrap or an encryption, at most at the end
  // level.
  requirements.minimumBootstrapEndLevel = std::max(
      requirements.minimumBootstrapEndLevel, requirements.minimumInputLevel);
  return {requirements, ""};
}

CachedRequirements computeRequirements2d(const MaxPool2dShape& shape) {
  const CyclopsPlanner& planner = getCyclopsPlanner();
  if (!planner.maxPool2dError.empty())
    return {std::nullopt,
            "the 2-D max pool level plan needs libcyclops_planner with the "
            "MaxPool2d functions on the library path: " +
                planner.maxPool2dError};
  std::optional<cyclops_max_pool_2d_config> config =
      toCyclopsMaxPool2dConfig(planner, shape);
  if (!config)
    return {std::nullopt,
            "a field does not fit a 32-bit int, or value_bound is not "
            "positive"};
  char* error = nullptr;
  auto plannerError = [&] {
    std::string message = error ? error : "out of memory";
    planner.cyclops_free_error(error);
    error = nullptr;
    return CachedRequirements{std::nullopt, message};
  };

  int minimumEnd = -1;
  if (planner.cyclops_max_pool_2d_minimum_bootstrap_end_level(
          &*config, &minimumEnd, &error))
    return plannerError();
  if (minimumEnd < 0)
    return {std::nullopt, "no bootstrap end level up to 32 is enough"};
  // As for a 1-D pool: the largest drop and minimum input level over the end
  // levels, with the output level pinned (config->output_level stays -1 here,
  // so the planner reports the natural output level).
  MaxPoolRequirements requirements{0, 0, minimumEnd};
  for (int end = minimumEnd; end <= kHighestEndLevel; ++end) {
    int minimumInput = -1;
    if (planner.cyclops_max_pool_2d_minimum_input_level(&*config, end,
                                                        &minimumInput, &error))
      return plannerError();
    int fits = 0;
    cyclops_max_pool_2d_levels levels;
    if (minimumInput >= 0 &&
        planner.cyclops_max_pool_2d_plan_levels(&*config, minimumInput, end,
                                                &fits, &levels, &error))
      return plannerError();
    if (!fits)
      return {std::nullopt, "no input level is enough at bootstrap end level " +
                                std::to_string(end)};
    requirements.levelDrop =
        std::max(requirements.levelDrop, minimumInput - levels.output_level);
    requirements.minimumInputLevel =
        std::max(requirements.minimumInputLevel, minimumInput);
  }
  requirements.minimumBootstrapEndLevel = std::max(
      requirements.minimumBootstrapEndLevel, requirements.minimumInputLevel);
  return {requirements, ""};
}

}  // namespace

std::optional<MaxPoolRequirements> getMaxPoolRequirements(
    const MaxPoolShape& shape, std::string* error) {
  // The level analyses ask for the same pool many times, and each planner
  // query builds the selection maps over all slots, for each end level.
  using Key =
      std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t, bool, double>;
  static std::mutex mutex;
  static std::map<Key, CachedRequirements> cache;
  Key key{shape.numSlots, shape.inputLength, shape.windowSize, shape.stride,
          shape.dilation, shape.ceilMode,    shape.valueBound};
  std::unique_lock<std::mutex> lock(mutex);
  auto it = cache.find(key);
  if (it == cache.end()) {
    lock.unlock();
    CachedRequirements computed = computeRequirements(shape);
    lock.lock();
    it = cache.try_emplace(key, std::move(computed)).first;
  }
  if (!it->second.requirements && error) *error = it->second.error;
  return it->second.requirements;
}

std::optional<MaxPoolRequirements> getMaxPool2dRequirements(
    const MaxPool2dShape& shape, std::string* error) {
  using Key = std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                         int64_t, int64_t, int64_t, double>;
  static std::mutex mutex;
  static std::map<Key, CachedRequirements> cache;
  Key key{shape.numSlots,     shape.channels,    shape.height, shape.width,
          shape.kernelHeight, shape.kernelWidth, shape.stride, shape.padding,
          shape.dilation,     shape.valueBound};
  std::unique_lock<std::mutex> lock(mutex);
  auto it = cache.find(key);
  if (it == cache.end()) {
    lock.unlock();
    CachedRequirements computed = computeRequirements2d(shape);
    lock.lock();
    it = cache.try_emplace(key, std::move(computed)).first;
  }
  if (!it->second.requirements && error) *error = it->second.error;
  return it->second.requirements;
}

}  // namespace cheddar
}  // namespace heir
}  // namespace mlir
