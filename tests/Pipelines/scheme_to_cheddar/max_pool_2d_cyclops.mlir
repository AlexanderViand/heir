// REQUIRES: cyclops-planner
// RUN: heir-opt --annotate-module="backend=cheddar scheme=ckks" --torch-linalg-to-ckks="min-slot-count=256" %s | FileCheck %s
// RUN: heir-opt --annotate-module="backend=cheddar scheme=ckks" --torch-linalg-to-ckks="min-slot-count=256" --scheme-to-cheddar="entry-function=maxpool2d runtime=cyclops" %s | FileCheck %s --check-prefix=KEYS
// RUN: heir-opt --annotate-module="backend=cheddar scheme=ckks" --torch-linalg-to-ckks="min-slot-count=32" --scheme-to-cheddar="entry-function=maxpool2d runtime=cyclops" %s | FileCheck %s --check-prefix=SMALL

// A MaxPool2d(2) over 2 channels of 4x4 values with the domain [-2, 6]:
// - the input is row major, the dense layout of Cyclops' MaxPool2d, so it
//   needs no layout conversion, and one kernel.max_pool_2d pools both
//   channels with value_bound = max(|-2|, |6|) = 6;
// - the pool drops 3 levels in Cyclops' MaxPool2d planner: one pass over the
//   4 taps of each window;
// - --prepare-max-pools splits the pool, and split-preprocessing moves its
//   preparation into the preprocessing helper.

// CHECK: func.func @maxpool2d__preprocessing
// CHECK: kernel.prepare_max_pool_2d {channels = 2 : i64, height = 4 : i64, kernel_height = 2 : i64, kernel_width = 2 : i64, num_slots = 256 : i64, stride = 2 : i64, value_bound = 6.000000e+00 : f64, width = 4 : i64} : <level = [[LEVEL:[0-9]+]], levels_to_drop = 3>
// CHECK: func.func @maxpool2d__preprocessed
// CHECK-NOT: ckks.bootstrap
// CHECK-NOT: kernel.prepare_max_pool_2d
// CHECK: kernel.apply_max_pool %{{.*}}, %{{.*}} : tensor<1x!ct_L[[LEVEL]]>, !kernel.prepared_max_pool_2d<level = [[LEVEL]], levels_to_drop = 3>

// Key planning pins the output level of the pool to HEIR's level drop, and
// asks Cyclops' MaxPool2d planner for its keys.
// KEYS: func.func @maxpool2d__setup
// KEYS-SAME: cheddar.evaluation_keys

// With 32 slots, the league bootstraps with the 256-slot transform that the
// boot context prepares.
// SMALL: func.func @maxpool2d__preprocessing
// SMALL: cheddar.prepare_max_pool_2d
// SMALL-SAME: levelConsumption = 3 : i64, num_slots = 32 : i64, padding = 0 : i64
// SMALL: func.func @maxpool2d__preprocessed
// SMALL: cheddar.apply_prepared_max_pool
// SMALL: cheddar.prepare_bootstrap_context
// SMALL-SAME: numSlots = 256 : i64
// SMALL: func.func @maxpool2d__setup
// SMALL-SAME: cheddar.evaluation_keys

module {
  func.func @maxpool2d(%arg0: tensor<1x2x4x4xf32> {secret.secret}) -> tensor<1x2x2x2xf32> {
    %neg_inf = arith.constant 0xFF800000 : f32
    %0 = tensor.empty() : tensor<1x2x2x2xf32>
    %1 = linalg.fill ins(%neg_inf : f32) outs(%0 : tensor<1x2x2x2xf32>) -> tensor<1x2x2x2xf32>
    %window = tensor.empty() : tensor<2x2xf32>
    %2 = linalg.pooling_nchw_max {dilations = dense<1> : vector<2xi64>, domain_lower = -2.0 : f64, domain_upper = 6.0 : f64, strides = dense<2> : vector<2xi64>} ins(%arg0, %window : tensor<1x2x4x4xf32>, tensor<2x2xf32>) outs(%1 : tensor<1x2x2x2xf32>) -> tensor<1x2x2x2xf32>
    return %2 : tensor<1x2x2x2xf32>
  }
}
