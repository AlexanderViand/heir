// REQUIRES: cyclops-planner
// RUN: heir-opt --annotate-module="backend=cheddar scheme=ckks" --torch-linalg-to-ckks="min-slot-count=32" %s | FileCheck %s
// RUN: heir-opt --annotate-module="backend=cheddar scheme=ckks" --torch-linalg-to-ckks="min-slot-count=32" --scheme-to-cheddar="entry-function=maxpool2d runtime=cyclops" --cheddar-to-emitc %s | FileCheck %s --check-prefix=EMITC

// CHECK: func.func @maxpool2d__preprocessing
// CHECK: kernel.prepare_max_pool_2d {channels = 2 : i64, height = 4 : i64, kernel_height = 3 : i64, kernel_width = 3 : i64, num_slots = 32 : i64, padding = 1 : i64, stride = 2 : i64, value_bound = 6.000000e+00 : f64, width = 4 : i64}
// CHECK: func.func @maxpool2d__preprocessed
// CHECK-NOT: ckks.rotate
// CHECK-NOT: ckks.mul_plain
// CHECK: kernel.apply_max_pool
// CHECK-NOT: ckks.rotate

// The emitter gives the padding to Cyclops' MaxPool2dConfig.
// EMITC: func.func @maxpool2d__preprocessing
// EMITC: _mp_cfg.padding = 1;

module {
  func.func @maxpool2d(%arg0: tensor<1x2x4x4xf32> {secret.secret}) -> tensor<1x2x2x2xf32> {
    %neg_inf = arith.constant 0xFF800000 : f32
    %padded = tensor.pad %arg0 low[0, 0, 1, 1] high[0, 0, 1, 1] {
    ^bb0(%i: index, %j: index, %k: index, %l: index):
      tensor.yield %neg_inf : f32
    } : tensor<1x2x4x4xf32> to tensor<1x2x6x6xf32>
    %0 = tensor.empty() : tensor<1x2x2x2xf32>
    %1 = linalg.fill ins(%neg_inf : f32) outs(%0 : tensor<1x2x2x2xf32>) -> tensor<1x2x2x2xf32>
    %window = tensor.empty() : tensor<3x3xf32>
    %2 = linalg.pooling_nchw_max {dilations = dense<1> : vector<2xi64>, domain_lower = -2.0 : f64, domain_upper = 6.0 : f64, strides = dense<2> : vector<2xi64>} ins(%padded, %window : tensor<1x2x6x6xf32>, tensor<3x3xf32>) outs(%1 : tensor<1x2x2x2xf32>) -> tensor<1x2x2x2xf32>
    return %2 : tensor<1x2x2x2xf32>
  }
}
