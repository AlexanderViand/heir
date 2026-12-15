// RUN: heir-opt --layout-propagation=min-slot-count=64 --convert-to-ciphertext-semantics=min-slot-count=64 %s | FileCheck %s

// A 2-D max pool over 2 channels of 4x4 values lowers to one
// kernel.max_pool_2d over the 64 slots of the ciphertext. The domain [0, 1]
// gives value_bound = 1.

// CHECK: func.func @pool
// CHECK-SAME: tensor<1x64xf32>
// CHECK: kernel.max_pool_2d
// CHECK-SAME: channels = 2 : i64, height = 4 : i64, kernel_height = 2 : i64, kernel_width = 2 : i64, num_slots = 64 : i64, stride = 2 : i64, value_bound = 1.000000e+00 : f64, width = 4 : i64
// CHECK-SAME: tensor<1x64xf32> -> tensor<1x64xf32>
// CHECK-NOT: linalg.pooling_nchw_max
module attributes {backend.cheddar} {
  func.func @pool(%arg0: !secret.secret<tensor<1x2x4x4xf32>>) -> !secret.secret<tensor<1x2x2x2xf32>> {
    %neg_inf = arith.constant 0xFF800000 : f32
    %0 = tensor.empty() : tensor<1x2x2x2xf32>
    %1 = linalg.fill ins(%neg_inf : f32) outs(%0 : tensor<1x2x2x2xf32>) -> tensor<1x2x2x2xf32>
    %window = tensor.empty() : tensor<2x2xf32>
    %r = secret.generic(%arg0 : !secret.secret<tensor<1x2x4x4xf32>>) {
    ^body(%x: tensor<1x2x4x4xf32>):
      %2 = linalg.pooling_nchw_max {dilations = dense<1> : vector<2xi64>, domain_lower = 0.0 : f64, domain_upper = 1.0 : f64, strides = dense<2> : vector<2xi64>} ins(%x, %window : tensor<1x2x4x4xf32>, tensor<2x2xf32>) outs(%1 : tensor<1x2x2x2xf32>) -> tensor<1x2x2x2xf32>
      secret.yield %2 : tensor<1x2x2x2xf32>
    } -> !secret.secret<tensor<1x2x2x2xf32>>
    return %r : !secret.secret<tensor<1x2x2x2xf32>>
  }
}
