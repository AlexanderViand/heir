// RUN: heir-opt --layout-propagation=min-slot-count=64 %s | FileCheck %s

// A 2-D max pool over 2 channels of 4x4 values. The input is row major, the
// dense layout of Cyclops' MaxPool2d, and repeats after the data. Cyclops
// clears those slots, so the pool keeps the input layout. The output is
// compact: 8 values in the first 8 slots, with no copies.

// CHECK-DAG: [[compact:#.*]] = #tensor_ext.layout<"{ [i0, i1, i2, i3] -> [ct, slot] : i0 = 0 and ct = 0 and slot = 4i1 + 2i2 + i3 and 0 <= i1 <= 1 and 0 <= i2 <= 1 and 0 <= i3 <= 1 }">
// CHECK-DAG: [[rowMajor:#.*]] = #tensor_ext.layout<"{ [i0, i1, i2, i3] -> [ct, slot] : i0 = 0 and ct = 0 and (16i1 - 4i2 - i3 + slot) mod 32 = 0 and 0 <= i1 <= 1 and 0 <= i2 <= 3 and 0 <= i3 <= 3 and 0 <= slot <= 63 }">
// CHECK: func.func @pool
// CHECK-SAME: tensor_ext.layout = [[rowMajor]]
// CHECK-NOT: tensor_ext.convert_layout
// CHECK: linalg.pooling_nchw_max
// CHECK-SAME: heir.kernel_info = {gap_factor = 1 : i64, result_shape = array<i64: 1, 2, 2, 2>}
// CHECK-SAME: tensor_ext.layout = [[compact]]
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
