// RUN: heir-opt --layout-propagation=min-slot-count=32 %s | FileCheck %s --check-prefix=PROP
// RUN: heir-opt --layout-propagation=min-slot-count=32 --convert-to-ciphertext-semantics=min-slot-count=32 %s | FileCheck %s --check-prefix=CTS

// PROP: scheme.layout_slot_count = 32
// PROP-NOT: tensor_ext.convert_layout
// PROP: tensor.pad
// PROP: } {{.*}}heir.max_pool_folded_padding = 1 : i64{{.*}} : tensor<1x2x4x4xf32> to tensor<1x2x6x6xf32>
// PROP-NOT: tensor_ext.convert_layout
// PROP: linalg.pooling_nchw_max
// PROP-SAME: heir.max_pool_folded_padding = 1 : i64

// The pad moves no data, and the kernel pads.
// CTS: func.func @pool
// CTS-NOT: tensor_ext.rotate
// CTS: kernel.max_pool_2d
// CTS-SAME: channels = 2 : i64, height = 4 : i64, kernel_height = 3 : i64, kernel_width = 3 : i64, num_slots = 32 : i64, padding = 1 : i64, stride = 2 : i64, value_bound = 2.000000e+00 : f64, width = 4 : i64
// CTS-NOT: tensor_ext.rotate
// CTS-NOT: linalg.pooling_nchw_max

module attributes {backend.cheddar} {
  func.func @pool(%arg0: !secret.secret<tensor<1x2x4x4xf32>>) -> !secret.secret<tensor<1x2x2x2xf32>> {
    %neg_inf = arith.constant 0xFF800000 : f32
    %0 = tensor.empty() : tensor<1x2x2x2xf32>
    %1 = linalg.fill ins(%neg_inf : f32) outs(%0 : tensor<1x2x2x2xf32>) -> tensor<1x2x2x2xf32>
    %window = tensor.empty() : tensor<3x3xf32>
    %r = secret.generic(%arg0 : !secret.secret<tensor<1x2x4x4xf32>>) {
    ^body(%x: tensor<1x2x4x4xf32>):
      %padded = tensor.pad %x low[0, 0, 1, 1] high[0, 0, 1, 1] {
      ^bb0(%i: index, %j: index, %k: index, %l: index):
        tensor.yield %neg_inf : f32
      } : tensor<1x2x4x4xf32> to tensor<1x2x6x6xf32>
      %2 = linalg.pooling_nchw_max {dilations = dense<1> : vector<2xi64>, domain_lower = -2.0 : f64, domain_upper = 1.0 : f64, strides = dense<2> : vector<2xi64>} ins(%padded, %window : tensor<1x2x6x6xf32>, tensor<3x3xf32>) outs(%1 : tensor<1x2x2x2xf32>) -> tensor<1x2x2x2xf32>
      secret.yield %2 : tensor<1x2x2x2xf32>
    } -> !secret.secret<tensor<1x2x2x2xf32>>
    return %r : !secret.secret<tensor<1x2x2x2xf32>>
  }
}
