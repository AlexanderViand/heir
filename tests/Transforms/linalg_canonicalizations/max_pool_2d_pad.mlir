// RUN: heir-opt --linalg-canonicalizations --split-input-file %s | FileCheck %s

// torch-mlir lowers nn.MaxPool2d(3, stride=2, padding=1) to a pool over a
// -inf tensor.pad of 1 on each side of the images. kernel.max_pool_2d takes
// that pad as its own padding, so the pattern keeps it.

// CHECK: func.func @padded
// CHECK: [[neg_inf:%.*]] = arith.constant 0xFF800000 : f32
// CHECK: [[padded:%.*]] = tensor.pad
// CHECK: tensor.yield [[neg_inf]] : f32
// CHECK-NOT: arith.addf
// CHECK: linalg.pooling_nchw_max
// CHECK-SAME: ins([[padded]],
func.func @padded(%x: tensor<1x1x4x4xf32>) -> tensor<1x1x2x2xf32> {
  %neg_inf = arith.constant 0xFF800000 : f32
  %padded = tensor.pad %x low[0, 0, 1, 1] high[0, 0, 1, 1] {
  ^bb0(%i: index, %j: index, %k: index, %l: index):
    tensor.yield %neg_inf : f32
  } : tensor<1x1x4x4xf32> to tensor<1x1x6x6xf32>
  %0 = tensor.empty() : tensor<1x1x2x2xf32>
  %1 = linalg.fill ins(%neg_inf : f32) outs(%0 : tensor<1x1x2x2xf32>) -> tensor<1x1x2x2xf32>
  %window = tensor.empty() : tensor<3x3xf32>
  %2 = linalg.pooling_nchw_max {dilations = dense<1> : vector<2xi64>, domain_lower = -2.0 : f64, domain_upper = 3.0 : f64, strides = dense<2> : vector<2xi64>} ins(%padded, %window : tensor<1x1x6x6xf32>, tensor<3x3xf32>) outs(%1 : tensor<1x1x2x2xf32>) -> tensor<1x1x2x2xf32>
  return %2 : tensor<1x1x2x2xf32>
}

// -----

// A pad only after the images, as for a ceil-mode pool, is not the kernel's
// padding. It becomes a zero pad plus a constant that holds the domain's lower
// bound, -2, in the padded positions.

// CHECK: func.func @padded_after
// CHECK-DAG: [[lower:%.*]] = arith.constant dense<{{\[\[\[\[}}0.000000e+00, 0.000000e+00, 0.000000e+00, 0.000000e+00, -2.000000e+00], [0.000000e+00, 0.000000e+00, 0.000000e+00, 0.000000e+00, -2.000000e+00]
// CHECK-DAG: [[zero:%.*]] = arith.constant 0.000000e+00 : f32
// CHECK: [[padded:%.*]] = tensor.pad
// CHECK: tensor.yield [[zero]] : f32
// CHECK: [[shifted:%.*]] = arith.addf [[padded]], [[lower]] : tensor<1x1x5x5xf32>
// CHECK: linalg.pooling_nchw_max
// CHECK-SAME: ins([[shifted]],
func.func @padded_after(%x: tensor<1x1x4x4xf32>) -> tensor<1x1x2x2xf32> {
  %neg_inf = arith.constant 0xFF800000 : f32
  %padded = tensor.pad %x low[0, 0, 0, 0] high[0, 0, 1, 1] {
  ^bb0(%i: index, %j: index, %k: index, %l: index):
    tensor.yield %neg_inf : f32
  } : tensor<1x1x4x4xf32> to tensor<1x1x5x5xf32>
  %0 = tensor.empty() : tensor<1x1x2x2xf32>
  %1 = linalg.fill ins(%neg_inf : f32) outs(%0 : tensor<1x1x2x2xf32>) -> tensor<1x1x2x2xf32>
  %window = tensor.empty() : tensor<3x3xf32>
  %2 = linalg.pooling_nchw_max {dilations = dense<1> : vector<2xi64>, domain_lower = -2.0 : f64, domain_upper = 3.0 : f64, strides = dense<2> : vector<2xi64>} ins(%padded, %window : tensor<1x1x5x5xf32>, tensor<3x3xf32>) outs(%1 : tensor<1x1x2x2xf32>) -> tensor<1x1x2x2xf32>
  return %2 : tensor<1x1x2x2xf32>
}

// -----

// PyTorch's MaxPool2d(2, stride=2, padding=1): each window reads one row and
// one column of the image, so kernel.max_pool_2d takes the pad as its padding.

// CHECK: func.func @even_kernel_half_padding
// CHECK: [[neg_inf:%.*]] = arith.constant 0xFF800000 : f32
// CHECK: [[padded:%.*]] = tensor.pad
// CHECK: tensor.yield [[neg_inf]] : f32
// CHECK-NOT: arith.addf
// CHECK: linalg.pooling_nchw_max
// CHECK-SAME: ins([[padded]],
func.func @even_kernel_half_padding(%x: tensor<1x1x4x4xf32>) -> tensor<1x1x3x3xf32> {
  %neg_inf = arith.constant 0xFF800000 : f32
  %padded = tensor.pad %x low[0, 0, 1, 1] high[0, 0, 1, 1] {
  ^bb0(%i: index, %j: index, %k: index, %l: index):
    tensor.yield %neg_inf : f32
  } : tensor<1x1x4x4xf32> to tensor<1x1x6x6xf32>
  %0 = tensor.empty() : tensor<1x1x3x3xf32>
  %1 = linalg.fill ins(%neg_inf : f32) outs(%0 : tensor<1x1x3x3xf32>) -> tensor<1x1x3x3xf32>
  %window = tensor.empty() : tensor<2x2xf32>
  %2 = linalg.pooling_nchw_max {dilations = dense<1> : vector<2xi64>, domain_lower = -2.0 : f64, domain_upper = 3.0 : f64, strides = dense<2> : vector<2xi64>} ins(%padded, %window : tensor<1x1x6x6xf32>, tensor<2x2xf32>) outs(%1 : tensor<1x1x3x3xf32>) -> tensor<1x1x3x3xf32>
  return %2 : tensor<1x1x3x3xf32>
}

// -----

// A window of only padding has the maximum -inf, which no finite padding
// gives, so the pattern leaves the pad. Here the last row of windows reads
// only the two rows of high padding.

// CHECK: func.func @only_padding
// CHECK: tensor.pad
// CHECK-NOT: arith.addf
func.func @only_padding(%x: tensor<1x1x4x4xf32>) -> tensor<1x1x3x2xf32> {
  %neg_inf = arith.constant 0xFF800000 : f32
  %padded = tensor.pad %x low[0, 0, 0, 0] high[0, 0, 2, 0] {
  ^bb0(%i: index, %j: index, %k: index, %l: index):
    tensor.yield %neg_inf : f32
  } : tensor<1x1x4x4xf32> to tensor<1x1x6x4xf32>
  %0 = tensor.empty() : tensor<1x1x3x2xf32>
  %1 = linalg.fill ins(%neg_inf : f32) outs(%0 : tensor<1x1x3x2xf32>) -> tensor<1x1x3x2xf32>
  %window = tensor.empty() : tensor<2x2xf32>
  %2 = linalg.pooling_nchw_max {dilations = dense<1> : vector<2xi64>, domain_lower = -2.0 : f64, domain_upper = 3.0 : f64, strides = dense<2> : vector<2xi64>} ins(%padded, %window : tensor<1x1x6x4xf32>, tensor<2x2xf32>) outs(%1 : tensor<1x1x3x2xf32>) -> tensor<1x1x3x2xf32>
  return %2 : tensor<1x1x3x2xf32>
}
