// RUN: heir-opt --import-user-annotations %s | FileCheck %s

// torch-mlir pads the input of a ceil-mode max pool with -inf. The range of
// the real elements passes through the pad and is the domain of the pool.

// CHECK: func.func @max_pool_after_pad
// CHECK: linalg.pooling_ncw_max
// CHECK-SAME: domain_lower = -3.000000e+00 : f64
// CHECK-SAME: domain_upper = 5.000000e+00 : f64
func.func @max_pool_after_pad(%x: tensor<1x4x61xf32> {mlir.user = {domain_lower = -3.0 : f64, domain_upper = 5.0 : f64, secret.secret}}) -> tensor<1x4x8xf32> {
  %neg_inf = arith.constant 0xFF800000 : f32
  %padded = tensor.pad %x low[0, 0, 0] high[0, 0, 3] {
  ^bb0(%i: index, %j: index, %k: index):
    tensor.yield %neg_inf : f32
  } : tensor<1x4x61xf32> to tensor<1x4x64xf32>
  %0 = tensor.empty() : tensor<1x4x8xf32>
  %1 = linalg.fill ins(%neg_inf : f32) outs(%0 : tensor<1x4x8xf32>) -> tensor<1x4x8xf32>
  %window = tensor.empty() : tensor<8xf32>
  %2 = linalg.pooling_ncw_max {dilations = dense<1> : vector<1xi64>, strides = dense<8> : vector<1xi64>} ins(%padded, %window : tensor<1x4x64xf32>, tensor<8xf32>) outs(%1 : tensor<1x4x8xf32>) -> tensor<1x4x8xf32>
  return %2 : tensor<1x4x8xf32>
}

// A pad with a finite value widens the range to include that value.

// CHECK: func.func @finite_pad
// CHECK: linalg.generic
// CHECK-SAME: domain_lower = -3.000000e+00 : f64
// CHECK-SAME: domain_upper = 7.000000e+00 : f64
func.func @finite_pad(%x: tensor<4xf32> {mlir.user = {domain_lower = -3.0 : f64, domain_upper = 5.0 : f64, secret.secret}}) -> tensor<6xf32> {
  %seven = arith.constant 7.0 : f32
  %zero = arith.constant 0.0 : f32
  %padded = tensor.pad %x low[1] high[1] {
  ^bb0(%i: index):
    tensor.yield %seven : f32
  } : tensor<4xf32> to tensor<6xf32>
  %empty = tensor.empty() : tensor<6xf32>
  %relu = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%padded : tensor<6xf32>) outs(%empty : tensor<6xf32>) {
  ^bb0(%in: f32, %out: f32):
    %above = arith.cmpf ugt, %in, %zero : f32
    %max = arith.select %above, %in, %zero : f32
    linalg.yield %max : f32
  } -> tensor<6xf32>
  return %relu : tensor<6xf32>
}

// A range passes through an operation that only changes the shape.

// CHECK: func.func @expand_shape
// CHECK: linalg.generic
// CHECK-SAME: domain_lower = -3.000000e+00 : f64
// CHECK-SAME: domain_upper = 5.000000e+00 : f64
func.func @expand_shape(%x: tensor<4xf32> {mlir.user = {domain_lower = -3.0 : f64, domain_upper = 5.0 : f64, secret.secret}}) -> tensor<1x4xf32> {
  %zero = arith.constant 0.0 : f32
  %expanded = tensor.expand_shape %x [[0, 1]] output_shape [1, 4] : tensor<4xf32> into tensor<1x4xf32>
  %empty = tensor.empty() : tensor<1x4xf32>
  %relu = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%expanded : tensor<1x4xf32>) outs(%empty : tensor<1x4xf32>) {
  ^bb0(%in: f32, %out: f32):
    %above = arith.cmpf ugt, %in, %zero : f32
    %max = arith.select %above, %in, %zero : f32
    linalg.yield %max : f32
  } -> tensor<1x4xf32>
  return %relu : tensor<1x4xf32>
}
