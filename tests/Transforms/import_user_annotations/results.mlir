// RUN: heir-opt --import-user-annotations %s | FileCheck %s

// The annotation of a result is the domain of the operations that read it,
// here a max pool and a ReLU that read a convolution. The convolution has no
// annotated operand and gets no domain.

// CHECK: func.func @conv_users
// CHECK-SAME: {secret.secret}
// CHECK: linalg.conv_2d_nchw_fchw {dilations
// CHECK: linalg.pooling_nchw_max
// CHECK-SAME: domain_lower = -2.387600e+00 : f64
// CHECK-SAME: domain_upper = 2.332500e+00 : f64
// CHECK: linalg.generic
// CHECK-SAME: domain_lower = -2.387600e+00 : f64
// CHECK-SAME: domain_upper = 2.332500e+00 : f64
// CHECK-NOT: mlir.user
func.func @conv_users(%x: tensor<1x1x4x4xf32> {mlir.user = {secret.secret}}) -> (tensor<1x1x2x2xf32>, tensor<1x1x4x4xf32>) {
  %zero = arith.constant 0.0 : f32
  %weights = arith.constant dense<0.5> : tensor<1x1x1x1xf32>
  %empty = tensor.empty() : tensor<1x1x4x4xf32>
  %conv = linalg.conv_2d_nchw_fchw {mlir.user = [{domain_lower = -2.3876 : f64, domain_upper = 2.3325 : f64}], dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>} ins(%x, %weights : tensor<1x1x4x4xf32>, tensor<1x1x1x1xf32>) outs(%empty : tensor<1x1x4x4xf32>) -> tensor<1x1x4x4xf32>
  %window = tensor.empty() : tensor<2x2xf32>
  %pooled_init = tensor.empty() : tensor<1x1x2x2xf32>
  %pooled = linalg.pooling_nchw_max {dilations = dense<1> : vector<2xi64>, strides = dense<2> : vector<2xi64>} ins(%conv, %window : tensor<1x1x4x4xf32>, tensor<2x2xf32>) outs(%pooled_init : tensor<1x1x2x2xf32>) -> tensor<1x1x2x2xf32>
  %relu = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%conv : tensor<1x1x4x4xf32>) outs(%empty : tensor<1x1x4x4xf32>) {
  ^bb0(%in: f32, %out: f32):
    %above = arith.cmpf ugt, %in, %zero : f32
    %max = arith.select %above, %in, %zero : f32
    linalg.yield %max : f32
  } -> tensor<1x1x4x4xf32>
  return %pooled, %relu : tensor<1x1x2x2xf32>, tensor<1x1x4x4xf32>
}

// An operation with two annotated operands gets the range that contains
// both.

// CHECK: func.func @two_operands
// CHECK: linalg.generic
// CHECK-SAME: domain_lower = -3.000000e+00 : f64
// CHECK-SAME: domain_upper = 4.000000e+00 : f64
// CHECK-NOT: mlir.user
func.func @two_operands(%x: tensor<4xf32> {mlir.user = {domain_lower = -3.0 : f64, domain_upper = 1.0 : f64, secret.secret}}, %y: tensor<4xf32> {mlir.user = {domain_lower = -2.0 : f64, domain_upper = 4.0 : f64, secret.secret}}) -> tensor<4xf32> {
  %empty = tensor.empty() : tensor<4xf32>
  %max = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%x, %y : tensor<4xf32>, tensor<4xf32>) outs(%empty : tensor<4xf32>) {
  ^bb0(%a: f32, %b: f32, %out: f32):
    %above = arith.cmpf ogt, %a, %b : f32
    %larger = arith.select %above, %a, %b : f32
    linalg.yield %larger : f32
  } -> tensor<4xf32>
  return %max : tensor<4xf32>
}

// A domain that is already on the operation, as earlier exports have it,
// stays.

// CHECK: func.func @plain_attributes
// CHECK-SAME: {secret.secret}
// CHECK: linalg.generic
// CHECK-SAME: domain_lower = -1.500000e+00 : f64
// CHECK-SAME: domain_upper = 1.500000e+00 : f64
// CHECK-NOT: mlir.user
func.func @plain_attributes(%x: tensor<4xf32> {mlir.user = {domain_lower = -3.0 : f64, domain_upper = 3.0 : f64}, secret.secret}) -> tensor<4xf32> {
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<4xf32>
  %relu = linalg.generic {domain_lower = -1.5 : f64, domain_upper = 1.5 : f64, indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%x : tensor<4xf32>) outs(%empty : tensor<4xf32>) {
  ^bb0(%in: f32, %out: f32):
    %above = arith.cmpf ugt, %in, %zero : f32
    %max = arith.select %above, %in, %zero : f32
    linalg.yield %max : f32
  } -> tensor<4xf32>
  return %relu : tensor<4xf32>
}

// A bound can be an integer.

// CHECK: func.func @integer_bounds
// CHECK: linalg.generic
// CHECK-SAME: domain_lower = -4.000000e+00 : f64
// CHECK-SAME: domain_upper = 4.000000e+00 : f64
func.func @integer_bounds(%x: tensor<4xf32> {mlir.user = {domain_lower = -4 : i64, domain_upper = 4 : i64, secret.secret}}) -> tensor<4xf32> {
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<4xf32>
  %relu = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%x : tensor<4xf32>) outs(%empty : tensor<4xf32>) {
  ^bb0(%in: f32, %out: f32):
    %above = arith.cmpf ugt, %in, %zero : f32
    %max = arith.select %above, %in, %zero : f32
    linalg.yield %max : f32
  } -> tensor<4xf32>
  return %relu : tensor<4xf32>
}
