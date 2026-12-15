// RUN: heir-opt --import-user-annotations %s | FileCheck %s

// ReLU6 as torch-mlir exports it: a maximum with zero, then a minimum with
// six. Only the input of the maximum is annotated. The minimum reads the
// range of that input clamped below at zero.

// CHECK: func.func @relu6
// CHECK: linalg.generic
// CHECK-SAME: domain_lower = -2.387600e+00 : f64
// CHECK-SAME: domain_upper = 7.500000e+00 : f64
// CHECK: linalg.generic
// CHECK-SAME: domain_lower = 0.000000e+00 : f64
// CHECK-SAME: domain_upper = 7.500000e+00 : f64
// CHECK-NOT: mlir.user
func.func @relu6(%x: tensor<4xf32> {mlir.user = {domain_lower = -2.3876 : f64, domain_upper = 7.5 : f64, secret.secret}}) -> tensor<4xf32> {
  %zero = arith.constant dense<0.0> : tensor<f32>
  %six = arith.constant dense<6.0> : tensor<f32>
  %empty = tensor.empty() : tensor<4xf32>
  %lower = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%x, %zero : tensor<4xf32>, tensor<f32>) outs(%empty : tensor<4xf32>) {
  ^bb0(%in: f32, %bound: f32, %out: f32):
    %above = arith.cmpf ogt, %in, %bound : f32
    %max = arith.select %above, %in, %bound : f32
    linalg.yield %max : f32
  } -> tensor<4xf32>
  %upper = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%six, %lower : tensor<f32>, tensor<4xf32>) outs(%empty : tensor<4xf32>) {
  ^bb0(%bound: f32, %in: f32, %out: f32):
    %below = arith.cmpf olt, %bound, %in : f32
    %min = arith.select %below, %bound, %in : f32
    linalg.yield %min : f32
  } -> tensor<4xf32>
  return %upper : tensor<4xf32>
}

// An operation that is not a clamp passes no range on: the second ReLU has
// no domain.

// CHECK: func.func @not_a_clamp
// CHECK: linalg.generic
// CHECK-SAME: domain_lower = -2.000000e+00 : f64
// CHECK: linalg.generic
// CHECK-NOT: domain_lower
// CHECK: return
func.func @not_a_clamp(%x: tensor<4xf32> {mlir.user = {domain_lower = -2.0 : f64, domain_upper = 2.0 : f64, secret.secret}}) -> tensor<4xf32> {
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<4xf32>
  %square = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%x : tensor<4xf32>) outs(%empty : tensor<4xf32>) {
  ^bb0(%in: f32, %out: f32):
    %mul = arith.mulf %in, %in : f32
    linalg.yield %mul : f32
  } -> tensor<4xf32>
  %relu = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%square : tensor<4xf32>) outs(%empty : tensor<4xf32>) {
  ^bb0(%in: f32, %out: f32):
    %above = arith.cmpf ugt, %in, %zero : f32
    %max = arith.select %above, %in, %zero : f32
    linalg.yield %max : f32
  } -> tensor<4xf32>
  return %relu : tensor<4xf32>
}

// aten.clamp in one generic: a maximum with the lower bound, then a minimum
// of its result with the upper bound. The generic keeps the domain of its
// input, and the ReLU that reads it gets the clamped range.

// CHECK: func.func @clamp_in_one_generic
// CHECK: linalg.generic
// CHECK-SAME: domain_lower = -8.000000e+00 : f64
// CHECK-SAME: domain_upper = 8.000000e+00 : f64
// CHECK: linalg.generic
// CHECK-SAME: domain_lower = -1.000000e+00 : f64
// CHECK-SAME: domain_upper = 6.000000e+00 : f64
func.func @clamp_in_one_generic(%x: tensor<4xf32> {mlir.user = {domain_lower = -8.0 : f64, domain_upper = 8.0 : f64, secret.secret}}) -> tensor<4xf32> {
  %lo = arith.constant -1.0 : f32
  %hi = arith.constant 6.0 : f32
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<4xf32>
  %clamp = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%x : tensor<4xf32>) outs(%empty : tensor<4xf32>) {
  ^bb0(%in: f32, %out: f32):
    %below = arith.cmpf ult, %in, %lo : f32
    %raised = arith.select %below, %lo, %in : f32
    %above = arith.cmpf ugt, %raised, %hi : f32
    %clamped = arith.select %above, %hi, %raised : f32
    linalg.yield %clamped : f32
  } -> tensor<4xf32>
  %relu = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%clamp : tensor<4xf32>) outs(%empty : tensor<4xf32>) {
  ^bb0(%in: f32, %out: f32):
    %above = arith.cmpf ugt, %in, %zero : f32
    %max = arith.select %above, %in, %zero : f32
    linalg.yield %max : f32
  } -> tensor<4xf32>
  return %relu : tensor<4xf32>
}

// An annotation without bounds on the maximum does not stop its clamped
// range.

// CHECK: func.func @annotation_without_bounds
// CHECK: linalg.generic
// CHECK: linalg.generic
// CHECK-SAME: domain_lower = 0.000000e+00 : f64
// CHECK-SAME: domain_upper = 7.500000e+00 : f64
// CHECK-NOT: mlir.user
func.func @annotation_without_bounds(%x: tensor<4xf32> {mlir.user = {domain_lower = -2.0 : f64, domain_upper = 7.5 : f64, secret.secret}}) -> tensor<4xf32> {
  %zero = arith.constant dense<0.0> : tensor<f32>
  %six = arith.constant dense<6.0> : tensor<f32>
  %empty = tensor.empty() : tensor<4xf32>
  %lower = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"], mlir.user = [{}]} ins(%x, %zero : tensor<4xf32>, tensor<f32>) outs(%empty : tensor<4xf32>) {
  ^bb0(%in: f32, %bound: f32, %out: f32):
    %above = arith.cmpf ogt, %in, %bound : f32
    %max = arith.select %above, %in, %bound : f32
    linalg.yield %max : f32
  } -> tensor<4xf32>
  %upper = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%six, %lower : tensor<f32>, tensor<4xf32>) outs(%empty : tensor<4xf32>) {
  ^bb0(%bound: f32, %in: f32, %out: f32):
    %below = arith.cmpf olt, %bound, %in : f32
    %min = arith.select %below, %bound, %in : f32
    linalg.yield %min : f32
  } -> tensor<4xf32>
  return %upper : tensor<4xf32>
}
