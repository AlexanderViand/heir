// RUN: heir-opt --import-user-annotations %s | FileCheck %s

// The argument's annotation marks it secret and gives its range, which is the
// domain of the ReLU that reads it.

// CHECK: func.func @relu
// CHECK-SAME: (%[[x:.*]]: tensor<4xf32> {secret.secret})
// CHECK-NOT: mlir.user
// CHECK: linalg.generic
// CHECK-SAME: domain_lower = -5.625200e+00 : f64
// CHECK-SAME: domain_upper = 6.500000e+00 : f64
// CHECK-NOT: mlir.user
func.func @relu(%x: tensor<4xf32> {mlir.user = {domain_lower = -5.6252 : f64, domain_upper = 6.5 : f64, secret.secret}}) -> tensor<4xf32> {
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
