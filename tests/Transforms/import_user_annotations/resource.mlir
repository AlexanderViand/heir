// RUN: heir-opt --import-user-annotations %s | FileCheck %s

// torch-mlir exports tensor literals, such as the bounds of a clamp, as
// resources. The minimum of ReLU6 reads the range of the annotated input
// clamped below at zero.

// CHECK: func.func @relu6
// CHECK: linalg.generic
// CHECK-SAME: domain_lower = -2.387600e+00 : f64
// CHECK-SAME: domain_upper = 7.500000e+00 : f64
// CHECK: linalg.generic
// CHECK-SAME: domain_lower = 0.000000e+00 : f64
// CHECK-SAME: domain_upper = 7.500000e+00 : f64
func.func @relu6(%x: tensor<4xf32> {mlir.user = {domain_lower = -2.3876 : f64, domain_upper = 7.5 : f64, secret.secret}}) -> tensor<4xf32> {
  %zero = arith.constant dense_resource<zero> : tensor<f32>
  %six = arith.constant dense_resource<six> : tensor<f32>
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

{-#
  dialect_resources: {
    builtin: {
      zero: "0x0400000000000000",
      six: "0x040000000000C040"
    }
  }
#-}
