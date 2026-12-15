// RUN: heir-opt --import-user-annotations %s | FileCheck %s

// InlineActivations copies the attributes of a call to an activation to the
// operations of the activation, so such a call gets the domain. A call to
// another function gets no domain.

// CHECK: func.func @calls
// CHECK: call @relu(
// CHECK-SAME: domain_lower = -5.000000e+00 : f64
// CHECK-SAME: domain_upper = 5.000000e+00 : f64
// CHECK: call @relu_8(
// CHECK-SAME: domain_lower = -5.000000e+00 : f64
// CHECK-SAME: domain_upper = 5.000000e+00 : f64
// CHECK: call @other(
// CHECK-NOT: domain_lower
// CHECK: return
func.func private @relu(%arg0: tensor<4xf32>) -> tensor<4xf32> {
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<4xf32>
  %relu = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%arg0 : tensor<4xf32>) outs(%empty : tensor<4xf32>) {
  ^bb0(%in: f32, %out: f32):
    %above = arith.cmpf ugt, %in, %zero : f32
    %max = arith.select %above, %in, %zero : f32
    linalg.yield %max : f32
  } -> tensor<4xf32>
  return %relu : tensor<4xf32>
}

func.func private @relu_8(%arg0: tensor<4xf32>) -> tensor<4xf32> {
  %relu = func.call @relu(%arg0) : (tensor<4xf32>) -> tensor<4xf32>
  return %relu : tensor<4xf32>
}

func.func private @other(%arg0: tensor<4xf32>) -> tensor<4xf32> {
  return %arg0 : tensor<4xf32>
}

func.func @calls(%x: tensor<4xf32> {mlir.user = {domain_lower = -5.0 : f64, domain_upper = 5.0 : f64, secret.secret}}) -> (tensor<4xf32>, tensor<4xf32>, tensor<4xf32>) {
  %a = func.call @relu(%x) : (tensor<4xf32>) -> tensor<4xf32>
  %b = func.call @relu_8(%x) : (tensor<4xf32>) -> tensor<4xf32>
  %c = func.call @other(%x) : (tensor<4xf32>) -> tensor<4xf32>
  return %a, %b, %c : tensor<4xf32>, tensor<4xf32>, tensor<4xf32>
}
