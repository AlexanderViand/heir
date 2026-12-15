// RUN: heir-opt --import-user-annotations %s | FileCheck %s

// Later passes copy the domain of a generic to the operations in its body.
// The tanh of a GELU reads a polynomial of the input, so the range of the
// input is not its domain, and the generic gets no domain.

// CHECK: func.func @gelu_tanh
// CHECK: linalg.generic
// CHECK-NOT: domain_lower
// CHECK: return
func.func @gelu_tanh(%x: tensor<4xf32> {mlir.user = {domain_lower = -4.0 : f64, domain_upper = 4.0 : f64, secret.secret}}) -> tensor<4xf32> {
  %half = arith.constant 0.5 : f32
  %one = arith.constant 1.0 : f32
  %scale = arith.constant 0.797884583 : f32
  %coeff = arith.constant 4.471500e-02 : f32
  %empty = tensor.empty() : tensor<4xf32>
  %gelu = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%x : tensor<4xf32>) outs(%empty : tensor<4xf32>) {
  ^bb0(%in: f32, %out: f32):
    %square = arith.mulf %in, %in : f32
    %cube = arith.mulf %square, %in : f32
    %term = arith.mulf %cube, %coeff : f32
    %sum = arith.addf %in, %term : f32
    %arg = arith.mulf %sum, %scale : f32
    %tanh = math.tanh %arg : f32
    %shifted = arith.addf %tanh, %one : f32
    %halved = arith.mulf %in, %half : f32
    %result = arith.mulf %halved, %shifted : f32
    linalg.yield %result : f32
  } -> tensor<4xf32>
  return %gelu : tensor<4xf32>
}

// Arithmetic on the result of a ReLU reads no domain, so the generic keeps
// the domain of its input.

// CHECK: func.func @relu_then_add
// CHECK: linalg.generic
// CHECK-SAME: domain_lower = -3.000000e+00 : f64
// CHECK-SAME: domain_upper = 3.000000e+00 : f64
func.func @relu_then_add(%x: tensor<4xf32> {mlir.user = {domain_lower = -3.0 : f64, domain_upper = 3.0 : f64, secret.secret}}) -> tensor<4xf32> {
  %zero = arith.constant 0.0 : f32
  %one = arith.constant 1.0 : f32
  %empty = tensor.empty() : tensor<4xf32>
  %relu = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%x : tensor<4xf32>) outs(%empty : tensor<4xf32>) {
  ^bb0(%in: f32, %out: f32):
    %above = arith.cmpf ugt, %in, %zero : f32
    %max = arith.select %above, %in, %zero : f32
    %shifted = arith.addf %max, %one : f32
    linalg.yield %shifted : f32
  } -> tensor<4xf32>
  return %relu : tensor<4xf32>
}

// The maximum of an annotated input and an input with no range has no known
// domain.

// CHECK: func.func @unannotated_operand
// CHECK: linalg.generic
// CHECK-NOT: domain_lower
// CHECK: return
func.func @unannotated_operand(%x: tensor<4xf32> {mlir.user = {domain_lower = -3.0 : f64, domain_upper = 3.0 : f64, secret.secret}}, %y: tensor<4xf32>) -> tensor<4xf32> {
  %empty = tensor.empty() : tensor<4xf32>
  %max = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%x, %y : tensor<4xf32>, tensor<4xf32>) outs(%empty : tensor<4xf32>) {
  ^bb0(%a: f32, %b: f32, %out: f32):
    %above = arith.cmpf ogt, %a, %b : f32
    %larger = arith.select %above, %a, %b : f32
    linalg.yield %larger : f32
  } -> tensor<4xf32>
  return %max : tensor<4xf32>
}

// torch-mlir exports a sigmoid as 1 / (1 + exp(-x)). ActivationCanonicalizations
// replaces it by one function of x, so the generic keeps the domain of x.

// CHECK: func.func @sigmoid
// CHECK: linalg.generic
// CHECK-SAME: domain_lower = -6.000000e+00 : f64
// CHECK-SAME: domain_upper = 5.000000e+00 : f64
func.func @sigmoid(%x: tensor<4xf32> {mlir.user = {domain_lower = -6.0 : f64, domain_upper = 5.0 : f64, secret.secret}}) -> tensor<4xf32> {
  %empty = tensor.empty() : tensor<4xf32>
  %sigmoid = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%x : tensor<4xf32>) outs(%empty : tensor<4xf32>) {
  ^bb0(%in: f32, %out: f32):
    %neg = arith.negf %in : f32
    %one = arith.constant 1.0 : f32
    %exp = math.exp %neg : f32
    %sum = arith.addf %exp, %one : f32
    %result = arith.divf %one, %sum : f32
    linalg.yield %result : f32
  } -> tensor<4xf32>
  return %sigmoid : tensor<4xf32>
}

// An exponential of the negated input that is no part of a sigmoid reads -x,
// so the generic gets no domain.

// CHECK: func.func @exp_of_negation
// CHECK: linalg.generic
// CHECK-NOT: domain_lower
// CHECK: return
func.func @exp_of_negation(%x: tensor<4xf32> {mlir.user = {domain_lower = -6.0 : f64, domain_upper = 5.0 : f64, secret.secret}}) -> tensor<4xf32> {
  %empty = tensor.empty() : tensor<4xf32>
  %exp = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%x : tensor<4xf32>) outs(%empty : tensor<4xf32>) {
  ^bb0(%in: f32, %out: f32):
    %neg = arith.negf %in : f32
    %result = math.exp %neg : f32
    linalg.yield %result : f32
  } -> tensor<4xf32>
  return %exp : tensor<4xf32>
}

// The running value of a maximum reduction is its initial value or an element
// of the input, so the generic keeps the domain of its input.

// CHECK: func.func @max_reduction
// CHECK: linalg.generic
// CHECK-SAME: domain_lower = -3.000000e+00 : f64
// CHECK-SAME: domain_upper = 5.000000e+00 : f64
func.func @max_reduction(%x: tensor<4x8xf32> {mlir.user = {domain_lower = -3.0 : f64, domain_upper = 5.0 : f64, secret.secret}}) -> tensor<4xf32> {
  %neg_inf = arith.constant 0xFF800000 : f32
  %empty = tensor.empty() : tensor<4xf32>
  %init = linalg.fill ins(%neg_inf : f32) outs(%empty : tensor<4xf32>) -> tensor<4xf32>
  %max = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%x : tensor<4x8xf32>) outs(%init : tensor<4xf32>) {
  ^bb0(%in: f32, %acc: f32):
    %above = arith.cmpf ogt, %in, %acc : f32
    %larger = arith.select %above, %in, %acc : f32
    linalg.yield %larger : f32
  } -> tensor<4xf32>
  return %max : tensor<4xf32>
}

// A conversion between float types keeps the value, so the ReLU that reads
// its result reads the range of the input.

// CHECK: func.func @relu_after_conversion
// CHECK: linalg.generic
// CHECK-SAME: domain_lower = -3.000000e+00 : f64
// CHECK-SAME: domain_upper = 3.000000e+00 : f64
func.func @relu_after_conversion(%x: tensor<4xf64> {mlir.user = {domain_lower = -3.0 : f64, domain_upper = 3.0 : f64, secret.secret}}) -> tensor<4xf32> {
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<4xf32>
  %relu = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%x : tensor<4xf64>) outs(%empty : tensor<4xf32>) {
  ^bb0(%in: f64, %out: f32):
    %narrow = arith.truncf %in : f64 to f32
    %above = arith.cmpf ugt, %narrow, %zero : f32
    %max = arith.select %above, %narrow, %zero : f32
    linalg.yield %max : f32
  } -> tensor<4xf32>
  return %relu : tensor<4xf32>
}
