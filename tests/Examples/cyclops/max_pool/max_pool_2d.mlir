// A MaxPool2d(2) over 4 channels of 8x8 values in [-3, 5], in the form that
// torch-mlir produces: a -inf init, then linalg.pooling_nchw_max.
func.func @max_pool(%arg0: tensor<1x4x8x8xf32> {secret.secret}) -> tensor<1x4x4x4xf32> {
  %neg_inf = arith.constant 0xFF800000 : f32
  %0 = tensor.empty() : tensor<1x4x4x4xf32>
  %1 = linalg.fill ins(%neg_inf : f32) outs(%0 : tensor<1x4x4x4xf32>) -> tensor<1x4x4x4xf32>
  %window = tensor.empty() : tensor<2x2xf32>
  %2 = linalg.pooling_nchw_max {dilations = dense<1> : vector<2xi64>, domain_lower = -3.0 : f64, domain_upper = 5.0 : f64, strides = dense<2> : vector<2xi64>} ins(%arg0, %window : tensor<1x4x8x8xf32>, tensor<2x2xf32>) outs(%1 : tensor<1x4x4x4xf32>) -> tensor<1x4x4x4xf32>
  return %2 : tensor<1x4x4x4xf32>
}
