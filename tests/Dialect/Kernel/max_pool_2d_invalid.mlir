// RUN: heir-opt --split-input-file --verify-diagnostics %s

func.func @too_many_slots(%ct: tensor<1x256xf32>) -> tensor<1x256xf32> {
  // expected-error@below {{the input and the output must fit num_slots (256)}}
  %0 = kernel.max_pool_2d %ct {num_slots = 256 : i64, channels = 8 : i64, height = 8 : i64, width = 8 : i64, kernel_height = 2 : i64, kernel_width = 2 : i64, stride = 2 : i64, value_bound = 1.0 : f64} : tensor<1x256xf32> -> tensor<1x256xf32>
  return %0 : tensor<1x256xf32>
}

// -----

// With a padding of 2, the first window of the 2x2 kernel reads only padding.
func.func @window_of_only_padding(%ct: tensor<1x256xf32>) -> tensor<1x256xf32> {
  // expected-error@below {{each window must read at least one value of the image}}
  %0 = kernel.max_pool_2d %ct {num_slots = 256 : i64, channels = 1 : i64, height = 8 : i64, width = 8 : i64, kernel_height = 2 : i64, kernel_width = 2 : i64, stride = 2 : i64, padding = 2 : i64, value_bound = 1.0 : f64} : tensor<1x256xf32> -> tensor<1x256xf32>
  return %0 : tensor<1x256xf32>
}

// -----

// The dilated taps of the 1x1 image's windows skip over the image.
func.func @dilated_window_of_only_padding(%ct: tensor<1x256xf32>) -> tensor<1x256xf32> {
  // expected-error@below {{each window must read at least one value of the image}}
  %0 = kernel.max_pool_2d %ct {num_slots = 256 : i64, channels = 1 : i64, height = 1 : i64, width = 1 : i64, kernel_height = 2 : i64, kernel_width = 2 : i64, stride = 1 : i64, padding = 2 : i64, dilation = 3 : i64, value_bound = 1.0 : f64} : tensor<1x256xf32> -> tensor<1x256xf32>
  return %0 : tensor<1x256xf32>
}

// -----

func.func @bound(%ct: tensor<1x256xf32>) -> tensor<1x256xf32> {
  // expected-error@below {{value_bound must be positive and finite}}
  %0 = kernel.max_pool_2d %ct {num_slots = 256 : i64, channels = 1 : i64, height = 8 : i64, width = 8 : i64, kernel_height = 2 : i64, kernel_width = 2 : i64, stride = 2 : i64, value_bound = 0.0 : f64} : tensor<1x256xf32> -> tensor<1x256xf32>
  return %0 : tensor<1x256xf32>
}
