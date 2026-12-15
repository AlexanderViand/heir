// RUN: heir-opt %s | heir-opt | FileCheck %s

// CHECK: func.func @max_pool_2d
// CHECK: kernel.max_pool_2d %{{.*}} {channels = 4 : i64, height = 8 : i64, kernel_height = 3 : i64, kernel_width = 3 : i64, num_slots = 1024 : i64, padding = 1 : i64, stride = 2 : i64, value_bound = 4.000000e+00 : f64, width = 8 : i64} : tensor<1x1024xf32> -> tensor<1x1024xf32>
// CHECK: func.func @even_kernel_half_padding
// CHECK: kernel.max_pool_2d %{{.*}} {{{.*}}kernel_height = 2 : i64{{.*}}padding = 1 : i64
// CHECK: func.func @prepare_max_pool_2d
// CHECK: kernel.prepare_max_pool_2d {{.*}} : <level = 12, levels_to_drop = 8>
// CHECK: func.func @apply_max_pool_2d
// CHECK: kernel.apply_max_pool %{{.*}}, %{{.*}} : tensor<1x1024xf32>, !kernel.prepared_max_pool_2d<level = 12, levels_to_drop = 8> -> tensor<1x1024xf32>
func.func @max_pool_2d(%ct: tensor<1x1024xf32>) -> tensor<1x1024xf32> {
  %0 = kernel.max_pool_2d %ct {num_slots = 1024 : i64, channels = 4 : i64, height = 8 : i64, width = 8 : i64, kernel_height = 3 : i64, kernel_width = 3 : i64, stride = 2 : i64, padding = 1 : i64, value_bound = 4.0 : f64} : tensor<1x1024xf32> -> tensor<1x1024xf32>
  return %0 : tensor<1x1024xf32>
}
// PyTorch's MaxPool2d(2, padding=1): each window reads one row and one column
// of the image.
func.func @even_kernel_half_padding(%ct: tensor<1x1024xf32>) -> tensor<1x1024xf32> {
  %0 = kernel.max_pool_2d %ct {num_slots = 1024 : i64, channels = 4 : i64, height = 8 : i64, width = 8 : i64, kernel_height = 2 : i64, kernel_width = 2 : i64, stride = 2 : i64, padding = 1 : i64, value_bound = 4.0 : f64} : tensor<1x1024xf32> -> tensor<1x1024xf32>
  return %0 : tensor<1x1024xf32>
}

func.func @prepare_max_pool_2d() -> !kernel.prepared_max_pool_2d<level = 12, levels_to_drop = 8> {
  %0 = kernel.prepare_max_pool_2d {num_slots = 1024 : i64, channels = 4 : i64, height = 8 : i64, width = 8 : i64, kernel_height = 2 : i64, kernel_width = 2 : i64, stride = 2 : i64, value_bound = 4.0 : f64} : !kernel.prepared_max_pool_2d<level = 12, levels_to_drop = 8>
  return %0 : !kernel.prepared_max_pool_2d<level = 12, levels_to_drop = 8>
}
func.func @apply_max_pool_2d(%ct: tensor<1x1024xf32>, %pool: !kernel.prepared_max_pool_2d<level = 12, levels_to_drop = 8>) -> tensor<1x1024xf32> {
  %0 = kernel.apply_max_pool %ct, %pool : tensor<1x1024xf32>, !kernel.prepared_max_pool_2d<level = 12, levels_to_drop = 8> -> tensor<1x1024xf32>
  return %0 : tensor<1x1024xf32>
}
