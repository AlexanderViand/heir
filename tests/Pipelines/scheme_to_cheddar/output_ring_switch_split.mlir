// RUN: heir-opt %s --annotate-module="backend=cheddar scheme=ckks" --mlir-to-ckks="min-slot-count=16384 enable-split-preprocessing=true" --scheme-to-cheddar="entry-function=matvec runtime=cyclops output-ring-switch=true" | FileCheck %s
// RUN: heir-opt %s --annotate-module="backend=cheddar scheme=ckks" --mlir-to-ckks="min-slot-count=16384 enable-split-preprocessing=true" --scheme-to-cheddar="entry-function=matvec runtime=cyclops output-ring-switch=true insert-debug-handler-calls=true" | FileCheck %s --check-prefix=DEBUG
// REQUIRES: cyclops-planner

// With split preprocessing, @matvec only calls @matvec__preprocessed, which
// the server evaluates; the switch goes there, and both return the result in
// the smaller ring.

// CHECK: func.func @matvec__preprocessed(
// CHECK: cheddar.ring_switch {{.*}}ringLogDegree = 13
// CHECK: func.func @matvec(
// CHECK-NOT: cheddar.ring_switch
// CHECK: call @matvec__preprocessed
// CHECK: func.func @matvec__setup() {{.*}}cheddar.output_ring_log_degrees = array<i64: 13>

func.func @matvec(%arg0 : tensor<4xf32> {secret.secret}) -> tensor<4xf32> {
  %matrix = arith.constant dense<[[0.0, 1.0, 2.0, 3.0],
                                  [4.0, 5.0, 6.0, 7.0],
                                  [8.0, 9.0, 10.0, 11.0],
                                  [12.0, 13.0, 14.0, 15.0]]> : tensor<4x4xf32>
  %out = arith.constant dense<0.0> : tensor<4xf32>
  %0 = linalg.matvec ins(%matrix, %arg0 : tensor<4x4xf32>, tensor<4xf32>) outs(%out : tensor<4xf32>) -> tensor<4xf32>
  return %0 : tensor<4xf32>
}


// With debug-handler calls, @matvec checkpoints the result of its call to
// @matvec__preprocessed, and that checkpoint decrypts in the scheme's ring, so
// the result stays there.
// DEBUG-NOT: ring_switch
// DEBUG: func.func @matvec(
// DEBUG: call @matvec__preprocessed
// DEBUG: call @__heir_debug
// DEBUG-NOT: ring_switch
// DEBUG-NOT: output_ring_log_degrees
