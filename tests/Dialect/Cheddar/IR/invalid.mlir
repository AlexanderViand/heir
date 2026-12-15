// RUN: heir-opt --split-input-file --verify-diagnostics %s

!ciphertext = !cheddar.ciphertext
!context = !cheddar.context
!evk_map = !cheddar.evk_map
!ui = !cheddar.user_interface

// (0, 0) is the "let the runtime plan the split" encoding. A single zero names
// no grid at all.
func.func @half_planned_grid(%ctx: !context, %ct: tensor<!ciphertext>, %evk: !evk_map, %diagonals: tensor<2x8xf32>) -> tensor<!ciphertext> {
  %d0 = tensor.empty() : tensor<!ciphertext>
  // expected-error@below {{bs and gs must be positive, or both zero to let the runtime plan the split}}
  %0 = cheddar.linear_transform %ctx, %ct, %evk, %diagonals, %d0 {diagonal_indices = array<i32: 0, 1>, level = 1 : i64, bs = 0 : i64, gs = 2 : i64} : (!context, tensor<!ciphertext>, !evk_map, tensor<2x8xf32>, tensor<!ciphertext>) -> tensor<!ciphertext>
  return %0 : tensor<!ciphertext>
}

// -----

!ciphertext = !cheddar.ciphertext
!context = !cheddar.context
!evk_map = !cheddar.evk_map

// min_ks generates only the two progression-stride keys, which needs a known
// baby/giant split.
func.func @planned_grid_with_min_ks(%ctx: !context, %ct: tensor<!ciphertext>, %evk: !evk_map, %diagonals: tensor<2x8xf32>) -> tensor<!ciphertext> {
  %d0 = tensor.empty() : tensor<!ciphertext>
  // expected-error@below {{min_ks needs a known baby/giant split}}
  %0 = cheddar.linear_transform %ctx, %ct, %evk, %diagonals, %d0 {diagonal_indices = array<i32: 0, 1>, level = 1 : i64, bs = 0 : i64, gs = 0 : i64, min_ks = true} : (!context, tensor<!ciphertext>, !evk_map, tensor<2x8xf32>, tensor<!ciphertext>) -> tensor<!ciphertext>
  return %0 : tensor<!ciphertext>
}

// -----

!context = !cheddar.context
!ui = !cheddar.user_interface

func.func @transform_keys_bad_width(%ctx: tensor<!context>, %ui: tensor<!ui>) -> tensor<!ui> {
  // expected-error@below {{width must be a positive power of two}}
  %0 = cheddar.prepare_linear_transform_keys %ctx, %ui {diagonal_indices = array<i32: 0, 3>, width = 6 : i64, level = 1 : i64} : (tensor<!context>, tensor<!ui>) -> tensor<!ui>
  return %0 : tensor<!ui>
}

// -----

!context = !cheddar.context
!ui = !cheddar.user_interface

func.func @transform_keys_duplicate_diagonal(%ctx: tensor<!context>, %ui: tensor<!ui>) -> tensor<!ui> {
  // expected-error@below {{duplicate normalized diagonal index 3}}
  %0 = cheddar.prepare_linear_transform_keys %ctx, %ui {diagonal_indices = array<i32: 3, 11>, width = 8 : i64, level = 1 : i64} : (tensor<!context>, tensor<!ui>) -> tensor<!ui>
  return %0 : tensor<!ui>
}

// -----

func.func @relinearize_from_map_without_level(%ctx: !cheddar.context, %evk: !cheddar.evk_map, %ct: tensor<!cheddar.ciphertext>, %out: tensor<!cheddar.ciphertext>) -> tensor<!cheddar.ciphertext> {
  // expected-error@+1 {{takes its multiplication key from an evaluation-key map and needs the level to look it up for}}
  %0 = cheddar.relinearize %ctx, %ct, %evk, %out : (!cheddar.context, tensor<!cheddar.ciphertext>, !cheddar.evk_map, tensor<!cheddar.ciphertext>) -> tensor<!cheddar.ciphertext>
  return %0 : tensor<!cheddar.ciphertext>
}

// -----

!context = !cheddar.context
!ui = !cheddar.user_interface

// Only the Cyclops client derives its secrets from a seed.
func.func @secret_seed_without_client_context(%ctx: tensor<!context>, %seed: !cheddar.secret_seed, %ui: tensor<!ui>) -> tensor<!ui> {
  // expected-error@below {{a secret seed requires a Cyclops client context}}
  %0 = cheddar.create_user_interface %ctx, %seed, %ui : (tensor<!context>, !cheddar.secret_seed, tensor<!ui>) -> tensor<!ui>
  return %0 : tensor<!ui>
}

// -----

!pool = tensor<!cheddar.max_pool>

func.func @max_pool_consumes_more_than_its_level(%ctx: !cheddar.boot_context, %dest: !pool) -> !pool {
  // expected-error@below {{level consumption 3 exceeds the input level 2}}
  %0 = cheddar.prepare_max_pool %ctx, %dest {num_slots = 64 : i64, input_length = 32 : i64, window_size = 2 : i64, stride = 2 : i64, dilation = 1 : i64, ceil_mode = false, level = 2 : i64, levelConsumption = 3 : i64, value_bound = 0.5 : f64} : (!cheddar.boot_context, !pool) -> !pool
  return %0 : !pool
}

// -----

// The memref form has no result to check, so the destination type must match
// the 1-D pool that the op constructs.
func.func @max_pool_into_2d_destination(%ctx: !cheddar.boot_context, %dest: memref<!cheddar.max_pool_2d>) {
  // expected-error@below {{operand #1 must be}}
  cheddar.prepare_max_pool %ctx, %dest {num_slots = 64 : i64, input_length = 32 : i64, window_size = 2 : i64, stride = 2 : i64, dilation = 1 : i64, ceil_mode = false, level = 4 : i64, levelConsumption = 3 : i64, value_bound = 0.5 : f64} : (!cheddar.boot_context, memref<!cheddar.max_pool_2d>) -> ()
  return
}
