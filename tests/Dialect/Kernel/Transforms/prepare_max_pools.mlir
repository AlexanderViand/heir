// REQUIRES: cyclops-planner
// RUN: heir-opt --split-input-file --prepare-max-pools %s | FileCheck %s

// A window of 2 over 32 of 64 slots drops 3 levels in Cyclops' MaxPool
// planner (Cyclops f8b6b7b8), from level 4 to level 1. The prepared type
// records both, and the apply takes the analysis attributes.

#enc = #lwe.inverse_canonical_encoding<scaling_factor = 45>
#key = #lwe.key<>
#chain_in = #lwe.modulus_chain<elements = <36028797018652673 : i64, 35184372121601 : i64, 35184372088833 : i64, 35184371826689 : i64, 35184371761153 : i64>, current = 4>
#chain_out = #lwe.modulus_chain<elements = <36028797018652673 : i64, 35184372121601 : i64, 35184372088833 : i64, 35184371826689 : i64, 35184371761153 : i64>, current = 1>
#rf = #polynomial.ring<coefficientType = f64, polynomialModulus = <1 + x**1024>>
!rns_in = !rns.rns<!mod_arith.int<36028797018652673 : i64>, !mod_arith.int<35184372121601 : i64>, !mod_arith.int<35184372088833 : i64>, !mod_arith.int<35184371826689 : i64>, !mod_arith.int<35184371761153 : i64>>
!rns_out = !rns.rns<!mod_arith.int<36028797018652673 : i64>, !mod_arith.int<35184372121601 : i64>>
#rr_in = #polynomial.ring<coefficientType = !rns_in, polynomialModulus = <1 + x**1024>>
#rr_out = #polynomial.ring<coefficientType = !rns_out, polynomialModulus = <1 + x**1024>>
#cs_in = #lwe.ciphertext_space<ring = #rr_in, encryption_type = mix>
#cs_out = #lwe.ciphertext_space<ring = #rr_out, encryption_type = mix>
!ct_in = !lwe.lwe_ciphertext<plaintext_space = <ring = #rf, encoding = #enc>, ciphertext_space = #cs_in, key = #key, modulus_chain = #chain_in>
!ct_out = !lwe.lwe_ciphertext<plaintext_space = <ring = #rf, encoding = #enc>, ciphertext_space = #cs_out, key = #key, modulus_chain = #chain_out>

// CHECK: func.func @split
// CHECK: %[[POOL:.*]] = kernel.prepare_max_pool {input_length = 32 : i64, num_slots = 64 : i64, stride = 2 : i64, value_bound = 5.000000e-01 : f64, window_size = 2 : i64} : <level = 4, levels_to_drop = 3>
// CHECK: %[[OUT:.*]] = kernel.apply_max_pool %arg0, %[[POOL]] {kernel.test} : tensor<1x!{{.*}}>, !kernel.prepared_max_pool<level = 4, levels_to_drop = 3> -> tensor<1x!{{.*}}>
// CHECK-NOT: kernel.max_pool
// CHECK: return %[[OUT]]
module attributes {backend.cheddar, scheme.ckks} {
  func.func @split(%arg0: tensor<1x!ct_in>) -> tensor<1x!ct_out> {
    %0 = kernel.max_pool %arg0 {num_slots = 64 : i64, input_length = 32 : i64, window_size = 2 : i64, stride = 2 : i64, value_bound = 0.5 : f64, kernel.test} : tensor<1x!ct_in> -> tensor<1x!ct_out>
    return %0 : tensor<1x!ct_out>
  }
}

// -----

// A backend without a max pool kernel keeps the pool.

#enc = #lwe.inverse_canonical_encoding<scaling_factor = 45>
#key = #lwe.key<>
#chain_in = #lwe.modulus_chain<elements = <36028797018652673 : i64, 35184372121601 : i64, 35184372088833 : i64, 35184371826689 : i64, 35184371761153 : i64>, current = 4>
#chain_out = #lwe.modulus_chain<elements = <36028797018652673 : i64, 35184372121601 : i64, 35184372088833 : i64, 35184371826689 : i64, 35184371761153 : i64>, current = 1>
#rf = #polynomial.ring<coefficientType = f64, polynomialModulus = <1 + x**1024>>
!rns_in = !rns.rns<!mod_arith.int<36028797018652673 : i64>, !mod_arith.int<35184372121601 : i64>, !mod_arith.int<35184372088833 : i64>, !mod_arith.int<35184371826689 : i64>, !mod_arith.int<35184371761153 : i64>>
!rns_out = !rns.rns<!mod_arith.int<36028797018652673 : i64>, !mod_arith.int<35184372121601 : i64>>
#rr_in = #polynomial.ring<coefficientType = !rns_in, polynomialModulus = <1 + x**1024>>
#rr_out = #polynomial.ring<coefficientType = !rns_out, polynomialModulus = <1 + x**1024>>
#cs_in = #lwe.ciphertext_space<ring = #rr_in, encryption_type = mix>
#cs_out = #lwe.ciphertext_space<ring = #rr_out, encryption_type = mix>
!ct_in = !lwe.lwe_ciphertext<plaintext_space = <ring = #rf, encoding = #enc>, ciphertext_space = #cs_in, key = #key, modulus_chain = #chain_in>
!ct_out = !lwe.lwe_ciphertext<plaintext_space = <ring = #rf, encoding = #enc>, ciphertext_space = #cs_out, key = #key, modulus_chain = #chain_out>

// CHECK: func.func @no_kernel
// CHECK: kernel.max_pool
// CHECK-NOT: kernel.prepare_max_pool
module attributes {backend.lattigo, scheme.ckks} {
  func.func @no_kernel(%arg0: tensor<1x!ct_in>) -> tensor<1x!ct_out> {
    %0 = kernel.max_pool %arg0 {num_slots = 64 : i64, input_length = 32 : i64, window_size = 2 : i64, stride = 2 : i64, value_bound = 0.5 : f64} : tensor<1x!ct_in> -> tensor<1x!ct_out>
    return %0 : tensor<1x!ct_out>
  }
}
