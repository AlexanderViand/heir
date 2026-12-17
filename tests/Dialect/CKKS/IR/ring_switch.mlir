// RUN: heir-opt --verify-diagnostics --split-input-file %s | FileCheck %s

!Z1095233372161_i64_ = !mod_arith.int<1095233372161 : i64>
!Z65537_i64_ = !mod_arith.int<65537 : i64>
!rns_L0_ = !rns.rns<!Z1095233372161_i64_>

#encoding = #lwe.inverse_canonical_encoding<scaling_factor = 45>
#key = #lwe.key<>
#chain = #lwe.modulus_chain<elements = <1095233372161 : i64, 1032955396097 : i64>, current = 0>

#pt_ring_1024 = #polynomial.ring<coefficientType = !Z65537_i64_, polynomialModulus = <1 + x**1024>>
#ct_ring_1024 = #polynomial.ring<coefficientType = !rns_L0_, polynomialModulus = <1 + x**1024>>
#pt_ring_256 = #polynomial.ring<coefficientType = !Z65537_i64_, polynomialModulus = <1 + x**256>>
#ct_ring_256 = #polynomial.ring<coefficientType = !rns_L0_, polynomialModulus = <1 + x**256>>

!ct_1024 = !lwe.lwe_ciphertext<plaintext_space = <ring = #pt_ring_1024, encoding = #encoding>, ciphertext_space = <ring = #ct_ring_1024, encryption_type = lsb>, key = #key, modulus_chain = #chain>
!ct_256 = !lwe.lwe_ciphertext<plaintext_space = <ring = #pt_ring_256, encoding = #encoding>, ciphertext_space = <ring = #ct_ring_256, encryption_type = lsb>, key = #key, modulus_chain = #chain>

// CHECK: @switch
func.func @switch(%ct: !ct_1024) -> !ct_256 {
  // CHECK: ckks.ring_switch
  %0 = ckks.ring_switch %ct : !ct_1024 -> !ct_256
  return %0 : !ct_256
}

// CHECK: @switch_tensor
func.func @switch_tensor(%ct: tensor<2x!ct_1024>) -> tensor<2x!ct_256> {
  // CHECK: ckks.ring_switch
  %0 = ckks.ring_switch %ct : tensor<2x!ct_1024> -> tensor<2x!ct_256>
  return %0 : tensor<2x!ct_256>
}

// -----

!Z1095233372161_i64_ = !mod_arith.int<1095233372161 : i64>
!Z65537_i64_ = !mod_arith.int<65537 : i64>
!rns_L0_ = !rns.rns<!Z1095233372161_i64_>

#encoding = #lwe.inverse_canonical_encoding<scaling_factor = 45>
#key = #lwe.key<>
#chain = #lwe.modulus_chain<elements = <1095233372161 : i64, 1032955396097 : i64>, current = 0>

#pt_ring_1024 = #polynomial.ring<coefficientType = !Z65537_i64_, polynomialModulus = <1 + x**1024>>
#ct_ring_1024 = #polynomial.ring<coefficientType = !rns_L0_, polynomialModulus = <1 + x**1024>>
#pt_ring_2048 = #polynomial.ring<coefficientType = !Z65537_i64_, polynomialModulus = <1 + x**2048>>
#ct_ring_2048 = #polynomial.ring<coefficientType = !rns_L0_, polynomialModulus = <1 + x**2048>>

!ct_1024 = !lwe.lwe_ciphertext<plaintext_space = <ring = #pt_ring_1024, encoding = #encoding>, ciphertext_space = <ring = #ct_ring_1024, encryption_type = lsb>, key = #key, modulus_chain = #chain>
!ct_2048 = !lwe.lwe_ciphertext<plaintext_space = <ring = #pt_ring_2048, encoding = #encoding>, ciphertext_space = <ring = #ct_ring_2048, encryption_type = lsb>, key = #key, modulus_chain = #chain>

func.func @grows(%ct: !ct_1024) -> !ct_2048 {
  // expected-error@+1 {{must move to a smaller ring}}
  %0 = ckks.ring_switch %ct : !ct_1024 -> !ct_2048
  return %0 : !ct_2048
}

// -----

!Z1095233372161_i64_ = !mod_arith.int<1095233372161 : i64>
!Z65537_i64_ = !mod_arith.int<65537 : i64>
!rns_L0_ = !rns.rns<!Z1095233372161_i64_>

#encoding = #lwe.inverse_canonical_encoding<scaling_factor = 45>
#key = #lwe.key<>
#chain = #lwe.modulus_chain<elements = <1095233372161 : i64, 1032955396097 : i64>, current = 0>

#pt_ring_1024 = #polynomial.ring<coefficientType = !Z65537_i64_, polynomialModulus = <1 + x**1024>>
#ct_ring_1024 = #polynomial.ring<coefficientType = !rns_L0_, polynomialModulus = <1 + x**1024>>
#pt_ring_32 = #polynomial.ring<coefficientType = !Z65537_i64_, polynomialModulus = <1 + x**32>>
#ct_ring_32 = #polynomial.ring<coefficientType = !rns_L0_, polynomialModulus = <1 + x**32>>

!ct_1024 = !lwe.lwe_ciphertext<plaintext_space = <ring = #pt_ring_1024, encoding = #encoding>, ciphertext_space = <ring = #ct_ring_1024, encryption_type = lsb>, key = #key, modulus_chain = #chain>
!ct_32 = !lwe.lwe_ciphertext<plaintext_space = <ring = #pt_ring_32, encoding = #encoding>, ciphertext_space = <ring = #ct_ring_32, encryption_type = lsb>, key = #key, modulus_chain = #chain>

func.func @too_far(%ct: !ct_1024) -> !ct_32 {
  // expected-error@+1 {{can shrink the ring by at most a factor of 16}}
  %0 = ckks.ring_switch %ct : !ct_1024 -> !ct_32
  return %0 : !ct_32
}

// -----

!Z1095233372161_i64_ = !mod_arith.int<1095233372161 : i64>
!Z1032955396097_i64_ = !mod_arith.int<1032955396097 : i64>
!Z65537_i64_ = !mod_arith.int<65537 : i64>
!rns_L0_ = !rns.rns<!Z1095233372161_i64_>
!rns_L1_ = !rns.rns<!Z1095233372161_i64_, !Z1032955396097_i64_>

#encoding = #lwe.inverse_canonical_encoding<scaling_factor = 45>
#key = #lwe.key<>
#chain_L0 = #lwe.modulus_chain<elements = <1095233372161 : i64, 1032955396097 : i64>, current = 0>
#chain_L1 = #lwe.modulus_chain<elements = <1095233372161 : i64, 1032955396097 : i64>, current = 1>

#pt_ring_1024 = #polynomial.ring<coefficientType = !Z65537_i64_, polynomialModulus = <1 + x**1024>>
#ct_ring_1024 = #polynomial.ring<coefficientType = !rns_L1_, polynomialModulus = <1 + x**1024>>
#pt_ring_256 = #polynomial.ring<coefficientType = !Z65537_i64_, polynomialModulus = <1 + x**256>>
#ct_ring_256 = #polynomial.ring<coefficientType = !rns_L0_, polynomialModulus = <1 + x**256>>

!ct_1024 = !lwe.lwe_ciphertext<plaintext_space = <ring = #pt_ring_1024, encoding = #encoding>, ciphertext_space = <ring = #ct_ring_1024, encryption_type = lsb>, key = #key, modulus_chain = #chain_L1>
!ct_256 = !lwe.lwe_ciphertext<plaintext_space = <ring = #pt_ring_256, encoding = #encoding>, ciphertext_space = <ring = #ct_ring_256, encryption_type = lsb>, key = #key, modulus_chain = #chain_L0>

func.func @changes_level(%ct: !ct_1024) -> !ct_256 {
  // expected-error@+1 {{output type must equal the input type with the ring degree 256}}
  %0 = ckks.ring_switch %ct : !ct_1024 -> !ct_256
  return %0 : !ct_256
}
