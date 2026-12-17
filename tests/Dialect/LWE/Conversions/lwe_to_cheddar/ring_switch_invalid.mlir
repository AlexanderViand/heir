// RUN: not heir-opt --lwe-to-cheddar=use-cyclops-runtime=true %s 2>&1 | FileCheck %s

// Cyclops builds the smaller ring of a ring switch with the level-0 prime only,
// so a switch above level 0 cannot run.

// CHECK: the Cyclops runtime switches rings only at level 0
#enc = #lwe.inverse_canonical_encoding<scaling_factor = 45>
#key = #lwe.key<>
#chain = #lwe.modulus_chain<elements = <36028797018652673 : i64, 35184372121601 : i64>, current = 1>
#pt_1024 = #polynomial.ring<coefficientType = f64, polynomialModulus = <1 + x**1024>>
#pt_256 = #polynomial.ring<coefficientType = f64, polynomialModulus = <1 + x**256>>
!rns = !rns.rns<!mod_arith.int<36028797018652673 : i64>, !mod_arith.int<35184372121601 : i64>>
#ct_1024 = #polynomial.ring<coefficientType = !rns, polynomialModulus = <1 + x**1024>>
#ct_256 = #polynomial.ring<coefficientType = !rns, polynomialModulus = <1 + x**256>>
!ct_1024 = !lwe.lwe_ciphertext<plaintext_space = <ring = #pt_1024, encoding = #enc>, ciphertext_space = <ring = #ct_1024, encryption_type = mix>, key = #key, modulus_chain = #chain>
!ct_256 = !lwe.lwe_ciphertext<plaintext_space = <ring = #pt_256, encoding = #enc>, ciphertext_space = <ring = #ct_256, encryption_type = mix>, key = #key, modulus_chain = #chain>

module attributes {backend.cheddar, ckks.schemeParam = #ckks.scheme_param<logN = 10, Q = [36028797018652673, 35184372121601], P = [1152921504606994433], logDefaultScale = 45, encryptionTechnique = extended>, scheme.ckks} {
  func.func @above_level_zero(%ct: !ct_1024) -> !ct_256 {
    %0 = ckks.ring_switch %ct : !ct_1024 -> !ct_256
    return %0 : !ct_256
  }
}
