// RUN: heir-opt --mlir-print-local-scope --split-input-file --secret-to-ckks --ckks-output-ring-switch %s | FileCheck %s
// REQUIRES: cyclops-planner

// Ten logits repeating every 16 slots in all 1024 encoded slots, N = 2^15. The
// period allows a ring of degree 32 and one switch allows 2^15 / 16 = 2048.
// The level-0 switch key spans q0 * P ~ 2^110, above the 108 bits Cyclops
// allows the dense secret of a 4096 ring, so the result leaves in the 8192
// ring at level 0.

#layout = #tensor_ext.layout<"{ [i0, i1] -> [ct, slot] : i0 = 0 and ct = 0 and (-i1 + slot) mod 16 = 0 and 0 <= i1 <= 9 and 0 <= slot <= 1023 }">
#original_type = #tensor_ext.original_type<originalType = tensor<1x10xf32>, layout = #layout>
module attributes {ckks.schemeParam = #ckks.scheme_param<logN = 15, Q = [36028797019488257, 35184372744193, 35184373006337, 35184373989377, 35184376545281, 35184377331713, 35184378511361, 35184378707969], P = [36028797020209153], logDefaultScale = 45>, scheme.ckks, scheme.requested_slot_count = 1024 : i64} {
  // CHECK: module attributes {{.*}}scheme.output_rings = {logits = array<i64: 13>}
  // CHECK: func.func public @logits(
  // CHECK-SAME: -> (tensor<1x!lwe.lwe_ciphertext<{{.*}}1 + x**8192{{.*}}current = 0>>
  // CHECK: %[[EXTRACTED:.*]] = tensor.extract
  // CHECK: %[[REDUCED:.*]] = ckks.level_reduce %[[EXTRACTED]] {levelToDrop = 7 : i64}
  // CHECK: %[[SWITCHED:.*]] = ckks.ring_switch %[[REDUCED]]
  // CHECK: %[[RESULT:.*]] = tensor.from_elements %[[SWITCHED]]
  // CHECK: return %[[RESULT]]
  func.func public @logits(%arg0: !secret.secret<tensor<1x1024xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 7, scale = 45>, tensor_ext.original_type = #original_type}) -> (!secret.secret<tensor<1x1024xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 7, scale = 45>, tensor_ext.original_type = #original_type}) attributes {heir.interface = {func_name = "logits", roles = ["entry", "server.evaluate"]}} {
    return %arg0 : !secret.secret<tensor<1x1024xf32>>
  }
  // CHECK: func.func @logits__decrypt__result0
  // CHECK-SAME: %{{.*}}: tensor<1x!lwe.lwe_ciphertext<{{.*}}1 + x**8192{{.*}}current = 0>>
  // CHECK: lwe.rlwe_decrypt
  // CHECK-SAME: 1 + x**8192
  // CHECK: lwe.rlwe_decode
  func.func @logits__decrypt__result0(%arg0: !secret.secret<tensor<1x1024xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 7, scale = 45>}) -> tensor<1x10xf32> attributes {heir.interface = {func_name = "logits", index = 0 : i64, roles = ["client.decrypt"]}} {
    %c1024 = arith.constant 1024 : index
    %c16 = arith.constant 16 : index
    %c6 = arith.constant 6 : index
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %cst = arith.constant dense<0.000000e+00> : tensor<1x10xf32>
    %0 = secret.reveal %arg0 : !secret.secret<tensor<1x1024xf32>> -> tensor<1x1024xf32>
    %1 = scf.for %arg1 = %c0 to %c1024 step %c1 iter_args(%arg2 = %cst) -> (tensor<1x10xf32>) {
      %2 = arith.addi %arg1, %c6 : index
      %3 = arith.remsi %2, %c16 : index
      %4 = arith.cmpi sge, %3, %c6 : index
      %5 = scf.if %4 -> (tensor<1x10xf32>) {
        %6 = arith.remsi %arg1, %c16 : index
        %extracted = tensor.extract %0[%c0, %arg1] : tensor<1x1024xf32>
        %inserted = tensor.insert %extracted into %arg2[%c0, %6] : tensor<1x10xf32>
        scf.yield %inserted : tensor<1x10xf32>
      } else {
        scf.yield %arg2 : tensor<1x10xf32>
      }
      scf.yield %5 : tensor<1x10xf32>
    }
    return %1 : tensor<1x10xf32>
  }
}

// -----

// A dense layout of 16384 values in all 16384 slots of N = 2^15 has no period
// shorter than the slot count, so no smaller ring holds it.

#layout = #tensor_ext.layout<"{ [i0] -> [ct, slot] : ct = 0 and slot = i0 and 0 <= i0 <= 16383 }">
#original_type = #tensor_ext.original_type<originalType = tensor<16384xf32>, layout = #layout>
module attributes {ckks.schemeParam = #ckks.scheme_param<logN = 15, Q = [36028797019488257, 35184372744193], P = [36028797020209153], logDefaultScale = 45>, scheme.ckks} {
  // CHECK-NOT: scheme.output_rings
  // CHECK: func.func public @dense(
  // CHECK-NOT: ckks.ring_switch
  // CHECK: return
  func.func public @dense(%arg0: !secret.secret<tensor<1x16384xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 1, scale = 45>, tensor_ext.original_type = #original_type}) -> (!secret.secret<tensor<1x16384xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 1, scale = 45>, tensor_ext.original_type = #original_type}) attributes {heir.interface = {func_name = "dense", roles = ["entry", "server.evaluate"]}} {
    return %arg0 : !secret.secret<tensor<1x16384xf32>>
  }
  func.func @dense__decrypt__result0(%arg0: !secret.secret<tensor<1x16384xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 1, scale = 45>}) -> tensor<1x16384xf32> attributes {heir.interface = {func_name = "dense", index = 0 : i64, roles = ["client.decrypt"]}} {
    %0 = secret.reveal %arg0 : !secret.secret<tensor<1x16384xf32>> -> tensor<1x16384xf32>
    return %0 : tensor<1x16384xf32>
  }
}

// -----

// A strided layout is not periodic below the full slot count; it still fits
// a ring whose M / 2 slots cover all 1024 decoded slots, since sparse
// encoding repeats them.

#layout = #tensor_ext.layout<"{ [i0] -> [ct, slot] : ct = 0 and 0 <= i0 <= 3 and slot = 2 * i0 }">
#original_type = #tensor_ext.original_type<originalType = tensor<4xf32>, layout = #layout>
module attributes {ckks.schemeParam = #ckks.scheme_param<logN = 15, Q = [36028797019488257, 35184372744193], P = [36028797020209153], logDefaultScale = 45>, scheme.ckks, scheme.requested_slot_count = 1024 : i64} {
  // CHECK: module attributes {{.*}}scheme.output_rings = {shifted = array<i64: 13>}
  // CHECK: func.func public @shifted(
  // CHECK: ckks.ring_switch
  // CHECK-SAME: 1 + x**8192
  func.func public @shifted(%arg0: !secret.secret<tensor<1x1024xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 1, scale = 45>, tensor_ext.original_type = #original_type}) -> (!secret.secret<tensor<1x1024xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 1, scale = 45>, tensor_ext.original_type = #original_type}) attributes {heir.interface = {func_name = "shifted", roles = ["entry", "server.evaluate"]}} {
    return %arg0 : !secret.secret<tensor<1x1024xf32>>
  }
  func.func @shifted__decrypt__result0(%arg0: !secret.secret<tensor<1x1024xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 1, scale = 45>}) -> tensor<1x1024xf32> attributes {heir.interface = {func_name = "shifted", index = 0 : i64, roles = ["client.decrypt"]}} {
    %0 = secret.reveal %arg0 : !secret.secret<tensor<1x1024xf32>> -> tensor<1x1024xf32>
    return %0 : tensor<1x1024xf32>
  }
}

// -----

// The same 1024 decoded slots, but the module encodes all 16384 slots of
// N = 2^15, so the layout says nothing about the other slots the switch would
// average in.

#layout = #tensor_ext.layout<"{ [i0] -> [ct, slot] : ct = 0 and (-i0 + slot) mod 16 = 0 and 0 <= i0 <= 9 and 0 <= slot <= 1023 }">
#original_type = #tensor_ext.original_type<originalType = tensor<10xf32>, layout = #layout>
module attributes {ckks.schemeParam = #ckks.scheme_param<logN = 15, Q = [36028797019488257, 35184372744193], P = [36028797020209153], logDefaultScale = 45>, scheme.ckks} {
  // CHECK-NOT: scheme.output_rings
  // CHECK: func.func public @sparse(
  // CHECK-NOT: ckks.ring_switch
  // CHECK: return
  func.func public @sparse(%arg0: !secret.secret<tensor<1x1024xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 1, scale = 45>, tensor_ext.original_type = #original_type}) -> (!secret.secret<tensor<1x1024xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 1, scale = 45>, tensor_ext.original_type = #original_type}) attributes {heir.interface = {func_name = "sparse", roles = ["entry", "server.evaluate"]}} {
    return %arg0 : !secret.secret<tensor<1x1024xf32>>
  }
  func.func @sparse__decrypt__result0(%arg0: !secret.secret<tensor<1x1024xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 1, scale = 45>}) -> tensor<1x1024xf32> attributes {heir.interface = {func_name = "sparse", index = 0 : i64, roles = ["client.decrypt"]}} {
    %0 = secret.reveal %arg0 : !secret.secret<tensor<1x1024xf32>> -> tensor<1x1024xf32>
    return %0 : tensor<1x1024xf32>
  }
}

// -----

// Two results: the first switches, the second has no layout and stays in the
// scheme's ring.

#layout = #tensor_ext.layout<"{ [i0] -> [ct, slot] : ct = 0 and (-i0 + slot) mod 16 = 0 and 0 <= i0 <= 9 and 0 <= slot <= 1023 }">
#original_type = #tensor_ext.original_type<originalType = tensor<10xf32>, layout = #layout>
module attributes {ckks.schemeParam = #ckks.scheme_param<logN = 15, Q = [36028797019488257, 35184372744193], P = [36028797020209153], logDefaultScale = 45>, scheme.ckks, scheme.requested_slot_count = 1024 : i64} {
  // CHECK: module attributes {{.*}}scheme.output_rings = {mixed = array<i64: 13, 0>}
  // CHECK: func.func public @mixed(
  // CHECK-SAME: -> (tensor<1x!lwe.lwe_ciphertext<{{.*}}1 + x**8192{{.*}}tensor<1x!lwe.lwe_ciphertext<{{.*}}1 + x**32768
  // CHECK-COUNT-1: ckks.ring_switch
  // CHECK-NOT: ckks.ring_switch
  // CHECK: return
  func.func public @mixed(%arg0: !secret.secret<tensor<1x1024xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 1, scale = 45>, tensor_ext.original_type = #original_type}) -> (!secret.secret<tensor<1x1024xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 1, scale = 45>, tensor_ext.original_type = #original_type}, !secret.secret<tensor<1x1024xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 1, scale = 45>}) attributes {heir.interface = {func_name = "mixed", roles = ["entry", "server.evaluate"]}} {
    return %arg0, %arg0 : !secret.secret<tensor<1x1024xf32>>, !secret.secret<tensor<1x1024xf32>>
  }
  func.func @mixed__decrypt__result0(%arg0: !secret.secret<tensor<1x1024xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 1, scale = 45>}) -> tensor<1x1024xf32> attributes {heir.interface = {func_name = "mixed", index = 0 : i64, roles = ["client.decrypt"]}} {
    %0 = secret.reveal %arg0 : !secret.secret<tensor<1x1024xf32>> -> tensor<1x1024xf32>
    return %0 : tensor<1x1024xf32>
  }
  func.func @mixed__decrypt__result1(%arg0: !secret.secret<tensor<1x1024xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 1, scale = 45>}) -> tensor<1x1024xf32> attributes {heir.interface = {func_name = "mixed", index = 1 : i64, roles = ["client.decrypt"]}} {
    %0 = secret.reveal %arg0 : !secret.secret<tensor<1x1024xf32>> -> tensor<1x1024xf32>
    return %0 : tensor<1x1024xf32>
  }
}

// -----

// A result spread over two ciphertexts: each is reduced and switched on its
// own, and the tensor rebuilt from them.

#layout = #tensor_ext.layout<"{ [i0, i1] -> [ct, slot] : ct = i0 and (-i1 + slot) mod 16 = 0 and 0 <= i0 <= 1 and 0 <= i1 <= 9 and 0 <= slot <= 1023 }">
#original_type = #tensor_ext.original_type<originalType = tensor<2x10xf32>, layout = #layout>
module attributes {ckks.schemeParam = #ckks.scheme_param<logN = 15, Q = [36028797019488257, 35184372744193], P = [36028797020209153], logDefaultScale = 45>, scheme.ckks, scheme.requested_slot_count = 1024 : i64} {
  // CHECK: module attributes {{.*}}scheme.output_rings = {pair = array<i64: 13>}
  // CHECK: func.func public @pair(
  // CHECK-SAME: -> (tensor<2x!lwe.lwe_ciphertext<{{.*}}1 + x**8192
  // CHECK: %[[E0:.*]] = tensor.extract %{{.*}}[%{{.*}}]
  // CHECK: %[[R0:.*]] = ckks.level_reduce %[[E0]]
  // CHECK: %[[S0:.*]] = ckks.ring_switch %[[R0]]
  // CHECK: %[[E1:.*]] = tensor.extract %{{.*}}[%{{.*}}]
  // CHECK: %[[R1:.*]] = ckks.level_reduce %[[E1]]
  // CHECK: %[[S1:.*]] = ckks.ring_switch %[[R1]]
  // CHECK: %[[T:.*]] = tensor.from_elements %[[S0]], %[[S1]]
  // CHECK: return %[[T]]
  func.func public @pair(%arg0: !secret.secret<tensor<2x1024xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 1, scale = 45>, tensor_ext.original_type = #original_type}) -> (!secret.secret<tensor<2x1024xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 1, scale = 45>, tensor_ext.original_type = #original_type}) attributes {heir.interface = {func_name = "pair", roles = ["entry", "server.evaluate"]}} {
    return %arg0 : !secret.secret<tensor<2x1024xf32>>
  }
  func.func @pair__decrypt__result0(%arg0: !secret.secret<tensor<2x1024xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 1, scale = 45>}) -> tensor<2x1024xf32> attributes {heir.interface = {func_name = "pair", index = 0 : i64, roles = ["client.decrypt"]}} {
    %0 = secret.reveal %arg0 : !secret.secret<tensor<2x1024xf32>> -> tensor<2x1024xf32>
    return %0 : tensor<2x1024xf32>
  }
}

// -----

// With the parameter file's ring profiles, a ring gets its degree's secret:
// the 2^13 profile allows 100 bits, below the 110 of the level-0 switch key,
// so the result leaves in the 2^14 ring, whose profile allows 417.

#layout = #tensor_ext.layout<"{ [i0, i1] -> [ct, slot] : i0 = 0 and ct = 0 and (-i1 + slot) mod 16 = 0 and 0 <= i1 <= 9 and 0 <= slot <= 1023 }">
#original_type = #tensor_ext.original_type<originalType = tensor<1x10xf32>, layout = #layout>
module attributes {cheddar.ring_profiles = [#cheddar.ring_profile<logN = 13, hammingWeight = 128, maxLogPq = 1.000000e+02 : f64>, #cheddar.ring_profile<logN = 14, hammingWeight = 256, maxLogPq = 4.170000e+02 : f64>], ckks.schemeParam = #ckks.scheme_param<logN = 15, Q = [36028797019488257, 35184372744193, 35184373006337, 35184373989377, 35184376545281, 35184377331713, 35184378511361, 35184378707969], P = [36028797020209153], logDefaultScale = 45>, scheme.ckks, scheme.requested_slot_count = 1024 : i64} {
  // CHECK: module attributes {{.*}}scheme.output_rings = {logits = array<i64: 14>}
  // CHECK: func.func public @logits(
  // CHECK-SAME: -> (tensor<1x!lwe.lwe_ciphertext<{{.*}}1 + x**16384{{.*}}current = 0>>
  // CHECK: %[[EXTRACTED:.*]] = tensor.extract
  // CHECK: %[[REDUCED:.*]] = ckks.level_reduce %[[EXTRACTED]] {levelToDrop = 7 : i64}
  // CHECK: %[[SWITCHED:.*]] = ckks.ring_switch %[[REDUCED]]
  // CHECK: %[[RESULT:.*]] = tensor.from_elements %[[SWITCHED]]
  // CHECK: return %[[RESULT]]
  func.func public @logits(%arg0: !secret.secret<tensor<1x1024xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 7, scale = 45>, tensor_ext.original_type = #original_type}) -> (!secret.secret<tensor<1x1024xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 7, scale = 45>, tensor_ext.original_type = #original_type}) attributes {heir.interface = {func_name = "logits", roles = ["entry", "server.evaluate"]}} {
    return %arg0 : !secret.secret<tensor<1x1024xf32>>
  }
  // CHECK: func.func @logits__decrypt__result0
  // CHECK-SAME: %{{.*}}: tensor<1x!lwe.lwe_ciphertext<{{.*}}1 + x**16384{{.*}}current = 0>>
  // CHECK: lwe.rlwe_decrypt
  // CHECK-SAME: 1 + x**16384
  // CHECK: lwe.rlwe_decode
  func.func @logits__decrypt__result0(%arg0: !secret.secret<tensor<1x1024xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 7, scale = 45>}) -> tensor<1x10xf32> attributes {heir.interface = {func_name = "logits", index = 0 : i64, roles = ["client.decrypt"]}} {
    %c1024 = arith.constant 1024 : index
    %c16 = arith.constant 16 : index
    %c6 = arith.constant 6 : index
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %cst = arith.constant dense<0.000000e+00> : tensor<1x10xf32>
    %0 = secret.reveal %arg0 : !secret.secret<tensor<1x1024xf32>> -> tensor<1x1024xf32>
    %1 = scf.for %arg1 = %c0 to %c1024 step %c1 iter_args(%arg2 = %cst) -> (tensor<1x10xf32>) {
      %2 = arith.addi %arg1, %c6 : index
      %3 = arith.remsi %2, %c16 : index
      %4 = arith.cmpi sge, %3, %c6 : index
      %5 = scf.if %4 -> (tensor<1x10xf32>) {
        %6 = arith.remsi %arg1, %c16 : index
        %extracted = tensor.extract %0[%c0, %arg1] : tensor<1x1024xf32>
        %inserted = tensor.insert %extracted into %arg2[%c0, %6] : tensor<1x10xf32>
        scf.yield %inserted : tensor<1x10xf32>
      } else {
        scf.yield %arg2 : tensor<1x10xf32>
      }
      scf.yield %5 : tensor<1x10xf32>
    }
    return %1 : tensor<1x10xf32>
  }
}

// -----

// A degree without a profile is not a candidate: with only the 2^15 ring in
// the profiles, the result stays in the scheme's ring.

#layout = #tensor_ext.layout<"{ [i0, i1] -> [ct, slot] : i0 = 0 and ct = 0 and (-i1 + slot) mod 16 = 0 and 0 <= i1 <= 9 and 0 <= slot <= 1023 }">
#original_type = #tensor_ext.original_type<originalType = tensor<1x10xf32>, layout = #layout>
module attributes {cheddar.ring_profiles = [#cheddar.ring_profile<logN = 15, hammingWeight = 512, maxLogPq = 8.650000e+02 : f64>], ckks.schemeParam = #ckks.scheme_param<logN = 15, Q = [36028797019488257, 35184372744193, 35184373006337, 35184373989377, 35184376545281, 35184377331713, 35184378511361, 35184378707969], P = [36028797020209153], logDefaultScale = 45>, scheme.ckks, scheme.requested_slot_count = 1024 : i64} {
  // CHECK-NOT: scheme.output_rings
  // CHECK: func.func public @logits(
  // CHECK-NOT: ckks.ring_switch
  // CHECK: return
  func.func public @logits(%arg0: !secret.secret<tensor<1x1024xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 7, scale = 45>, tensor_ext.original_type = #original_type}) -> (!secret.secret<tensor<1x1024xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 7, scale = 45>, tensor_ext.original_type = #original_type}) attributes {heir.interface = {func_name = "logits", roles = ["entry", "server.evaluate"]}} {
    return %arg0 : !secret.secret<tensor<1x1024xf32>>
  }
  func.func @logits__decrypt__result0(%arg0: !secret.secret<tensor<1x1024xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 7, scale = 45>}) -> tensor<1x10xf32> attributes {heir.interface = {func_name = "logits", index = 0 : i64, roles = ["client.decrypt"]}} {
    %c1024 = arith.constant 1024 : index
    %c16 = arith.constant 16 : index
    %c6 = arith.constant 6 : index
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %cst = arith.constant dense<0.000000e+00> : tensor<1x10xf32>
    %0 = secret.reveal %arg0 : !secret.secret<tensor<1x1024xf32>> -> tensor<1x1024xf32>
    %1 = scf.for %arg1 = %c0 to %c1024 step %c1 iter_args(%arg2 = %cst) -> (tensor<1x10xf32>) {
      %2 = arith.addi %arg1, %c6 : index
      %3 = arith.remsi %2, %c16 : index
      %4 = arith.cmpi sge, %3, %c6 : index
      %5 = scf.if %4 -> (tensor<1x10xf32>) {
        %6 = arith.remsi %arg1, %c16 : index
        %extracted = tensor.extract %0[%c0, %arg1] : tensor<1x1024xf32>
        %inserted = tensor.insert %extracted into %arg2[%c0, %6] : tensor<1x10xf32>
        scf.yield %inserted : tensor<1x10xf32>
      } else {
        scf.yield %arg2 : tensor<1x10xf32>
      }
      scf.yield %5 : tensor<1x10xf32>
    }
    return %1 : tensor<1x10xf32>
  }
}

// -----

// The entry's logical name differs from its symbol name. The pass finds the
// entry through its interface roles and records the ring under the logical
// name, which the emitter reads.

#layout = #tensor_ext.layout<"{ [i0, i1] -> [ct, slot] : i0 = 0 and ct = 0 and (-i1 + slot) mod 16 = 0 and 0 <= i1 <= 9 and 0 <= slot <= 1023 }">
#original_type = #tensor_ext.original_type<originalType = tensor<1x10xf32>, layout = #layout>
module attributes {ckks.schemeParam = #ckks.scheme_param<logN = 15, Q = [36028797019488257, 35184372744193, 35184373006337, 35184373989377, 35184376545281, 35184377331713, 35184378511361, 35184378707969], P = [36028797020209153], logDefaultScale = 45>, scheme.ckks, scheme.requested_slot_count = 1024 : i64} {
  // CHECK: module attributes {{.*}}scheme.output_rings = {logical_entry = array<i64: 13>}
  // CHECK: func.func public @renamed(
  // CHECK: ckks.ring_switch
  func.func public @renamed(%arg0: !secret.secret<tensor<1x1024xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 7, scale = 45>, tensor_ext.original_type = #original_type}) -> (!secret.secret<tensor<1x1024xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 7, scale = 45>, tensor_ext.original_type = #original_type}) attributes {heir.interface = {func_name = "logical_entry", roles = ["entry", "server.evaluate"]}} {
    return %arg0 : !secret.secret<tensor<1x1024xf32>>
  }
  func.func @renamed__decrypt__result0(%arg0: !secret.secret<tensor<1x1024xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 7, scale = 45>}) -> tensor<1x10xf32> attributes {heir.interface = {func_name = "logical_entry", index = 0 : i64, roles = ["client.decrypt"]}} {
    %c1024 = arith.constant 1024 : index
    %c16 = arith.constant 16 : index
    %c6 = arith.constant 6 : index
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %cst = arith.constant dense<0.000000e+00> : tensor<1x10xf32>
    %0 = secret.reveal %arg0 : !secret.secret<tensor<1x1024xf32>> -> tensor<1x1024xf32>
    %1 = scf.for %arg1 = %c0 to %c1024 step %c1 iter_args(%arg2 = %cst) -> (tensor<1x10xf32>) {
      %2 = arith.addi %arg1, %c6 : index
      %3 = arith.remsi %2, %c16 : index
      %4 = arith.cmpi sge, %3, %c6 : index
      %5 = scf.if %4 -> (tensor<1x10xf32>) {
        %6 = arith.remsi %arg1, %c16 : index
        %extracted = tensor.extract %0[%c0, %arg1] : tensor<1x1024xf32>
        %inserted = tensor.insert %extracted into %arg2[%c0, %6] : tensor<1x10xf32>
        scf.yield %inserted : tensor<1x10xf32>
      } else {
        scf.yield %arg2 : tensor<1x10xf32>
      }
      scf.yield %5 : tensor<1x10xf32>
    }
    return %1 : tensor<1x10xf32>
  }
}

// -----

// An entry with two exits returns the switched result from both.

#layout = #tensor_ext.layout<"{ [i0, i1] -> [ct, slot] : i0 = 0 and ct = 0 and (-i1 + slot) mod 16 = 0 and 0 <= i1 <= 9 and 0 <= slot <= 1023 }">
#original_type = #tensor_ext.original_type<originalType = tensor<1x10xf32>, layout = #layout>
module attributes {ckks.schemeParam = #ckks.scheme_param<logN = 15, Q = [36028797019488257, 35184372744193, 35184373006337, 35184373989377, 35184376545281, 35184377331713, 35184378511361, 35184378707969], P = [36028797020209153], logDefaultScale = 45>, scheme.ckks, scheme.requested_slot_count = 1024 : i64} {
  // CHECK: func.func public @branches(
  // CHECK-SAME: -> (tensor<1x!lwe.lwe_ciphertext<{{.*}}1 + x**8192{{.*}}current = 0>>
  // CHECK: cf.cond_br
  // CHECK: ckks.ring_switch
  // CHECK: return
  // CHECK: ckks.ring_switch
  // CHECK: return
  func.func public @branches(%cond: i1, %arg0: !secret.secret<tensor<1x1024xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 7, scale = 45>, tensor_ext.original_type = #original_type}) -> (!secret.secret<tensor<1x1024xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 7, scale = 45>, tensor_ext.original_type = #original_type}) attributes {heir.interface = {func_name = "branches", roles = ["entry", "server.evaluate"]}} {
    cf.cond_br %cond, ^bb1, ^bb2
  ^bb1:
    return %arg0 : !secret.secret<tensor<1x1024xf32>>
  ^bb2:
    return %arg0 : !secret.secret<tensor<1x1024xf32>>
  }
  func.func @branches__decrypt__result0(%arg0: !secret.secret<tensor<1x1024xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 7, scale = 45>}) -> tensor<1x10xf32> attributes {heir.interface = {func_name = "branches", index = 0 : i64, roles = ["client.decrypt"]}} {
    %c1024 = arith.constant 1024 : index
    %c16 = arith.constant 16 : index
    %c6 = arith.constant 6 : index
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %cst = arith.constant dense<0.000000e+00> : tensor<1x10xf32>
    %0 = secret.reveal %arg0 : !secret.secret<tensor<1x1024xf32>> -> tensor<1x1024xf32>
    %1 = scf.for %arg1 = %c0 to %c1024 step %c1 iter_args(%arg2 = %cst) -> (tensor<1x10xf32>) {
      %2 = arith.addi %arg1, %c6 : index
      %3 = arith.remsi %2, %c16 : index
      %4 = arith.cmpi sge, %3, %c6 : index
      %5 = scf.if %4 -> (tensor<1x10xf32>) {
        %6 = arith.remsi %arg1, %c16 : index
        %extracted = tensor.extract %0[%c0, %arg1] : tensor<1x1024xf32>
        %inserted = tensor.insert %extracted into %arg2[%c0, %6] : tensor<1x10xf32>
        scf.yield %inserted : tensor<1x10xf32>
      } else {
        scf.yield %arg2 : tensor<1x10xf32>
      }
      scf.yield %5 : tensor<1x10xf32>
    }
    return %1 : tensor<1x10xf32>
  }
}
