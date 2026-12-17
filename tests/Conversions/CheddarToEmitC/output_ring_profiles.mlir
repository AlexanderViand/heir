// RUN: heir-opt --cheddar-bufferize --fold-memref-alias-ops --cse --canonicalize --drop-equivalent-buffer-results "--buffer-results-to-out-params=hoist-static-allocs=true modify-public-functions=true add-result-attr=true" --canonicalize --convert-to-emitc=filter-dialects=cheddar,arith,scf --cheddar-emitc-boundary --reconcile-unrealized-casts %s | FileCheck %s

// With the parameter file's ring profiles recorded, the runtime builds each
// output ring with its degree's secret.

!ciphertext = !cheddar.ciphertext
!plaintext = !cheddar.plaintext
!context = !cheddar.context
!encoder = !cheddar.encoder
!evk_map = !cheddar.evk_map
!user_interface = !cheddar.user_interface
!client_context = !cheddar.client_context

module attributes {cheddar.ring_profiles = [#cheddar.ring_profile<logN = 13, hammingWeight = 128, maxLogPq = 1.840000e+02 : f64>, #cheddar.ring_profile<logN = 14, hammingWeight = 256, maxLogPq = 4.170000e+02 : f64>]} {

// CHECK: func.func @ring_switch
// CHECK: emitc.verbatim "heir::cyclops::ringSwitch<Context<word>>(*{}, {}, {}, {}, ::heir::cyclops::OutputRing{{[{][{]}}13, 128, 184});"
func.func @ring_switch(%ctx: !context, %evk: !evk_map, %ct: tensor<!ciphertext>) -> tensor<!ciphertext> {
  %d0 = tensor.empty() : tensor<!ciphertext>
  %r = cheddar.ring_switch %ctx, %ct, %evk, %d0 {ringLogDegree = 13 : i64} : (!context, tensor<!ciphertext>, !evk_map, tensor<!ciphertext>) -> tensor<!ciphertext>
  return %r : tensor<!ciphertext>
}

// CHECK: func.func @dec_output_ring
// CHECK: emitc.verbatim "heir::cyclops::outputRingClient<ClientContext<word>>({}->param_, *{}, ::heir::cyclops::OutputRing{{[{][{]}}13, 128, 184}, true,
// CHECK: emitc.call_opaque "heir::cyclops::outputRingEncoder<ClientContext<word>>"(%arg0) <args = [0 : index, #emitc.opaque<"::heir::cyclops::OutputRing{13, 128, 184}">]>
func.func @dec_output_ring(%ctx: !client_context, %ui: !user_interface, %ct: tensor<!ciphertext>, %dst: tensor<1x4xf32>) -> tensor<1x4xf32> {
  %dp = tensor.empty() : tensor<!plaintext>
  %pt = cheddar.output_ring_decrypt %ctx, %ui, %ct, %dp {ringLogDegree = 13 : i64} : (!client_context, !user_interface, tensor<!ciphertext>, tensor<!plaintext>) -> tensor<!plaintext>
  %enc = cheddar.get_encoder %ctx {ringLogDegree = 13 : i64} : (!client_context) -> !encoder
  %msg = cheddar.decode %enc, %pt, %dst {useSlotsApi, cyclic} : (!encoder, tensor<!plaintext>, tensor<1x4xf32>) -> tensor<1x4xf32>
  return %msg : tensor<1x4xf32>
}

}
