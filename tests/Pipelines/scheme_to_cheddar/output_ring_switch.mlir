// RUN: heir-opt %s --annotate-module="backend=cheddar scheme=ckks" --mlir-to-ckks="min-slot-count=16384" --scheme-to-cheddar="entry-function=logits runtime=cyclops output-ring-switch=true" --cheddar-to-emitc --cheddar-emitc-entry-interface="runtime=cyclops" > %t
// RUN: heir-translate %t --mlir-to-cpp --file-id=client_source | FileCheck %s --check-prefix=CLIENT
// RUN: heir-translate %t --mlir-to-cpp --file-id=server_source | FileCheck %s --check-prefix=SERVER
// RUN: heir-translate %t --mlir-to-cpp --file-id=client_header | FileCheck %s --check-prefix=HEADER
// RUN: heir-translate %t --mlir-to-cpp --file-id=server_header | FileCheck %s --check-prefix=HEADER
// RUN: heir-opt %s --annotate-module="backend=cheddar scheme=ckks" --mlir-to-ckks="min-slot-count=16384" --scheme-to-cheddar="entry-function=logits runtime=cyclops output-ring-switch=true insert-debug-handler-calls=true" --cheddar-to-emitc --cheddar-emitc-entry-interface="runtime=cyclops" | heir-translate --mlir-to-cpp --file-id=server_source | FileCheck %s --check-prefix=DEBUG
// RUN: heir-opt %s --annotate-module="backend=cheddar scheme=ckks" --mlir-to-ckks="min-slot-count=16384" --scheme-to-cheddar="entry-function=logits runtime=cyclops" --cheddar-to-emitc --cheddar-emitc-entry-interface="runtime=cyclops" | heir-translate --mlir-to-cpp --file-id=server_header | FileCheck %s --check-prefix=OFF
// REQUIRES: cyclops-planner

// Four results repeat every four slots of N = 2^15, so the server returns
// them in the ring of degree 2^13 (the smallest that keeps log2(q0 * P)
// within 128-bit security), and the client prepares the ring-switch key and
// decrypts and decodes in that ring.

// CLIENT: heir::cyclops::outputRingClient<ClientContext<word>>({{v[0-9]+}}->param_, *{{v[0-9]+}}, ::heir::cyclops::OutputRing{[[LOGN:[0-9]+]]}, true, ::cyclops::prng::Backend::kShake128, false).Decrypt(
// CLIENT: heir::cyclops::outputRingEncoder<ClientContext<word>>({{v[0-9]+}}, ::heir::cyclops::OutputRing{[[LOGN]]})
// CLIENT: .at(_i % {{v[0-9]+}}.size())
// CLIENT: KeyPair KeyGen(
// CLIENT: PrepareRotationKey(GetKeyRequest(
// CLIENT-NEXT: {{v[0-9]+}}.storage->PrepareRingSwitchKeys(heir::cyclops::outputRingClient<ClientContext<word>>({{v[0-9]+}}->param_, *{{v[0-9]+}}.storage, ::heir::cyclops::OutputRing{[[LOGN]]}, true, ::cyclops::prng::Backend::kShake128, false), std::vector<int>{0});

// The server switches each result ciphertext on its own, and builds the
// output ring's context in Setup.
// SERVER: heir::cyclops::ringSwitch<Context<word>>(*{{v[0-9]+}}, {{v[0-9]+}}[0], {{v[0-9]+}}, {{v[0-9]+}}, ::heir::cyclops::OutputRing{13});
// SERVER: std::shared_ptr<Context> Setup(
// SERVER: heir::cyclops::outputRingContext<::cyclops::Context<word>>({{v[0-9]+}}->param_, ::heir::cyclops::OutputRing{13});

// Debug checkpoints stop before the switch: the client decrypts them with the
// key of the scheme's ring.
// DEBUG: heir::cyclops::emitCheckpoint
// DEBUG: heir::cyclops::ringSwitch<Context<word>>
// DEBUG-NOT: emitCheckpoint
// DEBUG: return

// Both sides serialize the result with the parameter of that ring.
// HEADER: inline const Parameter<word>& OutputParameter(const Context& context, std::size_t output) { static constexpr ::heir::cyclops::OutputRing kOutputRings[] = {::heir::cyclops::OutputRing{13}};

// Without the option, the result stays in the scheme's ring.
// OFF: static constexpr ::heir::cyclops::OutputRing kOutputRings[] = {::heir::cyclops::OutputRing{}};

func.func @logits(%input: tensor<4xf32> {secret.secret}) -> tensor<4xf32> {
  %result = arith.mulf %input, %input : tensor<4xf32>
  return %result : tensor<4xf32>
}
