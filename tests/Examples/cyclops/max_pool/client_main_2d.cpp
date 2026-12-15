// The CPU client of the 2-D max pool end-to-end tests, as client_main.cpp is
// for the 1-D ones: it generates the keys, encrypts a random input, waits for
// the server's result, decrypts it, and compares it with a cleartext
// MaxPool2d. See README.md.

#include <algorithm>
#include <cmath>
#include <exception>
#include <filesystem>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>

#include "exchange.h"
#include "max_pool_client.h"

namespace api = heir::generated::max_pool::client;
using namespace heir::examples::max_pool;

namespace {

// The model's shape, from CMakeLists.txt: MaxPool2d(kKernel, kStride,
// kPadding) in floor mode over kChannels channels of kSize x kSize values in
// [kLower, kUpper].
constexpr int kChannels = MAX_POOL_CHANNELS;
constexpr int kSize = MAX_POOL_SIZE;
constexpr int kKernel = MAX_POOL_KERNEL;
constexpr int kStride = MAX_POOL_STRIDE;
constexpr int kPadding = MAX_POOL_PADDING;
constexpr int kOutSize = (kSize + 2 * kPadding - kKernel) / kStride + 1;
constexpr double kLower = MAX_POOL_LOWER;
constexpr double kUpper = MAX_POOL_UPPER;

// HEIR passes this value_bound to Cyclops' MaxPool2d.
constexpr double kValueBound = std::max(kLower < 0 ? -kLower : kLower, kUpper);

// Cyclops' MaxPool tolerance, 0.01 in its comparison domain [-0.5, 0.5], in
// the units of the model. Near ties, the result lies between the tied values,
// so its error is at most their difference.
constexpr double kTolerance = 0.01 * 2 * kValueBound;

// Uniform values in [kLower, kUpper]. The windows at the border also read the
// padding, which must not win.
api::Input0 makeInput() {
  std::mt19937 gen(20261210);
  std::uniform_real_distribution<float> value(kLower, kUpper);
  api::Input0 input{};
  for (int c = 0; c < kChannels; ++c)
    for (int h = 0; h < kSize; ++h)
      for (int w = 0; w < kSize; ++w) input[0][c][h][w] = value(gen);
  return input;
}

// PyTorch's MaxPool2d: the taps outside the image are -inf.
api::Output0 maxPool(const api::Input0& input) {
  api::Output0 output{};
  for (int c = 0; c < kChannels; ++c) {
    for (int oh = 0; oh < kOutSize; ++oh) {
      for (int ow = 0; ow < kOutSize; ++ow) {
        float maximum = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < kKernel; ++i) {
          for (int j = 0; j < kKernel; ++j) {
            int h = oh * kStride - kPadding + i;
            int w = ow * kStride - kPadding + j;
            if (h >= 0 && h < kSize && w >= 0 && w < kSize)
              maximum = std::max(maximum, input[0][c][h][w]);
          }
        }
        output[0][c][oh][ow] = maximum;
      }
    }
  }
  return output;
}

}  // namespace

int main(int argc, char** argv) try {
  if (argc != 2) {
    std::cerr << "usage: " << argv[0] << " <exchange directory>\n";
    return 2;
  }
  std::filesystem::path directory = argv[1];

  auto context = api::Setup();
  auto keys = api::KeyGen(context);
  std::stringstream keyWire;
  heir::cyclops::writeKeys(context->param_, keys.storage->GetEvkMap(), keyWire);
  writeFileAtomically(directory / "keys.bin", keyWire.str());

  const api::Input0 input = makeInput();
  api::CleartextInputs inputs{input};
  auto encrypted = api::Encrypt(*context, keys.secret_key, inputs);
  std::stringstream inputWire;
  heir::cyclops::writeValues(context->param_, encrypted, inputWire);
  writeFileAtomically(directory / "inputs.bin", inputWire.str());
  std::cout << "client: wrote the keys and the encrypted input\n";

  std::stringstream outputWire(waitForFile(directory / "outputs.bin"));
  auto outputs = heir::cyclops::readValues<api::EncryptedOutputs>(
      context->param_, outputWire);
  api::Output0 result = api::Decrypt(*context, keys.secret_key, outputs);

  api::Output0 expected = maxPool(input);
  double worstError = 0.0;
  int failures = 0;
  for (int c = 0; c < kChannels; ++c) {
    for (int oh = 0; oh < kOutSize; ++oh) {
      for (int ow = 0; ow < kOutSize; ++ow) {
        double error = std::abs(result[0][c][oh][ow] - expected[0][c][oh][ow]);
        worstError = std::max(worstError, error);
        if (!(error <= kTolerance)) {
          ++failures;
          std::cerr << "channel " << c << " window (" << oh << ", " << ow
                    << "): got " << result[0][c][oh][ow] << ", expected "
                    << expected[0][c][oh][ow] << "\n";
        }
      }
    }
  }
  std::cout << "client: worst error " << worstError << " (tolerance "
            << kTolerance << ")\n";
  if (failures != 0) {
    std::cerr << failures << " of " << kChannels * kOutSize * kOutSize
              << " maxima are wrong\n";
    return 1;
  }
  std::cout << "2-D max pool end-to-end test passed\n";
  return 0;
} catch (const std::exception& error) {
  std::cerr << "client: " << error.what() << "\n";
  return 1;
}
