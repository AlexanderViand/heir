#ifndef LIB_UTILS_MAXPOOLUTILS_H_
#define LIB_UTILS_MAXPOOLUTILS_H_

#include <cstdint>
#include <string>

#include "mlir/include/mlir/Dialect/Linalg/IR/Linalg.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Tensor/IR/Tensor.h"  // from @llvm-project
#include "mlir/include/mlir/IR/Value.h"                  // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"              // from @llvm-project

namespace mlir {
namespace heir {

// Set by layout propagation on a linalg.pooling_nchw_max and on the -inf
// tensor.pad that the pool takes as its own padding (getFoldedMaxPool2dPad):
// the padding on each side of the images. The pad is never materialized: the
// images keep their place in the ciphertext, and the kernel pads.
constexpr StringLiteral kMaxPoolFoldedPaddingAttrName =
    "heir.max_pool_folded_padding";

// Whether `value` is a constant -inf float.
bool isNegativeInfinity(Value value);

// Whether `init` is a tensor of -inf, either as a linalg.fill or as the splat
// constant that FoldConstantFill turns that fill into.
bool isNegativeInfinityTensor(Value init);

// Whether each window of a max pool, along one spatial dimension, reads at
// least one position in [sourceBegin, sourceEnd), the part of the padded input
// that holds real values.
bool everyMaxPoolWindowReadsRange(int64_t outputSize, int64_t window,
                                  int64_t stride, int64_t dilation,
                                  int64_t sourceBegin, int64_t sourceEnd);

// The shape of a kernel.max_pool: a 1-D max pool over the slots of one
// ciphertext, with the fields of Cyclops' MaxPoolConfig
// (cyclops/include/extension/max/MaxPoolPlanner.h). The output is compact:
// window w's maximum lands in slot w, and the padding value is -valueBound.
struct MaxPoolShape {
  int64_t numSlots;
  int64_t inputLength;
  int64_t windowSize;
  int64_t stride;
  int64_t dilation;
  bool ceilMode;
  // Every input value v satisfies |v| <= valueBound.
  double valueBound;
};

// The shape of a linalg.pooling_ncw_max that lowers to one kernel.max_pool.
struct SupportedMaxPool {
  int64_t channels;
  // The input length per channel, a multiple of the window size.
  int64_t length;
  // The output length per channel, length / windowSize.
  int64_t outputLength;
  int64_t windowSize;
  // A bound on the absolute value of each input element, from the domain
  // [domain_lower, domain_upper]: max(|domain_lower|, |domain_upper|). Cyclops
  // scales the values into its comparison domain with it.
  double valueBound;

  // The kernel.max_pool over the channels laid end to end in one ciphertext
  // of `numSlots` slots. The windows tile each channel exactly, so no window
  // crosses into the next channel.
  MaxPoolShape getKernelShape(int64_t numSlots) const {
    return MaxPoolShape{numSlots,   channels * length, windowSize,
                        windowSize, /*dilation=*/1,    /*ceilMode=*/false,
                        valueBound};
  }
};

// The shape of a kernel.max_pool_2d: a 2-D max pool with PyTorch MaxPool2d
// semantics over `channels` channels of `height` x `width` values in one
// ciphertext of `numSlots` slots, with the fields of Cyclops' MaxPool2dConfig
// (cyclops/include/extension/max/MaxPool2dPlanner.h). The input is dense and
// channel-major: value (c, h, w) is in slot (c * height + h) * width + w. The
// output is compact in the same order, and the padding value is -valueBound.
struct MaxPool2dShape {
  int64_t numSlots;
  int64_t channels;
  int64_t height;
  int64_t width;
  int64_t kernelHeight;
  int64_t kernelWidth;
  int64_t stride;
  int64_t padding;
  int64_t dilation;
  // Every input value v satisfies |v| <= valueBound.
  double valueBound;

  // PyTorch's floor-mode output size, as in MaxPool2dConfig.
  int64_t getOutputHeight() const {
    return (height + 2 * padding - dilation * (kernelHeight - 1) - 1) / stride +
           1;
  }
  int64_t getOutputWidth() const {
    return (width + 2 * padding - dilation * (kernelWidth - 1) - 1) / stride +
           1;
  }
  // Whether each window reads at least one value of the image, so that no
  // maximum is only padding. kernel.max_pool_2d requires it. PyTorch's
  // MaxPool2d padding rules (p <= k / 2 and p <= (d * (k - 1) + 1) / 2) imply
  // it for every output of at least one value.
  bool everyWindowReadsImage() const {
    return everyMaxPoolWindowReadsRange(getOutputHeight(), kernelHeight, stride,
                                        dilation, padding, padding + height) &&
           everyMaxPoolWindowReadsRange(getOutputWidth(), kernelWidth, stride,
                                        dilation, padding, padding + width);
  }
};

// The shape of a linalg.pooling_nchw_max that lowers to one kernel.max_pool_2d.
struct SupportedMaxPool2d {
  int64_t channels;
  // The size of the images before the padding.
  int64_t height;
  int64_t width;
  int64_t kernelHeight;
  int64_t kernelWidth;
  int64_t stride;
  int64_t dilation;
  // max(|domain_lower|, |domain_upper|), as for SupportedMaxPool.
  double valueBound;
  // The -inf padding on each side of the images that the kernel adds, from
  // kMaxPoolFoldedPaddingAttrName. Cyclops pads with -valueBound, which gives
  // the same maxima, because each window reads a real value.
  int64_t padding = 0;

  // The kernel.max_pool_2d over the channels in one ciphertext of `numSlots`
  // slots.
  MaxPool2dShape getKernelShape(int64_t numSlots) const {
    return MaxPool2dShape{numSlots,     channels,    height, width,
                          kernelHeight, kernelWidth, stride, padding,
                          dilation,     valueBound};
  }
};

// Checks that `op` has the form that lowers to one kernel.max_pool: N = 1,
// stride equal to the window size, dilation 1, an input length that the
// windows tile exactly, a -inf init, and a float domain_lower/domain_upper
// that bounds the input. On failure,
// `reason` says what does not match.
FailureOr<SupportedMaxPool> getSupportedMaxPool(linalg::PoolingNcwMaxOp op,
                                                std::string& reason);

// Checks that `op` has the form that lowers to one kernel.max_pool_2d: N = 1,
// the same stride and the same dilation in both spatial dimensions, an output
// of the floor-mode size, a -inf init, and a float domain_lower/domain_upper
// that bounds the input. On failure, `reason` says what does not match. When
// `op` has kMaxPoolFoldedPaddingAttrName, its input is the padded images, and
// the result has the unpadded image size and that padding.
FailureOr<SupportedMaxPool2d> getSupportedMaxPool2d(linalg::PoolingNchwMaxOp op,
                                                    std::string& reason);

// The tensor.pad that kernel.max_pool_2d takes as its own `padding`, or null.
// torch-mlir lowers MaxPool2d(padding=p) to a pool over a -inf pad of p on
// each side of the images. The pad must be static, have only the pool as its
// user, and pad only the two spatial dimensions, with the same amount p > 0 on
// all four sides. Each window must read a real value. A chain of single-use
// reshapes (tensor.collapse_shape, tensor.expand_shape, tensor.cast) can be
// between the pad and the pool: DropUnitDims puts one around the pad.
// Layout propagation looks for this pad and sets kMaxPoolFoldedPaddingAttrName.
tensor::PadOp getFoldedMaxPool2dPad(linalg::PoolingNchwMaxOp op);

// Whether a kernel.max_pool_2d takes `padOp` as its padding, that is, whether
// getFoldedMaxPool2dPad finds `padOp` for the pool that reads it.
bool isFoldedMaxPool2dPad(tensor::PadOp padOp);

}  // namespace heir
}  // namespace mlir

#endif  // LIB_UTILS_MAXPOOLUTILS_H_
