#ifndef LIB_TRANSFORMS_IMPORTUSERANNOTATIONS_IMPORTUSERANNOTATIONS_TD_
#define LIB_TRANSFORMS_IMPORTUSERANNOTATIONS_IMPORTUSERANNOTATIONS_TD_

include "mlir/Pass/PassBase.td"

def ImportUserAnnotations : Pass<"import-user-annotations", "ModuleOp"> {
  let summary = "Converts torch-mlir's `mlir.user` annotations to the attributes HEIR reads";
  let description = [{
    torch-mlir exports the metadata a user attaches to a value as an
    `mlir.user` attribute: a dictionary on a function argument, and on an
    operation an array with one dictionary per result.

    This pass moves the entries of an argument's dictionary to attributes of
    the argument, so that `{mlir.user = {secret.secret}}` becomes
    `{secret.secret}`. The entries `domain_lower` and `domain_upper` give the
    range of a value. Each is a float or an integer, and an annotation with
    only one of them is an error. They are set on each linalg operation that
    takes the value as an operand, which is where the passes that approximate
    a function read the domain of its input. They are also set on each call to
    an activation such as `@relu`, because InlineActivations copies the
    attributes of the call to the operations of the activation. An operation
    with several annotated operands gets the smallest range that contains all
    of them, and one that already has a domain keeps it. All `mlir.user`
    attributes are removed.

    Later passes copy the domain of a `linalg.generic` or `linalg.map` to the
    operations in its body. Such an operation therefore gets no domain if an
    operation in its body other than an addition, subtraction or
    multiplication reads a value that is not an annotated input, a constant,
    or the result of a clamp or float conversion whose range is in the domain.
    An example is the `tanh` of a GELU, which reads a polynomial of the input
    and not the input. The pass emits a warning for such an operation. Two
    bodies keep their domain: a sigmoid `1 / (1 + exp(-x))` of a value in the
    domain, which ActivationCanonicalizations replaces by one function of
    `x`, and a maximum or minimum reduction, whose running value is its
    initial value or an element of the input.

    torch-mlir exports a clamp as a maximum with a constant followed by a
    minimum with a constant, in one generic or in two, and only the input of
    the first is a value the user can annotate. The result of a generic that
    computes a chain of maximums and minimums of an annotated value and
    constants therefore gets the clamped range of that value, unless an
    annotation gives the result a range. A constant can be a resource.

    The range of a value also passes through operations that only move
    elements: `tensor.cast`, `tensor.collapse_shape`, `tensor.expand_shape`,
    `tensor.extract_slice`, `tensor.reshape`, `linalg.broadcast` and
    `linalg.transpose`. A `tensor.pad` with a constant padding value widens
    the range to include that value. A padding value of -inf, which torch-mlir
    puts in front of a padded or ceil-mode max pool, keeps the range of the
    real elements.

    The pass has to run before any pass that replaces the annotated
    operations.

    (* example filepath=tests/Transforms/import_user_annotations/doctest.mlir *)
  }];
}

#endif  // LIB_TRANSFORMS_IMPORTUSERANNOTATIONS_IMPORTUSERANNOTATIONS_TD_
