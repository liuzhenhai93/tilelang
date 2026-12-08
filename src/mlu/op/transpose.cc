/*!
 * \file tl/mlu/op/transpose.cc
 * \brief MLU implementation for tl.transpose lowering.
 *
 * Fragment buffers are IPU-private NRAM. A dense 2D fragment transpose maps
 * to one __bang_transpose instruction; anything else falls back to the SIMT
 * element loop.
 */

#include "op/transpose.h"

#include <tvm/runtime/logging.h>
#include <tvm/tirx/builtin.h>
#include <tvm/tirx/stmt.h>

#include "op/utils.h"

namespace tvm {
namespace tl {
namespace mlu {

using namespace tirx;
using namespace ffi;

namespace {

bool IsMLU(Target target) { return target->kind->name == "mlu"; }

bool IsNramPrivate(const Buffer &buffer) {
  const std::string scope = buffer.scope();
  return scope == "local.fragment" || scope == "local" || scope == "local.var";
}

const IntImmNode *AsIntImm(const PrimExpr &expr) {
  return expr.as<IntImmNode>();
}

/*!
 * Dense 2D transpose: src [h, w] and dst [w, h] cover their whole buffers,
 * the streamed inner dim is NFU-aligned, and the dtype has a transpose
 * instruction. One __bang_transpose replaces the element loop.
 */
bool CanTransposeWhole(const TransposeNode &op) {
  if (!IsNramPrivate(op.src) || !IsNramPrivate(op.dst)) {
    return false;
  }
  // BANG C Developer Guide §3.20.6: __bang_transpose forbids dst/src overlap.
  if (op.dst.same_as(op.src) || op.dst->data.same_as(op.src->data)) {
    return false;
  }
  if (op.src->shape.size() != 2 || op.dst->shape.size() != 2) {
    return false;
  }
  const int elem_bytes = (op.src->dtype.bits() + 7) / 8;
  if (elem_bytes != 4 && elem_bytes != 2 && elem_bytes != 1) {
    return false;
  }
  const auto *h = AsIntImm(op.src->shape[0]);
  const auto *w = AsIntImm(op.src->shape[1]);
  const auto *dh = AsIntImm(op.dst->shape[0]);
  const auto *dw = AsIntImm(op.dst->shape[1]);
  if (h == nullptr || w == nullptr || dh == nullptr || dw == nullptr) {
    return false;
  }
  // BANG C Developer Guide §3.20.6: height in [1, 2^16 - 1],
  // width * sizeof(T) in [1, 2^22 - 1]. Allow dst to be a larger [dh, h]
  // buffer when dst_range writes a contiguous [dmin0 : dmin0 + w, 0 : h] slice
  // (e.g., transposing V into the top `dim` rows of an augmented [pv_co, bn]
  // filter buffer).
  if (h->value <= 0 || h->value > 65535 || w->value <= 0 ||
      w->value * elem_bytes >= (1LL << 22) || dh->value < w->value ||
      dw->value != h->value) {
    return false;
  }
  if (op.src_range.size() != 2 || op.dst_range.size() != 2) {
    return false;
  }
  // The src region must cover the full src buffer so one instruction is
  // exact; the dst region is verified against the transposed shape below.
  for (size_t i = 0; i < 2; ++i) {
    const auto *min = op.src_range[i]->min.as<IntImmNode>();
    const auto *ext = op.src_range[i]->extent.as<IntImmNode>();
    if (min == nullptr || ext == nullptr || min->value != 0 ||
        ext->value != (i == 0 ? h->value : w->value)) {
      return false;
    }
  }
  // dst ranges mirror the transposed shape [w, h] at row offset dmin0.
  const auto *dmin0 = op.dst_range[0]->min.as<IntImmNode>();
  const auto *dext0 = op.dst_range[0]->extent.as<IntImmNode>();
  const auto *dmin1 = op.dst_range[1]->min.as<IntImmNode>();
  const auto *dext1 = op.dst_range[1]->extent.as<IntImmNode>();
  if (dmin0 == nullptr || dmin0->value < 0 || dmin1 == nullptr ||
      dmin1->value != 0 || dext0 == nullptr || dext1 == nullptr ||
      dext0->value != w->value || dmin0->value + dext0->value > dh->value ||
      dext1->value != h->value) {
    return false;
  }
  // The streamed inner dim must be NFU-aligned (128 bytes).
  if ((w->value * elem_bytes) % 128 != 0) {
    return false;
  }
  if (op.src->dtype != op.dst->dtype) {
    return false;
  }
  return true;
}

/*!
 * Async MOVE-pipe SRAM->NRAM bfloat16 transpose:
 * src [H_sram, N] (scope="shared", contiguous row slice [smin0 : smin0 + M, 0:N])
 * -> dst [dh, M] (NRAM private, row slice [dmin0 : dmin0 + N, 0:M])
 * with M % 32 == 0, N % 32 == 0. Lowers to __tl_mlu_trans_sram_to_nram_b16
 * (trans.tiling.async.nram.sram.b16 on mtp_592), overlapping NFU compute.
 */
bool CanTransposeSramToNramB16(const TransposeNode &op) {
  if (op.src.scope() != "shared" || !IsNramPrivate(op.dst)) {
    return false;
  }
  if (!op.src->dtype.is_bfloat16() || !op.dst->dtype.is_bfloat16()) {
    return false;
  }
  if (op.src->shape.size() != 2 || op.dst->shape.size() != 2 ||
      op.src_range.size() != 2 || op.dst_range.size() != 2) {
    return false;
  }
  const auto *sh = AsIntImm(op.src->shape[0]);
  const auto *sw = AsIntImm(op.src->shape[1]);
  const auto *dh = AsIntImm(op.dst->shape[0]);
  const auto *dw = AsIntImm(op.dst->shape[1]);
  const auto *smin0 = AsIntImm(op.src_range[0]->min);
  const auto *sext0 = AsIntImm(op.src_range[0]->extent);
  const auto *smin1 = AsIntImm(op.src_range[1]->min);
  const auto *sext1 = AsIntImm(op.src_range[1]->extent);
  const auto *dmin0 = AsIntImm(op.dst_range[0]->min);
  const auto *dext0 = AsIntImm(op.dst_range[0]->extent);
  const auto *dmin1 = AsIntImm(op.dst_range[1]->min);
  const auto *dext1 = AsIntImm(op.dst_range[1]->extent);
  if (!sh || !sw || !dh || !dw || !smin0 || !sext0 || !smin1 || !sext1 ||
      !dmin0 || !dext0 || !dmin1 || !dext1) {
    return false;
  }
  const int64_t M = sext0->value;
  const int64_t N = sext1->value;
  if (M <= 0 || N <= 0 || (M % 32) != 0 || (N % 32) != 0) {
    return false;
  }
  if (smin0->value < 0 || smin0->value + M > sh->value || smin1->value != 0 ||
      N != sw->value) {
    return false;
  }
  if (dmin0->value < 0 || dmin0->value + N > dh->value || dmin1->value != 0 ||
      dext0->value != N || dext1->value != M || dw->value != M) {
    return false;
  }
  return true;
}

Stmt Lower(const TransposeNode &op, const LowerArgs &lower_args,
           arith::Analyzer *analyzer) {
  (void)lower_args;
  (void)analyzer;
  if (CanTransposeSramToNramB16(op)) {
    const auto *smin0 = AsIntImm(op.src_range[0]->min);
    const auto *sext0 = AsIntImm(op.src_range[0]->extent);
    const auto *sext1 = AsIntImm(op.src_range[1]->extent);
    const auto *dmin0 = AsIntImm(op.dst_range[0]->min);
    PrimExpr dst_ptr =
        Call(DataType::Handle(), builtin::address_of(),
             {BufferLoad(op.dst, {IntImm(DataType::Int(32), dmin0->value),
                                  IntImm(DataType::Int(32), 0)})});
    PrimExpr src_ptr =
        Call(DataType::Handle(), builtin::address_of(),
             {BufferLoad(op.src, {IntImm(DataType::Int(32), smin0->value),
                                  IntImm(DataType::Int(32), 0)})});
    return Evaluate(Call(
        DataType::Void(), builtin::call_extern(),
        {StringImm("__tl_mlu_trans_sram_to_nram_b16"), dst_ptr, src_ptr,
         IntImm(DataType::Int(32), sext0->value),
         IntImm(DataType::Int(32), sext1->value)}));
  }
  if (CanTransposeWhole(op)) {
    const auto *h = AsIntImm(op.src->shape[0]);
    const auto *w = AsIntImm(op.src->shape[1]);
    const auto *dmin0 = op.dst_range[0]->min.as<IntImmNode>();
    PrimExpr dst_ptr =
        Call(DataType::Handle(), builtin::address_of(),
             {BufferLoad(op.dst, {IntImm(DataType::Int(32), dmin0->value),
                                  IntImm(DataType::Int(32), 0)})});
    PrimExpr src_ptr =
        Call(DataType::Handle(), builtin::address_of(),
             {BufferLoad(op.src, {IntImm(DataType::Int(32), 0),
                                  IntImm(DataType::Int(32), 0)})});
    return Evaluate(Call(
        DataType::Void(), builtin::call_extern(),
        {StringImm("__bang_transpose"), dst_ptr, src_ptr,
         IntImm(DataType::Int(32), h->value), IntImm(DataType::Int(32), w->value)}));
  }
  return op.MakeSIMTLoop(analyzer);
}

} // namespace mlu

namespace {

bool RegisterMLUTranspose() {
  RegisterTransposeImpl(TransposeImpl{
      "mlu.Transpose",
      mlu::IsMLU,
      mlu::Lower,
  });
  return true;
}

const bool mlu_transpose_registered = RegisterMLUTranspose();

} // namespace

} // namespace mlu
} // namespace tl
} // namespace tvm
