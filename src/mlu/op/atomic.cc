/*!
 * \file tl/mlu/op/atomic.cc
 * \brief MLU implementation for tl.atomicadd / tl.atomicmax / tl.atomicmin.
 *
 * Lowers tile-region and scalar atomic reductions targeting GDRAM to BANG C
 * ``__bang_atomic_reduce_{add,max,min}`` (IO pipeline, synchronous).
 * On mtp_592, destination must be GDRAM (``global``) and vector source must
 * live in IPU-private NRAM (``local.fragment`` / ``local`` / ``local.var``);
 * supported dtypes are float32, float16, bfloat16, (u)int16, and (u)int32.
 */

#include "op/atomic_add.h"
#include "op/atomic_reduce.h"
#include "op/builtin.h"
#include "op/utils.h"
#include "support/check.h"

#include <tvm/arith/pattern.h>
#include <tvm/runtime/logging.h>
#include <tvm/tirx/builtin.h>
#include <tvm/tirx/op.h>
#include <tvm/tirx/stmt.h>

#include <string>
#include <vector>

namespace tvm {
namespace tl {
namespace mlu {

using namespace tirx;

namespace {

bool IsMLU(Target target) { return target->kind->name == "mlu"; }

bool IsNramPrivate(const Buffer &buffer) {
  if (!buffer.defined()) {
    return false;
  }
  const std::string scope = buffer.scope();
  return scope == "local.fragment" || scope == "local" || scope == "local.var";
}

bool IsSupportedAtomicDType(DataType dtype) {
  if (dtype.lanes() != 1) {
    return false;
  }
  if (dtype.is_float() || dtype.is_bfloat16()) {
    return dtype.bits() == 16 || dtype.bits() == 32;
  }
  if (dtype.is_int() || dtype.is_uint()) {
    return dtype.bits() == 16 || dtype.bits() == 32;
  }
  return false;
}

PrimExpr ContiguousStrideExpr(const Buffer &buf, size_t axis) {
  if (!buf->strides.empty() && axis < buf->strides.size()) {
    return buf->strides[axis];
  }
  PrimExpr stride = IntImm(DataType::Int(32), 1);
  for (size_t k = axis + 1; k < buf->shape.size(); ++k) {
    stride = stride * buf->shape[k];
  }
  return stride;
}

const char *AtomicReduceBuiltin(const AtomicOpBaseNode &op) {
  if (op.GetElemOp().same_as(atomic_add_elem_op())) {
    return "__bang_atomic_reduce_add";
  }
  if (op.GetElemOp().same_as(atomic_max_elem_op())) {
    return "__bang_atomic_reduce_max";
  }
  ICHECK(op.GetElemOp().same_as(atomic_min_elem_op()))
      << "Unsupported MLU atomic op: " << op.GetElemOp();
  return "__bang_atomic_reduce_min";
}

LayoutMap InferAtomicLayout(const AtomicOpBaseNode &op,
                            const LayoutInferArgs &layout_args,
                            InferLevel level) {
  if (level == InferLevel::kFree && IsFragmentBuffer(op.src) &&
      !layout_args.layout_map.count(op.src)) {
    LayoutMap result;
    result.Set(op.src,
               Fragment::FullyReplicated(op.src->shape,
                                         layout_args.thread_bounds->extent)
                   ->BindThreadRange(layout_args.thread_bounds));
    return result;
  }
  return {};
}

Stmt LowerAtomic(const AtomicOpBaseNode &op, const LowerArgs &lower_args,
                 arith::Analyzer *analyzer) {
  if (op.annotations.Get("use_tma")) {
    LOG(FATAL) << "MLU atomic op does not support use_tma=True.";
  }

  auto get_buffer = [&](const Buffer &buffer) {
    auto it = lower_args.buffer_remap.find(buffer);
    return it == lower_args.buffer_remap.end() ? buffer : (*it).second;
  };

  Buffer dst_buffer = get_buffer(op.dst);
  if (!IsGlobalBuffer(dst_buffer)) {
    LOG(FATAL) << "MLU __bang_atomic_reduce_* only supports global (GDRAM) "
               << "destination buffers, got scope `" << dst_buffer.scope() << "`.";
  }
  if (!IsSupportedAtomicDType(dst_buffer->dtype)) {
    LOG(FATAL) << "MLU atomic reduce on mtp_592 supports float32, float16, "
               << "bfloat16, (u)int16, (u)int32; got " << dst_buffer->dtype << ".";
  }

  const char *builtin_name = AtomicReduceBuiltin(op);
  bool mlu_async_f32 = false;
  if (auto sync_opt = op.annotations.Get("mlu_sync")) {
    if (const auto *imm = sync_opt.value().as<IntImmNode>();
        imm != nullptr && imm->value == 0) {
      mlu_async_f32 = op.GetElemOp().same_as(atomic_add_elem_op()) &&
                      dst_buffer->dtype == DataType::Float(32);
    }
  }

  // Collect non-unit dst dimensions.
  std::vector<size_t> dst_axes;
  Array<Var> loop_vars;
  Array<PrimExpr> loop_extents;
  Array<PrimExpr> dst_indices;
  for (size_t k = 0; k < op.dst_range.size(); ++k) {
    const Range &range = op.dst_range[k];
    if (is_one(range->extent)) {
      dst_indices.push_back(range->min);
    } else {
      Var var("i" + std::to_string(loop_vars.size()), range->extent->dtype);
      dst_axes.push_back(k);
      loop_vars.push_back(var);
      loop_extents.push_back(range->extent);
      dst_indices.push_back(range->min + var);
    }
  }

  // Case 1: scalar atomic update.
  if (op.src_value.defined()) {
    PrimExpr val = op.src_value;
    if (val.dtype() != dst_buffer->dtype) {
      val = Cast(dst_buffer->dtype, val);
    }
    PrimExpr dst_ptr = Call(DataType::Handle(), builtin::address_of(),
                            {BufferLoad(dst_buffer, dst_indices)});
    Stmt body = Evaluate(Call(DataType::Void(), builtin::call_extern(),
                              {StringImm(builtin_name), dst_ptr, val,
                               IntImm(DataType::Int(32), 1)}));
    for (int i = static_cast<int>(loop_vars.size()) - 1; i >= 0; --i) {
      body = For(loop_vars[i], IntImm(loop_extents[i]->dtype, 0), loop_extents[i],
                 ForKind::kSerial, body);
    }
    return body;
  }

  // Case 2: NRAM fragment -> GDRAM vector atomic reduction.
  Buffer src_buffer = get_buffer(op.src);
  if (!IsNramPrivate(src_buffer)) {
    LOG(FATAL) << "MLU vector atomic reduce requires NRAM fragment source "
               << "(local.fragment / local), got scope `"
               << src_buffer.scope() << "`.";
  }
  if (src_buffer->dtype != dst_buffer->dtype) {
    LOG(FATAL) << "MLU atomic reduce dtype mismatch: src " << src_buffer->dtype
               << " vs dst " << dst_buffer->dtype << ".";
  }

  std::vector<size_t> src_axes;
  Array<PrimExpr> src_indices;
  size_t var_idx = 0;
  for (size_t k = 0; k < op.src_range.size(); ++k) {
    const Range &range = op.src_range[k];
    if (is_one(range->extent)) {
      src_indices.push_back(range->min);
    } else {
      ICHECK_LT(var_idx, loop_vars.size())
          << "MLU atomic reduce: src has more non-unit dims than dst.";
      src_axes.push_back(k);
      src_indices.push_back(range->min + loop_vars[var_idx]);
      ++var_idx;
    }
  }

  Layout src_layout;
  if (auto it = lower_args.layout_map.find(op.src);
      it != lower_args.layout_map.end()) {
    src_layout = (*it).second;
  }
  auto map_src = [&](const Array<PrimExpr> &logical) -> Array<PrimExpr> {
    return src_layout.defined() ? src_layout->Forward(logical) : logical;
  };

  if (loop_vars.empty()) {
    PrimExpr dst_ptr = Call(DataType::Handle(), builtin::address_of(),
                            {BufferLoad(dst_buffer, dst_indices)});
    PrimExpr src_ptr = Call(DataType::Handle(), builtin::address_of(),
                            {BufferLoad(src_buffer, map_src(src_indices))});
    return Evaluate(Call(DataType::Void(), builtin::call_extern(),
                         {StringImm(builtin_name), dst_ptr, src_ptr,
                          IntImm(DataType::Int(32), 1)}));
  }

  for (size_t i = 0; i < loop_vars.size(); ++i) {
    analyzer->Bind(loop_vars[i],
                   Range::FromMinExtent(IntImm(loop_extents[i]->dtype, 0),
                                        loop_extents[i]));
  }

  // Compute src stride along each loop var (from layout_map if remapped, else
  // from buffer shape/strides).
  std::vector<PrimExpr> src_strides(loop_vars.size());
  bool src_linear_ok = true;
  if (src_layout.defined()) {
    Array<PrimExpr> mapped = src_layout->Forward(src_indices);
    if (mapped.size() != 1U) {
      src_linear_ok = false;
    } else {
      Array<PrimExpr> coeffs =
          arith::DetectLinearEquation(analyzer->Simplify(mapped[0]), loop_vars);
      if (coeffs.size() != loop_vars.size() + 1U) {
        src_linear_ok = false;
      } else {
        for (size_t i = 0; i < loop_vars.size(); ++i) {
          src_strides[i] = coeffs[i];
        }
      }
    }
  } else {
    for (size_t i = 0; i < loop_vars.size(); ++i) {
      src_strides[i] = ContiguousStrideExpr(src_buffer, src_axes[i]);
    }
  }

  // Check if the innermost non-unit dimension is unit-stride in both buffers.
  const size_t inner_dst_axis = dst_axes.back();
  const size_t last_var_idx = loop_vars.size() - 1;
  const bool inner_contiguous =
      src_linear_ok &&
      analyzer->CanProveEqual(ContiguousStrideExpr(dst_buffer, inner_dst_axis), 1) &&
      analyzer->CanProveEqual(src_strides[last_var_idx], 1);

  if (inner_contiguous) {
    // Check if the whole multi-dim tile is contiguous in both buffers (1 call).
    bool all_contiguous = true;
    PrimExpr total_elems = loop_extents.back();
    if (loop_vars.size() > 1) {
      for (int idx = static_cast<int>(loop_vars.size()) - 2; idx >= 0; --idx) {
        const size_t d_ax = dst_axes[idx];
        const PrimExpr d_str = ContiguousStrideExpr(dst_buffer, d_ax);
        const PrimExpr s_str = src_strides[idx];
        if (!analyzer->CanProveEqual(d_str, total_elems) ||
            !analyzer->CanProveEqual(s_str, total_elems)) {
          all_contiguous = false;
          break;
        }
        total_elems = total_elems * loop_extents[idx];
      }
    }

    auto zero_var = [&](size_t v_i) {
      return IntImm(loop_vars[v_i]->dtype, 0);
    };

    if (mlu_async_f32 && loop_vars.size() <= 2) {
      Array<PrimExpr> d_base;
      for (size_t k = 0; k < op.dst_range.size(); ++k) {
        d_base.push_back(op.dst_range[k]->min);
      }
      Array<PrimExpr> s_base;
      for (size_t k = 0; k < op.src_range.size(); ++k) {
        s_base.push_back(op.src_range[k]->min);
      }
      PrimExpr dst_ptr = Call(DataType::Handle(), builtin::address_of(),
                              {BufferLoad(dst_buffer, d_base)});
      PrimExpr src_ptr = Call(DataType::Handle(), builtin::address_of(),
                              {BufferLoad(src_buffer, map_src(s_base))});
      PrimExpr iter0 = cast(DataType::Int(32), loop_extents.back());
      PrimExpr rows = loop_vars.size() == 2
                          ? cast(DataType::Int(32), loop_extents[0])
                          : IntImm(DataType::Int(32), 1);
      PrimExpr iter1 = rows - IntImm(DataType::Int(32), 1);
      PrimExpr d_stride =
          loop_vars.size() == 2
              ? cast(DataType::Int(32),
                     ContiguousStrideExpr(dst_buffer, dst_axes[0]) * 4)
              : IntImm(DataType::Int(32), 0);
      PrimExpr s_stride =
          loop_vars.size() == 2
              ? cast(DataType::Int(32), src_strides[0] * 4)
              : IntImm(DataType::Int(32), 0);
      Stmt call = Evaluate(Call(
          DataType::Void(), builtin::call_extern(),
          {StringImm("__tl_mlu_atomic_add_async_f32"), dst_ptr, src_ptr,
           iter0, iter1, d_stride, s_stride}));
      PrimExpr cond =
          (iter0 > IntImm(DataType::Int(32), 0)) &&
          (rows > IntImm(DataType::Int(32), 0));
      if (!analyzer->CanProve(cond)) {
        call = IfThenElse(cond, call);
      }
      return call;
    }

    if (all_contiguous) {
      Array<PrimExpr> d_base;
      for (size_t k = 0; k < op.dst_range.size(); ++k) {
        d_base.push_back(op.dst_range[k]->min);
      }
      Array<PrimExpr> s_base;
      for (size_t k = 0; k < op.src_range.size(); ++k) {
        s_base.push_back(op.src_range[k]->min);
      }
      PrimExpr dst_ptr = Call(DataType::Handle(), builtin::address_of(),
                              {BufferLoad(dst_buffer, d_base)});
      PrimExpr src_ptr = Call(DataType::Handle(), builtin::address_of(),
                              {BufferLoad(src_buffer, map_src(s_base))});
      PrimExpr count = cast(DataType::Int(32), total_elems);
      Stmt call = Evaluate(Call(DataType::Void(), builtin::call_extern(),
                                {StringImm(builtin_name), dst_ptr, src_ptr, count}));
      // BANG C Developer Guide §3.9: __bang_atomic_reduce_* requires elem_count > 0.
      if (!analyzer->CanProve(count > IntImm(DataType::Int(32), 0))) {
        call = IfThenElse(count > IntImm(DataType::Int(32), 0), call);
      }
      return call;
    }

    // Innermost dim contiguous, outer dims strided: loop over outer dims and
    // emit one vector __bang_atomic_reduce_* per inner row.
    const size_t inner_src_axis = src_axes.back();
    Array<PrimExpr> d_row = dst_indices;
    Array<PrimExpr> s_row = src_indices;
    d_row.Set(inner_dst_axis, op.dst_range[inner_dst_axis]->min);
    s_row.Set(inner_src_axis, op.src_range[inner_src_axis]->min);
    PrimExpr dst_ptr = Call(DataType::Handle(), builtin::address_of(),
                            {BufferLoad(dst_buffer, d_row)});
    PrimExpr src_ptr = Call(DataType::Handle(), builtin::address_of(),
                            {BufferLoad(src_buffer, map_src(s_row))});
    PrimExpr row_count = cast(DataType::Int(32), loop_extents[last_var_idx]);
    Stmt row_call = Evaluate(Call(
        DataType::Void(), builtin::call_extern(),
        {StringImm(builtin_name), dst_ptr, src_ptr, row_count}));
    for (int i = static_cast<int>(last_var_idx) - 1; i >= 0; --i) {
      row_call = For(loop_vars[i], zero_var(i), loop_extents[i],
                     ForKind::kSerial, row_call);
    }
    // BANG C Developer Guide §3.9: __bang_atomic_reduce_* requires elem_count > 0.
    if (!analyzer->CanProve(row_count > IntImm(DataType::Int(32), 0))) {
      row_call = IfThenElse(row_count > IntImm(DataType::Int(32), 0), row_call);
    }
    return row_call;
  }

  // Fallback: element-by-element atomic reduction.
  PrimExpr dst_ptr = Call(DataType::Handle(), builtin::address_of(),
                          {BufferLoad(dst_buffer, dst_indices)});
  Stmt elem_call = Evaluate(Call(
      DataType::Void(), builtin::call_extern(),
      {StringImm(builtin_name), dst_ptr,
       BufferLoad(src_buffer, map_src(src_indices)),
       IntImm(DataType::Int(32), 1)}));
  for (int i = static_cast<int>(loop_vars.size()) - 1; i >= 0; --i) {
    elem_call = For(loop_vars[i], IntImm(loop_extents[i]->dtype, 0),
                    loop_extents[i], ForKind::kSerial, elem_call);
  }
  return elem_call;
}

LayoutMap InferAtomicAddLayout(const AtomicAddNode &op,
                               const LayoutInferArgs &args, InferLevel level) {
  return InferAtomicLayout(op, args, level);
}

Stmt LowerAtomicAdd(const AtomicAddNode &op, const LowerArgs &lower_args,
                    arith::Analyzer *analyzer) {
  return LowerAtomic(op, lower_args, analyzer);
}

bool RegisterMLUAtomics() {
  RegisterAtomicAddImpl(AtomicAddImpl{
      "mlu.AtomicAdd",
      IsMLU,
      InferAtomicAddLayout,
      LowerAtomicAdd,
  });
  RegisterAtomicReduceImpl(AtomicReduceImpl{
      "mlu.AtomicReduce",
      IsMLU,
      InferAtomicLayout,
      LowerAtomic,
  });
  return true;
}

const bool mlu_atomics_registered = RegisterMLUAtomics();

}  // namespace
}  // namespace mlu
}  // namespace tl
}  // namespace tvm
