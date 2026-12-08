/*!
 * \file tl/mlu/op/simt.cc
 * \brief Scalar MLU lowering for copy, fill, and reduce.
 *
 * Fragment buffers are IPU-private NRAM. These ops become ordinary loops.
 * The cluster row split is applied later, to the same rows the GEMM helper
 * owns.
 */

#include "backend/common/op/reduce.h"
#include "op/copy.h"
#include "op/fill.h"
#include "op/reduce.h"
#include "op/utils.h"

#include <cstring>

#include <tvm/runtime/logging.h>
#include <tvm/tirx/builtin.h>
#include <tvm/tirx/stmt.h>

namespace tvm {
namespace tl {

using namespace tirx;

namespace {

bool IsMLU(Target target) { return target->kind->name == "mlu"; }

bool IsPrivate(const Buffer &buffer) {
  if (!buffer.defined()) {
    return false;
  }
  const auto scope = buffer.scope();
  return scope == "local.fragment" || scope == "local" || scope == "local.var";
}

LayoutMap InferCopyLayout(const CopyNode &op, const LayoutInferArgs &layout_args, InferLevel level) {
  if (level != InferLevel::kFree) {
    return {};
  }
  LayoutMap result;
  auto maybe_infer = [&](const Buffer &buf) {
    if (buf.defined() && IsFragmentBuffer(buf) && !layout_args.layout_map.count(buf)) {
      result.Set(buf, Fragment::FullyReplicated(buf->shape, layout_args.thread_bounds->extent)
                          ->BindThreadRange(layout_args.thread_bounds));
    }
  };
  maybe_infer(op.src);
  maybe_infer(op.dst);
  return result;
}

Stmt LowerCopy(const CopyNode &op, const LowerArgs &lower_args, arith::Analyzer *analyzer) {
  (void)lower_args;
  return op.MakeSIMTLoop(analyzer);
}

Stmt LowerFill(const FillNode &op, const LowerArgs &lower_args, arith::Analyzer *analyzer) {
  (void)lower_args;
  if (!IsPrivate(op.dst) && !IsGlobalBuffer(op.dst)) {
    LOG(FATAL) << "MLU fill destination scope is `" << op.dst.scope() << "`";
  }
  return op.MakeSIMTLoop(analyzer);
}

Stmt LowerReduce(const ReduceOpNode &op, const LowerArgs &lower_args, arith::Analyzer *analyzer) {
  (void)analyzer;
  ICHECK(IsPrivate(op.src) && IsPrivate(op.dst))
      << "MLU reduce expects fragment src and dst, got `" << op.src.scope() << "` and `"
      << op.dst.scope() << "`";
  ICHECK_EQ(op.batch, 1);
  ICHECK(!op.nan_propagate);

  (void)lower_args;
  Buffer src_buffer = op.src;
  Buffer dst_buffer = op.dst;
  int src_dim = static_cast<int>(op.src->shape.size());
  int dst_dim = static_cast<int>(op.dst->shape.size());
  ICHECK_GE(op.dim, 0);
  ICHECK_LT(op.dim, src_dim);
  ICHECK(dst_dim == src_dim - 1 || dst_dim == src_dim);
  ICHECK(src_buffer->dtype == dst_buffer->dtype);

  Array<Var> dst_vars;
  Array<PrimExpr> dst_indices;
  for (int i = 0; i < dst_dim; ++i) {
    Var var("i" + std::to_string(i));
    dst_vars.push_back(var);
    dst_indices.push_back(var);
  }
  auto make_src_indices = [&](PrimExpr reduce_index) {
    Array<PrimExpr> indices;
    for (int i = 0; i < src_dim; ++i) {
      if (i == op.dim) {
        indices.push_back(reduce_index);
      } else if (dst_dim == src_dim) {
        indices.push_back(dst_vars[i]);
      } else {
        indices.push_back(dst_vars[i < op.dim ? i : i - 1]);
      }
    }
    return indices;
  };

  const auto *length = op.src->shape[op.dim].as<IntImmNode>();
  // BANG pool reduce (max/min) needs kernel_width < 2^16 (§3.22.2).
  const bool pool_width_ok =
      !(op.type->IsMax() || op.type->IsMin()) ||
      (length != nullptr && length->value < 65536);
  const bool is_pool_or_sum =
      op.type->IsMax() || op.type->IsMin() || op.type->IsSum();
  auto reduce_helper = [&](const char *max_name, const char *min_name,
                           const char *sum_name) -> StringImm {
    if (op.type->IsMax()) {
      return StringImm(max_name);
    }
    if (op.type->IsMin()) {
      return StringImm(min_name);
    }
    return StringImm(sum_name);
  };
  // Row helpers: f32 / bf16 / f16. Panel 2d: f32 + bf16 + f16. Axis-0 2da: f32-only.
  const bool dtype_f32 = src_buffer->dtype == DataType::Float(32);
  const bool dtype_bf16 = src_buffer->dtype.is_bfloat16();
  const bool dtype_f16 = src_buffer->dtype.is_float16();
  const int64_t n_full = length != nullptr ? length->value : 0;
  const int64_t n_vec = (n_full / 64) * 64;
  const bool row_geom =
      length != nullptr && n_full > 0 && pool_width_ok &&
      op.dim == src_dim - 1 && dst_dim == src_dim - 1 &&
      (dtype_f32 || dtype_bf16 || dtype_f16) && is_pool_or_sum;
  const bool vector_row = row_geom && (n_full % 64 == 0);
  // Non-64-aligned rows: NFU the 64-aligned prefix, scalar the remainder.
  const bool vector_row_peel = row_geom && n_vec >= 64 && n_full > n_vec;
  // A whole [rows, cols] panel reduces via __tl_mlu_reduce2d_* instead of a
  // per-row scalar loop. On mtp_592, 64-aligned f32 max/sum panels (cols <= 128)
  // use transpose + pool.max.mstride/pool.sum (~3x faster than per-row) and are
  // enabled by default unless TL_MLU_REDUCE2D=0; other dtypes/ops opt in via
  // TL_MLU_REDUCE2D=1.
  const char *r2d_env = getenv("TL_MLU_REDUCE2D");
  const bool r2d_forced_off =
      r2d_env != nullptr && (strcmp(r2d_env, "0") == 0 ||
                             strcmp(r2d_env, "false") == 0 ||
                             strcmp(r2d_env, "off") == 0);
  const bool r2d_forced_on = r2d_env != nullptr && !r2d_forced_off;
  const auto *rows_imm =
      dst_dim == 1 && !r2d_forced_off ? op.dst->shape[0].as<IntImmNode>() : nullptr;
  const bool default_fast_r2d =
      !r2d_forced_off && dtype_f32 && (op.type->IsMax() || op.type->IsSum()) &&
      rows_imm != nullptr && rows_imm->value >= 64 && rows_imm->value % 64 == 0 &&
      length != nullptr && length->value >= 64 && length->value % 64 == 0 &&
      length->value <= 128;
  // Axis-0 pool reduce: dst[j] = reduce over src[:, j]. Used for the
  // transposed softmax panel where each original row is a column.
  const auto *rows0 =
      src_dim == 2 && dst_dim == 1 && op.dim == 0
          ? op.src->shape[0].as<IntImmNode>()
          : nullptr;
  const auto *cols0 =
      src_dim == 2 && dst_dim == 1 && op.dim == 0
          ? op.src->shape[1].as<IntImmNode>()
          : nullptr;
  const bool vector_panel_axis0 =
      rows0 != nullptr && cols0 != nullptr && rows0->value > 0 &&
      cols0->value > 0 && cols0->value <= 256 &&
      rows0->value * cols0->value % 64 == 0 && dtype_f32 && is_pool_or_sum;
  Stmt body;
  if (vector_panel_axis0) {
    PrimExpr dst_ptr =
        Call(DataType::Handle(), builtin::address_of(),
             {BufferLoad(dst_buffer, {IntImm(DataType::Int(32), 0)})});
    PrimExpr src_ptr =
        Call(DataType::Handle(), builtin::address_of(),
             {BufferLoad(src_buffer,
                         {IntImm(DataType::Int(32), 0), IntImm(DataType::Int(32), 0)})});
    body = Evaluate(Call(
        DataType::Void(), builtin::call_extern(),
        {reduce_helper("__tl_mlu_reduce2da_max", "__tl_mlu_reduce2da_min",
                       "__tl_mlu_reduce2da_sum"),
         dst_ptr, src_ptr, IntImm(DataType::Int(32), rows0->value),
         IntImm(DataType::Int(32), cols0->value),
         IntImm(DataType::Int(32), op.clear ? 1 : 0)}));
    return body;
  }
  const bool vector_panel =
      (r2d_forced_on || default_fast_r2d) &&
      length != nullptr && rows_imm != nullptr && rows_imm->value > 0 &&
      rows_imm->value <= 256 && length->value > 0 && length->value % 64 == 0 &&
      pool_width_ok && src_dim == 2 && dst_dim == 1 && op.dim == 1 &&
      (dtype_f32 || dtype_bf16 || dtype_f16) && is_pool_or_sum;
  if (vector_panel) {
    PrimExpr dst_ptr =
        Call(DataType::Handle(), builtin::address_of(),
             {BufferLoad(dst_buffer, {IntImm(DataType::Int(32), 0)})});
    PrimExpr src_ptr =
        Call(DataType::Handle(), builtin::address_of(),
             {BufferLoad(src_buffer,
                         {IntImm(DataType::Int(32), 0), IntImm(DataType::Int(32), 0)})});
    StringImm panel_helper;
    if (dtype_bf16) {
      panel_helper = reduce_helper("__tl_mlu_reduce2d_max_bf16", "__tl_mlu_reduce2d_min_bf16",
                                   "__tl_mlu_reduce2d_sum_bf16");
    } else if (dtype_f16) {
      panel_helper = reduce_helper("__tl_mlu_reduce2d_max_f16", "__tl_mlu_reduce2d_min_f16",
                                   "__tl_mlu_reduce2d_sum_f16");
    } else {
      panel_helper = reduce_helper("__tl_mlu_reduce2d_max", "__tl_mlu_reduce2d_min",
                                   "__tl_mlu_reduce2d_sum");
    }
    body = Evaluate(Call(
        DataType::Void(), builtin::call_extern(),
        {panel_helper, dst_ptr, src_ptr, IntImm(DataType::Int(32), rows_imm->value),
         IntImm(DataType::Int(32), length->value),
         IntImm(DataType::Int(32), op.clear ? 1 : 0)}));
    return body;
  }
  auto row_helper_name = [&]() -> StringImm {
    if (dtype_bf16) {
      return reduce_helper("__tl_mlu_reduce_max_bf16", "__tl_mlu_reduce_min_bf16",
                           "__tl_mlu_reduce_sum_bf16");
    }
    if (dtype_f16) {
      return reduce_helper("__tl_mlu_reduce_max_f16", "__tl_mlu_reduce_min_f16",
                           "__tl_mlu_reduce_sum_f16");
    }
    return reduce_helper("__tl_mlu_reduce_max", "__tl_mlu_reduce_min", "__tl_mlu_reduce_sum");
  };
  if (vector_row || vector_row_peel) {
    PrimExpr dst_ptr =
        Call(DataType::Handle(), builtin::address_of(), {BufferLoad(dst_buffer, dst_indices)});
    PrimExpr src_ptr = Call(DataType::Handle(), builtin::address_of(),
                             {BufferLoad(src_buffer, make_src_indices(IntImm(DataType::Int(32), 0)))});
    const int64_t helper_n = vector_row ? n_full : n_vec;
    Stmt vec = Evaluate(Call(
        DataType::Void(), builtin::call_extern(),
        {row_helper_name(), dst_ptr, src_ptr, IntImm(DataType::Int(32), helper_n),
         IntImm(DataType::Int(32), op.clear ? 1 : 0)}));
    if (vector_row) {
      body = vec;
    } else {
      Var rv("rv");
      // TIR For is (min, extent), not (min, end).
      Stmt tail = For(
          rv, IntImm(DataType::Int(32), n_vec), IntImm(DataType::Int(32), n_full - n_vec),
          ForKind::kSerial,
          BufferStore(dst_buffer,
                      backend::reduce::MakeReduce(op, /*vsize=*/1, BufferLoad(dst_buffer, dst_indices),
                                                  BufferLoad(src_buffer, make_src_indices(rv))),
                      dst_indices));
      body = SeqStmt::Flatten(vec, tail);
    }
  } else {
    Array<Stmt> stmts;
    if (op.clear) {
      stmts.push_back(BufferStore(dst_buffer, backend::reduce::MakeInitValue(op), dst_indices));
    }
    Var rv("rv");
    stmts.push_back(For(
        rv, 0, op.src->shape[op.dim], ForKind::kSerial,
        BufferStore(dst_buffer,
                    backend::reduce::MakeReduce(op, /*vsize=*/1, BufferLoad(dst_buffer, dst_indices),
                                                BufferLoad(src_buffer, make_src_indices(rv))),
                    dst_indices)));
    body = SeqStmt::Flatten(stmts);
  }
  for (int i = dst_dim - 1; i >= 0; --i) {
    body = For(dst_vars[i], 0, op.dst->shape[i], ForKind::kSerial, body);
  }
  return body;
}

bool RegisterMLUSimt() {
  RegisterCopyImpl(CopyImpl{"mlu.Copy", IsMLU, 100, InferCopyLayout, LowerCopy});
  RegisterFillImpl(FillImpl{"mlu.Fill", IsMLU, LowerFill});
  RegisterReduceImpl(ReduceImpl{"mlu.Reduce", IsMLU, LowerReduce});
  return true;
}

const bool kRegistered = RegisterMLUSimt();

}  // namespace
}  // namespace tl
}  // namespace tvm
