/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied.  See the License for the
 * specific language governing permissions and limitations
 * under the License.
 */

/*!
 * \file tl/mlu/codegen/codegen_bang.cc
 * \brief Scalar BANG C for an MLU device kernel.
 *
 * A cluster kernel's blockIdx.x is the logical cluster index, printed as
 * (taskIdX / 4). The runtime launches four tasks per cluster. blockIdx.y/z
 * print as taskIdY/Z. A scalar Block kernel prints blockIdx.x as taskIdX.
 * threadIdx is rejected. coreId is taskIdX % 4 inside the cluster helper.
 * The compiled entry calls
 * tilelang_callback_mlu_compile and checks that cncc returned bytes, then
 * returns a runnable module. The source-only entry still returns C source.
 */

#include <cmath>
#include <string>
#include <unordered_map>

#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/transform.h>
#include <tvm/tirx/stmt_functor.h>

#include "backend/common/codegen/codegen_c_base.h"
#include "op/builtin.h"
#include "support/check.h"

namespace tvm {
namespace runtime {
ffi::Module MLUModuleCreate(IRModule mod, ffi::String source);
}  // namespace runtime

namespace codegen {

class CodeGenBANG : public CodeGenTileLangCBase {
public:
  void PrintFuncPrefix(std::ostream &os) final { os << "__mlu_global__ "; }

  void PrintType(DataType t, std::ostream &os) final {
    if (t.is_bfloat16()) {
      os << "bfloat16_t";
      return;
    }
    if (t.is_float16()) {
      os << "half";
      return;
    }
    CodeGenC::PrintType(t, os);
  }

  std::string CastFromTo(std::string value, DataType from, DataType target) final {
    if (from.is_bfloat16() && target == DataType::Float(32)) {
      return "__bfloat162float(" + value + ")";
    }
    if (target.is_bfloat16() && from == DataType::Float(32)) {
      return "__float2bfloat16(" + value + ")";
    }
    if (from.is_float16() && target == DataType::Float(32)) {
      return "__half2float(" + value + ")";
    }
    if (target.is_float16() && from == DataType::Float(32)) {
      return "__float2half(" + value + ")";
    }
    if (from.is_bfloat16() && target.is_float16()) {
      return "__float2half(__bfloat162float(" + value + "))";
    }
    if (from.is_float16() && target.is_bfloat16()) {
      return "__float2bfloat16(__half2float(" + value + "))";
    }
    return CodeGenC::CastFromTo(std::move(value), from, target);
  }

  void VisitExpr_(const tirx::FloatImmNode *op, std::ostream &os) final {
    const bool is_f32_or_16 =
        (op->dtype.is_float() && (op->dtype.bits() == 32 || op->dtype.bits() == 16)) ||
        op->dtype.is_bfloat16();
    if (is_f32_or_16 && (std::isinf(op->value) || std::isnan(op->value))) {
      std::string lit;
      if (std::isnan(op->value)) {
        lit = "(0.0f/0.0f)";
      } else {
        lit = op->value < 0 ? "(-1.0f/0.0f)" : "(1.0f/0.0f)";
      }
      os << CastFromTo(std::move(lit), DataType::Float(32), op->dtype);
      return;
    }
    CodeGenC::VisitExpr_(op, os);
  }

  void VisitExpr_(const tirx::MinNode *op, std::ostream &os) final {
    const std::string a = PrintExpr(op->a);
    const std::string b = PrintExpr(op->b);
    if (op->dtype == DataType::Float(32)) {
      os << "fminf(" << a << ", " << b << ")";
      return;
    }
    if (op->dtype == DataType::Float(64)) {
      os << "fmin(" << a << ", " << b << ")";
      return;
    }
    if (op->dtype.is_bfloat16() || op->dtype.is_float16()) {
      const std::string fa = CastFromTo(a, op->a.dtype(), DataType::Float(32));
      const std::string fb = CastFromTo(b, op->b.dtype(), DataType::Float(32));
      os << CastFromTo("fminf(" + fa + ", " + fb + ")", DataType::Float(32), op->dtype);
      return;
    }
    os << "((" << a << ") < (" << b << ") ? (" << a << ") : (" << b << "))";
  }

  void VisitExpr_(const tirx::MaxNode *op, std::ostream &os) final {
    const std::string a = PrintExpr(op->a);
    const std::string b = PrintExpr(op->b);
    if (op->dtype == DataType::Float(32)) {
      os << "fmaxf(" << a << ", " << b << ")";
      return;
    }
    if (op->dtype == DataType::Float(64)) {
      os << "fmax(" << a << ", " << b << ")";
      return;
    }
    if (op->dtype.is_bfloat16() || op->dtype.is_float16()) {
      const std::string fa = CastFromTo(a, op->a.dtype(), DataType::Float(32));
      const std::string fb = CastFromTo(b, op->b.dtype(), DataType::Float(32));
      os << CastFromTo("fmaxf(" + fa + ", " + fb + ")", DataType::Float(32), op->dtype);
      return;
    }
    os << "((" << a << ") > (" << b << ") ? (" << a << ") : (" << b << "))";
  }

  void VisitExpr_(const tirx::CallNode *op, std::ostream &os) final {
    const auto *callee = op->op.as<OpNode>();
    if (callee != nullptr &&
        (callee->name == "tir.call_extern" || callee->name == "tirx.call_extern") &&
        op->args.size() >= 1) {
      if (auto func = op->args[0].as<tirx::StringImm>()) {
        const std::string name = func.value()->value;
        if (name == "taskIdX") {
          os << "(taskIdX)";
          return;
        }
        if (name == "taskDim") {
          os << "taskDim";
          return;
        }
        if (name == "coreId") {
          os << "coreId";
          return;
        }
        if (name == "clusterId") {
          os << "clusterId";
          return;
        }
        if (name == "GDRAM2NRAM" || name == "NRAM2GDRAM" || name == "NRAM2NRAM" ||
            name == "GDRAM2SRAM" || name == "SRAM2NRAM" || name == "SRAM2GDRAM" ||
            name == "NRAM2SRAM" || name == "SRAM2WRAM" ||
            name == "NRAM2WRAM" || name == "GDRAM2WRAM" || name == "WRAM2NRAM" ||
            name == "SRAM2SRAM" || name == "SRAM2LDRAM" || name == "LDRAM2SRAM" ||
            name == "GDRAM2LDRAM" || name == "LDRAM2GDRAM" || name == "NRAM2LDRAM" ||
            name == "LDRAM2NRAM") {
          os << name;
          return;
        }
        if (name.rfind("__bang_", 0) == 0) {
          uses_mlu_h_ = true;
        }
        if (name.rfind("__tl_mlu_ew_", 0) == 0) {
          uses_elementwise_ = true;
          if (name.rfind("__tl_mlu_ew_f32_rowbcast_", 0) == 0) {
            uses_scratch_f32_ = true;
          }
        }
        if (name == "__tl_mlu_nram_gemm_bf16_task_lean_sb") {
          uses_nram_gemm_bf16_lean_ = true;
          uses_mlu_h_ = true;
        }
        if (name == "__tl_mlu_conv_gen" || name == "__tl_mlu_conv_gen_b" ||
            name == "__tl_mlu_conv_gen_sb" ||
            name == "__tl_mlu_conv_gen_ds_bf16" ||
            name == "__tl_mlu_trans_sram_to_nram_b16" ||
            name == "__tl_mlu_trans_nram_to_nram_b16" ||
            name == "__tl_mlu_trans_sram_to_wram_b16" ||
            name == "__tl_mlu_reshape_filter_sram_to_wram_b16" ||
            name == "__tl_mlu_atomic_add_async_f32" ||
            name == "__tl_mlu_trans_nram_f32_to_wram_bf16") {
          uses_mlu_h_ = true;
        }
        if (name.rfind("__tl_mlu_reduce", 0) == 0) {
          if (name == "__tl_mlu_reduce2d_max" || name == "__tl_mlu_reduce2d_sum") {
            uses_scratch_f32_ = true;
          }
          // Low-precision helpers are named *__bf16 / *__f16; check bf16 before
          // f16 because "bf16" contains the "f16" substring.
          if (name.find("bf16") != std::string::npos) {
            uses_reduce_bf16_ = true;
          } else if (name.find("f16") != std::string::npos) {
            uses_reduce_f16_ = true;
          } else if (name.find("sum") != std::string::npos) {
            uses_reduce_sum_ = true;
          } else if (name.find("min") != std::string::npos) {
            uses_reduce_min_ = true;
          } else {
            uses_reduce_max_ = true;
          }
        }
        if (name == "__bang_transpose") {
          uses_transpose_ = true;
        }
        if (name.rfind("__tl_mlu_print_", 0) == 0) {
          uses_print_ = true;
          uses_mlu_h_ = true;
        }
      }
    }
    if (callee != nullptr &&
        (callee->name == "tl.device_assert" ||
         callee->name == "tl.device_assert_with_msg")) {
      uses_device_assert_ = true;
      uses_mlu_h_ = true;
      if (callee->name == "tl.device_assert") {
        ICHECK_EQ(op->args.size(), 1U);
        os << "__tl_mlu_device_assert((int32_t)(";
        PrintExpr(op->args[0], os);
        os << "))";
      } else {
        ICHECK_EQ(op->args.size(), 2U);
        os << "__tl_mlu_device_assert_with_msg((int32_t)(";
        PrintExpr(op->args[0], os);
        os << "), ";
        PrintExpr(op->args[1], os);
        os << ")";
      }
      return;
    }
    if (callee != nullptr && callee->name == "tl.mlu_nram_gemm") {
      ICHECK(op->args.size() == 10U || op->args.size() == 13U);
      // Ten args: lean task form with a caller-allocated WRAM scratch.
      // Thirteen args: full form (wram + a_panel + b_nk + c_part).
      const bool lean = op->args.size() == 10U;
      const int m_off = lean ? 1 : 4;
      const bool bf16 = PointerElementIsBf16(op->args[1]);
      const bool fp16 = PointerElementIsFp16(op->args[1]);
      const bool f32_bf16 = !bf16 && !fp16 && lean && PointerElementIsBf16(op->args[2]);
      const auto *n_imm = op->args[4 + m_off].as<tirx::IntImmNode>();
      const auto *k_imm = op->args[5 + m_off].as<tirx::IntImmNode>();
      if (n_imm != nullptr && k_imm != nullptr) {
        const int64_t nk =
            static_cast<int64_t>(n_imm->value) * k_imm->value;
        int &slot = (bf16 || f32_bf16) ? nram_gemm_bf16_maxnk_
                    : fp16             ? nram_gemm_f16_maxnk_
                                       : nram_gemm_maxnk_;
        if (nk > slot && nk <= (1 << 16)) {
          slot = static_cast<int>(nk);
        }
      }
      if (bf16 || f32_bf16) {
        if (lean) {
          uses_nram_gemm_bf16_lean_ = true;
        } else {
          uses_nram_gemm_bf16_full_ = true;
        }
      } else if (fp16) {
        if (lean) {
          uses_nram_gemm_f16_lean_ = true;
        } else {
          uses_nram_gemm_f16_full_ = true;
        }
      } else {
        if (lean) {
          uses_nram_gemm_lean_ = true;
        } else {
          uses_nram_gemm_full_ = true;
        }
      }
      const char *fn_name = nullptr;
      if (f32_bf16) {
        fn_name = "__tl_mlu_nram_gemm_f32bf16_task_lean(";
      } else if (bf16) {
        fn_name = lean ? "__tl_mlu_nram_gemm_bf16_task_lean("
                       : "__tl_mlu_nram_gemm_bf16_task(";
      } else if (fp16) {
        fn_name = lean ? "__tl_mlu_nram_gemm_f16_task_lean("
                       : "__tl_mlu_nram_gemm_f16_task(";
      } else {
        fn_name = lean ? "__tl_mlu_nram_gemm_task_lean("
                       : "__tl_mlu_nram_gemm_task(";
      }
      os << fn_name;
      for (size_t i = 0; i < op->args.size(); ++i) {
        if (i != 0) {
          os << ", ";
        }
        os << PrintExpr(op->args[i]);
      }
      os << ")";
      return;
    }
    if (callee != nullptr &&
        (callee->name == tl::atomic_add_elem_op()->name ||
         callee->name == tl::atomic_max_elem_op()->name ||
         callee->name == tl::atomic_min_elem_op()->name)) {
      ICHECK_GE(op->args.size(), 2U);
      uses_mlu_h_ = true;
      const char *fn = nullptr;
      if (callee->name == tl::atomic_add_elem_op()->name) {
        fn = "__bang_atomic_reduce_add";
      } else if (callee->name == tl::atomic_max_elem_op()->name) {
        fn = "__bang_atomic_reduce_max";
      } else {
        fn = "__bang_atomic_reduce_min";
      }
      os << fn << "(";
      PrintExpr(op->args[0], os);
      os << ", ";
      PrintExpr(op->args[1], os);
      os << ", 1)";
      return;
    }
    if (callee != nullptr && callee->name == "tl.mlu_bang_gemm") {
      ICHECK_EQ(op->args.size(), 7U);
      uses_bang_gemm_ = true;
      os << "__tl_mlu_bang_gemm(";
      for (size_t i = 0; i < op->args.size(); ++i) {
        if (i != 0) {
          os << ", ";
        }
        os << PrintExpr(op->args[i]);
      }
      os << ")";
      return;
    }
    if (callee != nullptr && op->args.size() == 1U) {
      std::string op_name = callee->name;
      if (op_name.rfind("tirx.", 0) == 0) {
        op_name = op_name.substr(5);
      } else if (op_name.rfind("tir.", 0) == 0) {
        op_name = op_name.substr(4);
      } else {
        op_name.clear();
      }
      if (!op_name.empty()) {
        std::string c_fn;
        if (op_name == "exp" || op_name == "exp2" || op_name == "log" ||
            op_name == "log2" || op_name == "log10" || op_name == "sqrt" ||
            op_name == "tanh" || op_name == "erf" || op_name == "fabs" ||
            op_name == "floor" || op_name == "ceil" || op_name == "round" ||
            op_name == "sin" || op_name == "cos") {
          c_fn = op_name + "f";
        } else if (op_name == "abs") {
          c_fn = "fabsf";
        }
        if (!c_fn.empty() || op_name == "sigmoid" || op_name == "rsqrt") {
          const std::string arg_f32 = CastFromTo(
              PrintExpr(op->args[0]), op->args[0].dtype(), DataType::Float(32));
          std::string expr_f32;
          if (op_name == "sigmoid") {
            expr_f32 = "(1.0f / (1.0f + expf(-(" + arg_f32 + "))))";
          } else if (op_name == "rsqrt") {
            expr_f32 = "(1.0f / sqrtf(" + arg_f32 + "))";
          } else {
            expr_f32 = c_fn + "(" + arg_f32 + ")";
          }
          os << CastFromTo(expr_f32, DataType::Float(32), op->dtype);
          return;
        }
      }
    }
    if (callee != nullptr && op->args.size() == 2U &&
        (callee->name == "tirx.pow" || callee->name == "tir.pow")) {
      const std::string lhs_f32 = CastFromTo(
          PrintExpr(op->args[0]), op->args[0].dtype(), DataType::Float(32));
      const std::string rhs_f32 = CastFromTo(
          PrintExpr(op->args[1]), op->args[1].dtype(), DataType::Float(32));
      os << CastFromTo("powf(" + lhs_f32 + ", " + rhs_f32 + ")",
                       DataType::Float(32), op->dtype);
      return;
    }
    CodeGenTileLangCBase::VisitExpr_(op, os);
  }

  void VisitStmt_(const tirx::AttrStmtNode *op) final {
    if (op->attr_key == "pragma_unroll_factor") {
      if (const auto *factor = op->value.as<tirx::IntImmNode>()) {
        if (const auto *loop_var = op->node.as<tirx::VarNode>()) {
          unroll_factor_[loop_var] = factor->value;
        }
      }
    }
    CodeGenTileLangCBase::VisitStmt_(op);
  }

  void VisitStmt_(const tirx::ForNode *op) final {
    if (op->kind == tirx::ForKind::kUnrolled) {
      int64_t factor = 0;
      auto it = unroll_factor_.find(op->loop_var.get());
      if (it != unroll_factor_.end()) {
        factor = it->second;
      } else if (auto ann = op->annotations.Get("pragma_unroll_factor")) {
        if (const auto *imm = ann.value().as<tirx::IntImmNode>()) {
          factor = imm->value;
        }
      }
      this->PrintIndent();
      if (factor > 0) {
        this->stream << "#pragma unroll " << factor << "\n";
      } else {
        this->stream << "#pragma unroll\n";
      }
    }
    CodeGenTileLangCBase::VisitStmt_(op);
  }

  void SetClusterProgram(bool cluster_program) { cluster_program_ = cluster_program; }

  void PrintStorageScope(const std::string &scope, std::ostream &os) final {
    if (scope == "nram" || scope == "local" || scope == "local.var" || scope == "local.fragment") {
      os << "__nram__ ";
      return;
    }
    if (scope == "wram" || scope == "local.wram") {
      os << "__wram__ ";
      return;
    }
    if (scope == "shared" || scope == "shared.dyn") {
      os << "__mlu_shared__ ";
      return;
    }
    ICHECK_EQ(scope, "global") << "Unsupported MLU storage scope: " << scope;
  }

  void BindThreadIndex(const IterVar &iv) final {
    ICHECK(!var_idmap_.count(iv->var.get()));
    const std::string tag = iv->thread_tag;
    std::string builtin;
    if (tag == "blockIdx.x") {
      // Union1 packs four IPU tasks into one logical cluster. taskId stays
      // in the launch and in this expression; the kernel variable is bx.
      builtin = cluster_program_ ? "(taskIdX / 4)" : "taskIdX";
    } else if (tag == "blockIdx.y") {
      builtin = "taskIdY";
    } else if (tag == "blockIdx.z") {
      builtin = "taskIdZ";
    }
    ICHECK(!builtin.empty())
        << "MLU codegen has no thread `" << tag
        << "`. T.Kernel is a grid of programs, not SIMT threads.";
    var_idmap_[iv->var.get()] =
        CastFromTo(builtin, DataType::UInt(32), iv->var.dtype());
  }

protected:
  void EmitPreamble_(std::ostream &os) const final {
    os << "#include <cstdint>\n";
    // BANG device builtin prototypes (the __bang_expand_* broadcast
    // forms used by the Triton-aligned online softmax); Developer Guide §3.29.4
    // restricts __bang_expand_* to arch >= mtp_613.
    os << "#if __BANG_ARCH__ >= 613\n";
    os << "static __mlu_func__ __mlu_builtin__ void __bang_expand_sub("
          "float* dst, const float* src0, const float* src1, "
          "unsigned src1_elem_count, unsigned expand_times);\n";
    os << "static __mlu_func__ __mlu_builtin__ void __bang_expand_sub("
          "bfloat16_t* dst, const bfloat16_t* src0, const bfloat16_t* src1, "
          "unsigned src1_elem_count, unsigned expand_times);\n";
    os << "static __mlu_func__ __mlu_builtin__ void __bang_expand_sub("
          "half* dst, const half* src0, const half* src1, "
          "unsigned src1_elem_count, unsigned expand_times);\n";
    os << "static __mlu_func__ __mlu_builtin__ void __bang_expand_mul("
          "float* dst, const float* src0, const float* src1, "
          "unsigned src1_elem_count, unsigned expand_times);\n";
    os << "static __mlu_func__ __mlu_builtin__ void __bang_expand_mul("
          "bfloat16_t* dst, const bfloat16_t* src0, const bfloat16_t* src1, "
          "unsigned src1_elem_count, unsigned expand_times);\n";
    os << "static __mlu_func__ __mlu_builtin__ void __bang_expand_mul("
          "half* dst, const half* src0, const half* src1, "
          "unsigned src1_elem_count, unsigned expand_times);\n";
    os << "static __mlu_func__ __mlu_builtin__ void __bang_expand_eq("
          "float* dst, const float* src0, const float* src1, "
          "unsigned src1_elem_count, unsigned expand_times);\n";
    os << "#endif\n";
    // IPU-core-only barrier (the raw `sync` instruction on mtp_592): does not
    // include the MPU context, unlike __sync_cluster. Emitted unconditionally
    // so kernels without other BANG features can still use it.
    os << "#include <bang_device_types.h>\n";
    os << "__mlu_func__ void __tl_mlu_sync_ipu(void) {\n"
          "#if __BANG_ARCH__ == 592\n"
          "  __asm__ volatile(\"sync;\\n\\t\");\n"
          "#else\n"
          "  __sync_all_ipu_within_cluster();\n"
          "#endif\n"
          "}\n";
    // 1x1-convolution matmul on the TFU: C[m, co] = A[m, ci] @ W[co, ci].
    // Operand encoding decoded from the working Triton-MLU dump
    // (fa_kernel.mlisa, 2026-11-01): the positional params after the three
    // buffers are (ci, m/4, 1, 1, 1, 1, 1, co) and .kstride is the filter
    // row stride in BYTES (= ci*2 for bf16) as an immediate.
    // .mul.scalar folds a scale in; .add.partial accumulates into C;
    // .cvt.src.rn.f32() reads an f32 A operand. The fixed-geometry
    // wrappers (conv_qk/qk4/qk_bf16o/pv/pv4/pv_ncv/gk64/gk128/gk128f32/
    // bias_*) from the decode era were retired 2026-11-05 -- everything
    // goes through __tl_mlu_conv_gen/_gen_b below (git 0d3fe4be keeps
    // them); the archived scripts that raw-call them are probe-era only.
    // Direct SRAM -> WRAM loads in the conv-filter layout, operands and
    // parameters verbatim from the working Triton-MLU dump (FA geometry:
    // K filter [co=128][ci=64]; transposed V filter [co=64][ci=128]).
    // Non-592 architectures fall back to standard BANG C __bang_reshape_filter
    // (Developer Guide §3.20.7 supports SRAM2WRAM / NRAM2WRAM natively).
    os << "__mlu_func__ void __tl_mlu_ld3d_k(__wram__ bfloat16_t* dst,"
          " const bfloat16_t* src) {\n"
          "#if __BANG_ARCH__ == 592\n"
          "  int ws; __asm__ volatile(\"mv.gpr.sreg %0, %%__wram_size__;\" : \"=r\"(ws));\n"
          "  long r124 = (long)(ws >> 4);\n"
          "  __asm__ volatile(\"ld.3d.w16.wram.sram [%0], [%1],"
          " 512, %2, 15, 512, 1, 512, 15, 8192, 1;\""
          " : : \"r\"(dst), \"r\"(src), \"r\"(r124));\n"
          "#else\n"
          "  __bang_reshape_filter(dst, src, 128, 1, 1, 64, SRAM2WRAM);\n"
          "#endif\n"
          "}\n";
    os << "__mlu_func__ void __tl_mlu_trans_tiling_v(__wram__ bfloat16_t* dst,"
          " const bfloat16_t* src) {\n"
          "#if __BANG_ARCH__ == 592\n"
          "  int ws; __asm__ volatile(\"mv.gpr.sreg %0, %%__wram_size__;\" : \"=r\"(ws));\n"
          "  int r27 = ws >> 4; int r258 = r27 << 3;\n"
          "  __asm__ volatile(\"trans.tiling.wram.sram.b16 [%0], [%1],"
          " 64, 32, 128, 1, 64, 4, 4096, 2, 64, 1, 128, 64, 4, 256, 8,"
          " %2, 4, 64, 2, %3, 1, 1024;\""
          " : : \"r\"(dst), \"r\"(src), \"r\"(r27), \"r\"(r258));\n"
          "#else\n"
          "  __nram__ bfloat16_t tmp_v[128 * 64];\n"
          "  __nram__ bfloat16_t tmp_vt[64 * 128];\n"
          "  __memcpy(tmp_v, src, 128 * 64 * sizeof(bfloat16_t), SRAM2NRAM);\n"
          "  __sync_move();\n"
          "  __bang_transpose(tmp_vt, tmp_v, 128, 64);\n"
          "  __sync_io_move_compute(false, true, true, false, true, true);\n"
          "  __bang_reshape_filter(dst, tmp_vt, 64, 1, 1, 128, NRAM2WRAM);\n"
          "#endif\n"
          "}\n";
    // (the in-stream GDRAM->SRAM fill lives in __tl_mlu_ld_sram_gdram_n
    // below -- the Triton producer form; T.bang.ld_sram_gdram exposes it)
    // The offset variant for partial fills: the tail rows' destination
    // = base + off_elems. The pointer arithmetic happens in C (the TIR
    // add cannot mix a handle with an int).
    os << "__mlu_func__ void __tl_mlu_ld_sram_gdram_n_at(bfloat16_t* dst,"
          " int dst_off_elems, const bfloat16_t* src, int src_off_elems,"
          " int n) {\n"
          "  dst += dst_off_elems; src += src_off_elems;\n"
          "#if __BANG_ARCH__ == 592\n"
          "  __asm__ volatile(\"ld.nopred.stride.sram.gdram [%0], [%1],"
          " %2, %2, %2, 0;\" : : \"r\"(dst), \"r\"(src), \"r\"(n));\n"
          "#else\n"
          "  __memcpy(dst, src, n, GDRAM2SRAM);\n"
          "#endif\n"
          "}\n";
    // The Triton barriers VERBATIM on mtp_592 (fa_kernel.mlisa): immediate ids,
    // count=5 = the 4 IPU tasks + the MPU context (coreid 0x80 -- a
    // FIFTH hardware context per cluster, not lane 0). Equivalent BANG C
    // intrinsic on non-592: __sync_cluster_wait(id, 5, true, true, false,
    // true, true, false).
    for (int id = 0; id < 4; ++id) {
      os << "__mlu_func__ void __sync_cluster_cmv" << id << "() {\n"
            "#if __BANG_ARCH__ == 592\n"
            "  __asm__ volatile(\"barrier.sync.local.pio.pmv.cio.cmv "
         << id << ", 5;\");\n"
            "#else\n"
            "  __sync_cluster_wait(" << id
         << ", 5, true, true, false, true, true, false);\n"
            "#endif\n"
            "}\n";
    }
    // Launch-time SRAM-init workaround probe: a busy spin executed by
    // EVERY task (both projections) before any SRAM touch. If the
    // first-launch corruption is the driver's .data.sram initialization
    // overlapping execution, spinning it out fixes launch #1.
    os << "__mlu_func__ void __tl_mlu_spin(int iters) {"
          " for (volatile int i = 0; i < iters; ++i) {}"
          " }\n";
    // Debug aid: bit-cast the %__wram_size__ / %__nram_size__ sreg into a
    // float buffer. On mtp_617+ use the built-in __wram_size__/__nram_size__.
    os << "__mlu_func__ void __tl_mlu_read_wram_size(float* out) {\n"
          "#if __BANG_ARCH__ == 592\n"
          "  int ws; __asm__ volatile(\"mv.gpr.sreg %0, %%__wram_size__;\" : \"=r\"(ws));\n"
          "  *((int*)out) = ws;\n"
          "#else\n"
          "  *((int*)out) = __wram_size__;\n"
          "#endif\n"
          "}\n";
    os << "__mlu_func__ void __tl_mlu_read_nram_size(float* out) {\n"
          "#if __BANG_ARCH__ == 592\n"
          "  int ns; __asm__ volatile(\"mv.gpr.sreg %0, %%__nram_size__;\" : \"=r\"(ns));\n"
          "  *((int*)out) = ns;\n"
          "#else\n"
          "  *((int*)out) = __nram_size__;\n"
          "#endif\n"
          "}\n";
    // LSU load SRAM -> NRAM (Triton's staging read path). Decides whether
    // the task's LSU can address SRAM at all in the dlsym+invoke mode.
    os << "__mlu_func__ void __tl_mlu_ld_nram_sram(bfloat16_t* dst,"
          " const bfloat16_t* src) {\n"
          "#if __BANG_ARCH__ == 592\n"
          "  __asm__ volatile(\"ld.stride.nram.sram [%0], [%1],"
          " 16384, 16384, 16384, 0;\" : : \"r\"(dst), \"r\"(src));\n"
          "#else\n"
          "  __memcpy(dst, src, 16384, SRAM2NRAM);\n"
          "#endif\n"
          "}\n";
    // parameterized-byte form: the three numbers' meaning is being
    // decoded (the fixed form used 16384 x3; the Triton dump used
    // 128-byte chunks); probes sweep n.
    os << "__mlu_func__ void __tl_mlu_ld_nram_sram_n(bfloat16_t* dst,"
          " const bfloat16_t* src, int n) {\n"
          "#if __BANG_ARCH__ == 592\n"
          "  __asm__ volatile(\"ld.stride.nram.sram [%0], [%1],"
          " %2, %2, %2, 0;\" : : \"r\"(dst), \"r\"(src), \"r\"(n));\n"
          "#else\n"
          "  __memcpy(dst, src, n, SRAM2NRAM);\n"
          "#endif\n"
          "}\n";
    // THE TRITON FORM: 128-byte chunks in a loop (fa_kernel.mlisa's
    // ld.stride.nram.sram [dst],[src], 128, 128, 128, 0 pattern). The
    // single-large-shot form appears to be a no-op on mtp_592; non-592
    // falls back to standard SRAM2NRAM __memcpy.
    os << "__mlu_func__ void __tl_mlu_ld_nram_sram_chunked(bfloat16_t* dst,"
          " const bfloat16_t* src, int nbytes) {\n"
          "#if __BANG_ARCH__ == 592\n"
          "  char* d = (char*)dst; const char* s = (const char*)src;\n"
          "  for (int c = 0; c < nbytes; c += 128) {\n"
          "    __asm__ volatile(\"ld.stride.nram.sram [%0], [%1],"
          " 128, 128, 128, 0;\" : : \"r\"(d + c), \"r\"(s + c));\n"
          "  }\n"
          "#else\n"
          "  __memcpy(dst, src, nbytes, SRAM2NRAM);\n"
          "#endif\n"
          "}\n";
    // Row-sum pool reduction over the last dim: params (rows, w) on
    // mtp_592; f32 in, f32 [rows] out. Non-592 falls back to __bang_sumpool
    // on HWC = [rows, w, 1] with window [1, w] and stride [sw=w, sh=1].
    os << "__mlu_func__ void __tl_mlu_pool_sum(float* dst, const float* src,"
          " int m4, int w) {\n"
          "#if __BANG_ARCH__ == 592\n"
          "  __asm__ volatile(\"pool.sum.mstride.nram.f32 [%0], [%1],"
          " %2, %3, 1, %3, 1, 1, 1, 1;\" : : \"r\"(dst), \"r\"(src),"
          " \"r\"(m4), \"r\"(w));\n"
          "#else\n"
          "  __bang_sumpool(dst, src, 1, m4, w, 1, w, w, 1);\n"
          "#endif\n"
          "}\n";
    // Async MOVE-pipe SRAM->NRAM b16 transpose [M, N] -> [N, M] (M, N % 32 == 0).
    // Overlaps with NFU conv.nram and replaces separate SRAM2NRAM + __bang_transpose.
    os << "__mlu_func__ void __tl_mlu_trans_sram_to_nram_b16("
          "bfloat16_t* dst, const bfloat16_t* src, int M, int N) {\n"
          "#if __BANG_ARCH__ == 592\n"
          "  int in0 = 64, in1 = 32, is1 = N * 2;\n"
          "  int in3 = N / 32, is3 = 64, in4 = M / 32, is4 = 32 * N * 2;\n"
          "  int dn0 = 64, dn1 = 32, ds1 = M * 2;\n"
          "  int dn3 = in3, ds3 = 32 * M * 2, dn4 = in4, ds4 = 64;\n"
          "  __asm__ volatile(\n"
          "    \"trans.tiling.async.nram.sram.b16 [%0], [%1], \"\n"
          "    \"%2, %3, %4, 1, 0, %5, %6, %7, %8, 1, 0, \"\n"
          "    \"%9, %10, %11, 1, 0, %12, %13, %14, %15, 1, 0;\"\n"
          "    : : \"r\"(dst), \"r\"(src),\n"
          "        \"r\"(in0), \"r\"(in1), \"r\"(is1), \"r\"(in3), \"r\"(is3), \"r\"(in4), \"r\"(is4),\n"
          "        \"r\"(dn0), \"r\"(dn1), \"r\"(ds1), \"r\"(dn3), \"r\"(ds3), \"r\"(dn4), \"r\"(ds4));\n"
          "#else\n"
          "  __nram__ bfloat16_t tmp[256 * 128];\n"
          "  __memcpy(tmp, src, (size_t)M * N * sizeof(bfloat16_t), SRAM2NRAM);\n"
          "  __sync_move();\n"
          "  __bang_transpose(dst, tmp, M, N);\n"
          "#endif\n"
          "}\n";
    // Async MOVE-pipe NRAM f32 [M, N] -> WRAM bf16 [N, M] fused cast + transpose +
    // map16 filter layout (M % 32 == 0, N % 64 == 0). Overlaps with NFU conv.nram.
    os << "__mlu_func__ void __tl_mlu_trans_nram_f32_to_wram_bf16("
          "__wram__ bfloat16_t* dst, const float* src, int M, int N) {\n"
          "#if __BANG_ARCH__ == 592\n"
          "  int lt_stride = __wram_size__ / 16;\n"
          "  int is1 = N * 4, in4 = N / 64, in5 = M / 16, is5 = 16 * N * 4;\n"
          "  int ds1 = M * 2, ds2 = lt_stride, ds3 = 4 * lt_stride;\n"
          "  int dn4 = in4, ds4 = ds1 * 4, dn5 = in5;\n"
          "  __asm__ volatile(\n"
          "    \"trans.tiling.async.wram.nram.b32 [%0], [%1], \"\n"
          "    \"64, 16, %2, 1, 0, 4, 64, %3, 256, %4, %5, \"\n"
          "    \"64, 4, %6, 4, %7, 4, %8, %9, %10, %11, 32, .cvt.rn.bf16.f32();\"\n"
          "    : : \"r\"(dst), \"r\"(src),\n"
          "        \"r\"(is1), \"r\"(in4), \"r\"(in5), \"r\"(is5),\n"
          "        \"r\"(ds1), \"r\"(ds2), \"r\"(ds3), \"r\"(dn4), \"r\"(ds4), \"r\"(dn5));\n"
          "#else\n"
          "  (void)dst; (void)src; (void)M; (void)N;\n"
          "#endif\n"
          "}\n";
    // Async MOVE-pipe NRAM->NRAM b16 transpose [M, N] -> [N, M] (M, N % 32 == 0).
    os << "__mlu_func__ void __tl_mlu_trans_nram_to_nram_b16("
          "bfloat16_t* dst, const bfloat16_t* src, int M, int N) {\n"
          "#if __BANG_ARCH__ == 592\n"
          "  int in0 = 64, in1 = 32, is1 = N * 2;\n"
          "  int in3 = N / 32, is3 = 64, in4 = M / 32, is4 = 32 * N * 2;\n"
          "  int dn0 = 64, dn1 = 32, ds1 = M * 2;\n"
          "  int dn3 = in3, ds3 = 32 * M * 2, dn4 = in4, ds4 = 64;\n"
          "  __asm__ volatile(\n"
          "    \"trans.tiling.async.nram.nram.b16 [%0], [%1], \"\n"
          "    \"%2, %3, %4, 1, 0, %5, %6, %7, %8, 1, 0, \"\n"
          "    \"%9, %10, %11, 1, 0, %12, %13, %14, %15, 1, 0;\"\n"
          "    : : \"r\"(dst), \"r\"(src),\n"
          "        \"r\"(in0), \"r\"(in1), \"r\"(is1), \"r\"(in3), \"r\"(is3), \"r\"(in4), \"r\"(is4),\n"
          "        \"r\"(dn0), \"r\"(dn1), \"r\"(ds1), \"r\"(dn3), \"r\"(ds3), \"r\"(dn4), \"r\"(ds4));\n"
          "#else\n"
          "  __bang_transpose(dst, (bfloat16_t*)src, M, N);\n"
          "#endif\n"
          "}\n";
    // Async MOVE-pipe SRAM->WRAM b16 map16 filter load [co, ci] (co % 64 == 0).
    os << "__mlu_func__ void __tl_mlu_reshape_filter_sram_to_wram_b16("
          "__wram__ bfloat16_t* dst, const void* src, int co, int ci) {\n"
          "#if __BANG_ARCH__ == 592\n"
          "  int lt_stride = __wram_size__ / 16;\n"
          "  int seg = 4 * ci * 2;\n"
          "  int seg1 = co / 64 - 1;\n"
          "  __memcpy_async(dst, src, seg, SRAM2WRAM,\n"
          "                 lt_stride, 15, seg, seg1,\n"
          "                 seg, 15, 64 * ci * 2, seg1);\n"
          "#else\n"
          "  (void)dst; (void)src; (void)co; (void)ci;\n"
          "#endif\n"
          "}\n";
    // Async MOVE-pipe SRAM->WRAM b16 fused transpose + map16 filter load:
    // SRAM [M, N] -> WRAM [N, M] (M % 32 == 0, N % 64 == 0).
    os << "__mlu_func__ void __tl_mlu_trans_sram_to_wram_b16("
          "__wram__ bfloat16_t* dst, const void* src, int M, int N) {\n"
          "#if __BANG_ARCH__ == 592\n"
          "  int lt_stride = __wram_size__ / 16;\n"
          "  int sn0 = 64, sn1 = 32, ss1 = N * 2;\n"
          "  int sn3 = N / 32, ss3 = 64, sn4 = M / 32, ss4 = 32 * N * 2;\n"
          "  int dn0 = 64, dn1 = 4, ds1 = M * 2;\n"
          "  int dn2 = 8, ds2 = lt_stride, dn3 = 2, ds3 = 8 * lt_stride;\n"
          "  int dn4 = N / 64, ds4 = 4 * M * 2, dn5 = sn4, ds5 = 64;\n"
          "  __asm__ volatile(\n"
          "    \"trans.tiling.async.wram.sram.b16 [%0], [%1], \"\n"
          "    \"%2, %3, %4, 1, 0, %5, %6, %7, %8, 1, 0, \"\n"
          "    \"%9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19;\"\n"
          "    : : \"r\"(dst), \"r\"(src),\n"
          "        \"r\"(sn0), \"r\"(sn1), \"r\"(ss1), \"r\"(sn3), \"r\"(ss3), \"r\"(sn4), \"r\"(ss4),\n"
          "        \"r\"(dn0), \"r\"(dn1), \"r\"(ds1), \"r\"(dn2), \"r\"(ds2),\n"
          "        \"r\"(dn3), \"r\"(ds3), \"r\"(dn4), \"r\"(ds4), \"r\"(dn5), \"r\"(ds5));\n"
          "#else\n"
          "  (void)dst; (void)src; (void)M; (void)N;\n"
          "#endif\n"
          "}\n";
    // Async IO-pipe NRAM->GDRAM 2D strided float32 atomic-add reduction.
    // iter0: elements per row; iter1: num_rows - 1; strides in bytes.
    os << "__mlu_func__ void __tl_mlu_atomic_add_async_f32("
          "float* dst, const float* src, int iter0, int iter1,"
          " int dst_stride, int src_stride) {\n"
          "#if __BANG_ARCH__ == 592\n"
          "  __asm__ volatile(\n"
          "    \"atom.add.3d.reduce.async.gdram.nram.f32 [%0], [%1], \"\n"
          "    \"%2, %3, 0, %4, 0, %5, 0;\"\n"
          "    : : \"r\"(dst), \"r\"(src), \"r\"(iter0), \"r\"(iter1),\n"
          "        \"r\"(dst_stride), \"r\"(src_stride));\n"
          "#else\n"
          "  for (int i = 0; i <= iter1; ++i) {\n"
          "    __bang_atomic_reduce_add((float*)((char*)dst + i * dst_stride),\n"
          "                             (float*)((char*)src + i * src_stride), iter0);\n"
          "  }\n"
          "#endif\n"
          "}\n";
    // Fully generic conv: ci/rows/co/kstride all runtime registers, the
    // modifier accepts a register operand (verified on-device,
    // probe_convgen.py: ci=64/128 both exact). One helper covers every ci;
    // accumulate selects .add.partial, cvt selects the f32-input
    // .cvt.src form (the bf16 operand pointer is reinterpreted as float*
    // locally -- the two views share the address). Non-592 falls back to
    // standard __bang_matmul + post-op scaling (arch-specific fused conv
    // will replace this once mtp_617 hardware is verified).
    os << "__mlu_func__ void __tl_mlu_conv_gen(float* c, const void* a,"
          " const __wram__ bfloat16_t* w, float scale, int ci, int rows,"
          " int co, int accumulate, int cvt) {\n"
          "  const bfloat16_t* ab = (const bfloat16_t*)a;\n"
          "#if __BANG_ARCH__ == 592\n"
          "  int ks = ci << 1;\n"
          "  const float* af = (const float*)a;\n"
          "  if (accumulate && cvt)\n"
          "    __asm__ volatile(\"conv.nram.rn.f32.bf16.bf16 [%0], [%1], [%2],"
          " %3, %4, 1, 1, 1, 1, 1, %5, .mstride(1), .kstride(%6),"
          " .indilation(1, 1), .add.partial.rn([%0]), .cvt.src.rn.f32();\""
          " : : \"r\"(c), \"r\"(ab), \"r\"(w), \"r\"(ci), \"r\"(rows), \"r\"(co),"
          " \"r\"(ks));\n"
          "  else if (accumulate)\n"
          "    __asm__ volatile(\"conv.nram.rn.f32.bf16.bf16 [%0], [%1], [%2],"
          " %3, %4, 1, 1, 1, 1, 1, %5, .mstride(1), .kstride(%6),"
          " .indilation(1, 1), .add.partial.rn([%0]);\""
          " : : \"r\"(c), \"r\"(ab), \"r\"(w), \"r\"(ci), \"r\"(rows), \"r\"(co),"
          " \"r\"(ks));\n"
          "  else if (cvt)\n"
          "    __asm__ volatile(\"conv.nram.rn.f32.bf16.bf16 [%0], [%1], [%2],"
          " %3, %4, 1, 1, 1, 1, 1, %5, .mstride(1), .kstride(%6),"
          " .indilation(1, 1), .mul.scalar.rn(%7), .cvt.src.rn.f32();\""
          " : : \"r\"(c), \"r\"(af), \"r\"(w), \"r\"(ci), \"r\"(rows), \"r\"(co),"
          " \"r\"(ks), \"r\"(scale));\n"
          "  else\n"
          "    __asm__ volatile(\"conv.nram.rn.f32.bf16.bf16 [%0], [%1], [%2],"
          " %3, %4, 1, 1, 1, 1, 1, %5, .mstride(1), .kstride(%6),"
          " .indilation(1, 1), .mul.scalar.rn(%7);\""
          " : : \"r\"(c), \"r\"(ab), \"r\"(w), \"r\"(ci), \"r\"(rows), \"r\"(co),"
          " \"r\"(ks), \"r\"(scale));\n"
          "#else\n"
          "  (void)accumulate; (void)cvt;\n"
          "  __bang_matmul(c, ab, w, rows, ci, co);\n"
          "  if (scale != 1.0f) { __bang_mul_scalar(c, c, scale, rows * co); }\n"
          "#endif\n"
          "}\n";
    // The bias-fusion spelling probes (bias_as/a/br/b, retired
    // 2026-11-05) settled the modifier: .add.scalar.rn assembles and
    // computes exactly (probe_convbias.py). QK conv with a fused BIAS:
    // (q@k^T)*scale + bias in one instruction -- the enabler for the
    // one-pass exp_less0 softmax: bias = -shift puts the exp argument
    // in range.
    os << "__mlu_func__ void __tl_mlu_conv_gen_b(float* c, const bfloat16_t* a,"
          " const __wram__ bfloat16_t* w, float scale, float bias, int ci,"
          " int rows, int co, int cvt) {\n"
          "#if __BANG_ARCH__ == 592\n"
          "  int ks = ci << 1;\n"
          "  const float* af = (const float*)a;\n"
          "  if (cvt)\n"
          "    __asm__ volatile(\"conv.nram.rn.f32.bf16.bf16 [%0], [%1], [%2],"
          " %3, %4, 1, 1, 1, 1, 1, %5, .mstride(1), .kstride(%6),"
          " .indilation(1, 1), .mul.scalar.rn(%7), .add.scalar.rn(%8),"
          " .cvt.src.rn.f32();\""
          " : : \"r\"(c), \"r\"(af), \"r\"(w), \"r\"(ci), \"r\"(rows), \"r\"(co),"
          " \"r\"(ks), \"r\"(scale), \"r\"(bias));\n"
          "  else\n"
          "    __asm__ volatile(\"conv.nram.rn.f32.bf16.bf16 [%0], [%1], [%2],"
          " %3, %4, 1, 1, 1, 1, 1, %5, .mstride(1), .kstride(%6),"
          " .indilation(1, 1), .mul.scalar.rn(%7), .add.scalar.rn(%8);\""
          " : : \"r\"(c), \"r\"(a), \"r\"(w), \"r\"(ci), \"r\"(rows), \"r\"(co),"
          " \"r\"(ks), \"r\"(scale), \"r\"(bias));\n"
          "#else\n"
          "  (void)cvt;\n"
          "  __bang_matmul(c, a, w, rows, ci, co);\n"
          "  if (scale != 1.0f) { __bang_mul_scalar(c, c, scale, rows * co); }\n"
          "  if (bias != 0.0f) { __bang_add_scalar(c, c, bias, rows * co); }\n"
          "#endif\n"
          "}\n";
    // Fused matmul with scalar scale and per-channel vector sub-bias:
    // c[rows, co] = (a[rows, ci] @ w[co, ci]^T) * scale - bias[co].
    os << "__mlu_func__ void __tl_mlu_conv_gen_sb(float* c, const bfloat16_t* a,"
          " const __wram__ bfloat16_t* w, float scale, const float* bias,"
          " int ci, int rows, int co) {\n"
          "#if __BANG_ARCH__ == 592\n"
          "  int ks = ci << 1;\n"
          "  __asm__ volatile(\"conv.nram.rn.f32.bf16.bf16 [%0], [%1], [%2],"
          " %3, %4, 1, 1, 1, 1, 1, %5, .mstride(1), .kstride(%6),"
          " .indilation(1, 1), .mul.scalar.rn(%7), .sub.bias([%8]);\""
          " : : \"r\"(c), \"r\"(a), \"r\"(w), \"r\"(ci), \"r\"(rows), \"r\"(co),"
          " \"r\"(ks), \"r\"(scale), \"r\"(bias));\n"
          "#else\n"
          "  __bang_matmul(c, a, w, rows, ci, co);\n"
          "  if (scale != 1.0f) { __bang_mul_scalar(c, c, scale, rows * co); }\n"
          "  __bang_cycle_sub(c, c, (float*)bias, rows * co, co);\n"
          "#endif\n"
          "}\n";
    // Fused backward dS matmul:
    // c_bf16[rows, co] = bf16((a[rows, ci] @ w[co, ci]^T - bias[co]) * partial[rows, co]).
    os << "__mlu_func__ void __tl_mlu_conv_gen_ds_bf16(bfloat16_t* c,"
          " const bfloat16_t* a, const __wram__ bfloat16_t* w,"
          " const float* bias, const float* partial,"
          " int ci, int rows, int co) {\n"
          "#if __BANG_ARCH__ == 592\n"
          "  int ks = ci << 1;\n"
          "  __asm__ volatile(\"conv.nram.rn.f32.bf16.bf16 [%0], [%1], [%2],"
          " %3, %4, 1, 1, 1, 1, 1, %5, .mstride(1), .kstride(%6),"
          " .indilation(1, 1), .sub.bias([%7]), .mul.partial([%8]),"
          " .cvt.dst.rn.bf16();\""
          " : : \"r\"(c), \"r\"(a), \"r\"(w), \"r\"(ci), \"r\"(rows), \"r\"(co),"
          " \"r\"(ks), \"r\"(bias), \"r\"(partial));\n"
          "#else\n"
          "  (void)c; (void)a; (void)w; (void)bias; (void)partial;\n"
          "  (void)ci; (void)rows; (void)co;\n"
          "#endif\n"
          "}\n";
    // On-chip indexed NRAM2NRAM gather via the standard BANG C __gather
    // intrinsic (supported >= mtp_592; lowers directly to
    // gather.vector.nram.nram.nram.u16, 151 GB/s verified on MLU590).
    os << "__mlu_func__ void __tl_mlu_gather_n2n("
          "void* dst, const void* src, const void* offs_v,"
          " unsigned seg, unsigned num, unsigned stride,"
          " unsigned offset_unit) {\n"
          "  const unsigned short* offs = (const unsigned short*)offs_v;\n"
          "  __gather(dst, src, offs, seg, NRAM2NRAM, stride, num,"
          " (unsigned short)offset_unit);\n"
          "}\n";
    // pool.max.mstride.nram.f32 on mtp_592 (__bang_maxpool's large-window
    // form is software-emulated slow on mtp_592); non-592 falls back to
    // standard __bang_maxpool.
    os << "__mlu_func__ void __tl_mlu_pool_max(float* dst, float* src,"
          " int a, int b, int c, int d, int e, int f, int g, int h) {\n"
          "#if __BANG_ARCH__ == 592\n"
          "  __asm__ volatile(\"pool.max.mstride.nram.f32 [%0], [%1],"
          " %2, %3, %4, %5, %6, %7, %8, %9;\""
          " : : \"r\"(dst), \"r\"(src), \"r\"(a), \"r\"(b), \"r\"(c), \"r\"(d),"
          " \"r\"(e), \"r\"(f), \"r\"(g), \"r\"(h));\n"
          "#else\n"
          "  (void)f; (void)g; (void)h;\n"
          "  __bang_maxpool(dst, src, 1, a, b, c, d, d, e);\n"
          "#endif\n"
          "}\n";

    // 2D strided GDRAM->NRAM load via the raw __memcpy (the TileLang
    // T.copy path cannot express a strided 2D GDRAM view: layout
    // inference fails). Segments of segbytes; dst spaced dst_str,
    // src spaced src_str, segs total. src = bf16 GDRAM base + off_elems.
    os << "__mlu_func__ void __tl_mlu_load_2d(bfloat16_t* dst,"
          " const bfloat16_t* src, int off_elems, int segbytes,"
          " int dst_str, int src_str, int segs) {"
          " __memcpy(dst, src + off_elems, segbytes, GDRAM2NRAM, dst_str,"
          " src_str, segs - 1);"
          " __sync_move();"
          " }\n";
    // f32 variant (e.g. the (k, T)-major upstream grad panels).
    os << "__mlu_func__ void __tl_mlu_load_2d_f32(float* dst,"
          " const float* src, int off_elems, int segbytes,"
          " int dst_str, int src_str, int segs) {"
          " __memcpy(dst, src + off_elems, segbytes, GDRAM2NRAM, dst_str,"
          " src_str, segs - 1);"
          " __sync_move();"
          " }\n";

    // 2D strided NRAM->GDRAM store (mirror of load_2d): the (k, g)-major
    // output panels go out as k segments of g*4 bytes; dst spaced s*4
    // (the (k, T) GDRAM layout), src spaced g*4.
    os << "__mlu_func__ void __tl_mlu_store_2d(float* dst,"
          " const float* src, int off_elems, int segbytes,"
          " int dst_str, int src_str, int segs) {"
          " __memcpy(dst + off_elems, src, segbytes, NRAM2GDRAM, dst_str,"
          " src_str, segs - 1);"
          " }\n";

    // Probe: NRAM2NRAM strided __memcpy with src_stride=0 (broadcast):
    // dst + s*seg_stride gets the SAME segbytes from src, s = 0..segs-1.
    os << "__mlu_func__ void __tl_mlu_probe_bcast(float* dst,"
          " const float* src, int segbytes, int segs) {"
          " __memcpy(dst, src, segbytes, NRAM2NRAM, segbytes, 0, segs - 1);"
          " __sync_move();"
          " }\n";

    // Probe: __bang_expand_eq is UNSUPPORTED on mtp_592 (cncc rejects the
    // call site) -- kept only as a comment; the broadcast goes through
    // the strided __memcpy probe above.

    // Probe: plain C scalar store -> pool visibility (the OPT-B kill).
    os << "__mlu_func__ void __tl_mlu_probe_cstore_pool(float* out,"
          " float* p, int n) {"
          " p[3] -= 1000.0f;"
          " __tl_mlu_pool_max(out, p, 1, n, 1, n, 1, 1, 1, 1);"
          " __sync_move();"
          " }\n";

    // Generic addressing primitive: bang_move with an element offset on
    // the dst side (the TIR handle cannot mix a pointer with an int; the
    // offset lives in the C body). Reusable per-round row writer.
    os << "__mlu_func__ void __tl_mlu_move_at(float* dst, int off_elems,"
          " const float* src, int nbytes) {"
          " __bang_move(dst + off_elems, src, nbytes);"
          " }\n";
    // Raw pio-tagged barrier on mtp_592; equivalent __sync_cluster_wait on
    // non-592.
    os << "__mlu_func__ void __tl_mlu_bar_pio_4(void) {\n"
          "#if __BANG_ARCH__ == 592\n"
          "  __asm__ volatile(\"barrier.sync.local.pio.pmv.cio.cmv 0, 4;\\n\\t\");\n"
          "#else\n"
          "  __sync_cluster_wait(0, 4, true, true, false, true, true, false);\n"
          "#endif\n"
          "}\n";
    os << "__mlu_func__ void __tl_mlu_bar_pio_5(void) {\n"
          "#if __BANG_ARCH__ == 592\n"
          "  __asm__ volatile(\"barrier.sync.local.pio.pmv.cio.cmv 0, 5;\\n\\t\");\n"
          "#else\n"
          "  __sync_cluster_wait(0, 5, true, true, false, true, true, false);\n"
          "#endif\n"
          "}\n";
    // IO-PIPE load instructions on mtp_592 (the guide's ld/ld.async family);
    // non-592 falls back to standard __memcpy / __memcpy_async.
    os << "__mlu_func__ void __tl_mlu_ld_nram_gdram(bfloat16_t* dst,"
          " const bfloat16_t* src) {\n"
          "#if __BANG_ARCH__ == 592\n"
          "  __asm__ volatile(\"ld.stride.nram.gdram [%0], [%1],"
          " 16384, 16384, 16384, 0;\" : : \"r\"(dst), \"r\"(src));\n"
          "#else\n"
          "  __memcpy(dst, src, 16384, GDRAM2NRAM);\n"
          "#endif\n"
          "}\n";
    os << "__mlu_func__ void __tl_mlu_ld_async_nram_gdram(bfloat16_t* dst,"
          " const bfloat16_t* src) {\n"
          "#if __BANG_ARCH__ == 592\n"
          "  __asm__ volatile(\"ld.async.stride.nram.gdram [%0], [%1],"
          " 16384, 16384, 16384, 0;\" : : \"r\"(dst), \"r\"(src));\n"
          "#else\n"
          "  __memcpy_async(dst, src, 16384, GDRAM2NRAM);\n"
          "#endif\n"
          "}\n";
    os << "__mlu_func__ void __tl_mlu_ld_sram_gdram(bfloat16_t* dst,"
          " const bfloat16_t* src) {\n"
          "#if __BANG_ARCH__ == 592\n"
          "  __asm__ volatile(\"ld.nopred.stride.sram.gdram [%0], [%1],"
          " 16384, 16384, 16384, 0;\" : : \"r\"(dst), \"r\"(src));\n"
          "#else\n"
          "  __memcpy(dst, src, 16384, GDRAM2SRAM);\n"
          "#endif\n"
          "}\n";
    // THE TRITON FILL: per-lane LSU GDRAM->SRAM load on mtp_592; non-592
    // falls back to standard GDRAM2SRAM __memcpy.
    os << "__mlu_func__ void __tl_mlu_ld_sram_gdram_n(bfloat16_t* dst,"
          " const bfloat16_t* src, int n) {\n"
          "#if __BANG_ARCH__ == 592\n"
          "  __asm__ volatile(\"ld.nopred.stride.sram.gdram [%0], [%1],"
          " %2, %2, %2, 0;\" : : \"r\"(dst), \"r\"(src), \"r\"(n));\n"
          "#else\n"
          "  __memcpy(dst, src, n, GDRAM2SRAM);\n"
          "#endif\n"
          "}\n";
    // Triton-MLU's cluster barrier verbatim on mtp_592 (fa_kernel.mlisa):
    // barrier.sync.local.pio.pmv.cio.cmv 0, <tag>. Non-592 falls back to
    // standard __sync_cluster().
    for (int tag = 0; tag <= 7; ++tag) {
      os << "__mlu_func__ void __tl_mlu_bar_tag_" << tag << "(void) {\n"
            "#if __BANG_ARCH__ == 592\n"
            "  __asm__ volatile(\"barrier.sync.local.pio.pmv.cio.cmv 0, "
         << tag << ";\\n\\t\");\n"
            "#else\n"
            "  __sync_cluster();\n"
            "#endif\n"
            "}\n";
    }
    // Un-tiler for the conv engine's output -> row-major f32 [64][128] on
    // mtp_592 (probe_conv4.py). Non-592 falls back to a plain NRAM copy.
    os << "__mlu_func__ void __tl_mlu_untilt_qk(float* dst, const float* src) {\n"
          "#if __BANG_ARCH__ == 592\n"
          "  __asm__ volatile(\"trans.tiling.nram.b32 [%0], [%1],"
          " 64, 16, 64, 1, 4096, 4, 1024, 1, 64, 1, 4096,"
          " 64, 16, 256, 1, 4096, 4, 64, 1, 4096, 1, 4096;\""
          " : : \"r\"(dst), \"r\"(src));\n"
          "#else\n"
          "  __bang_move(dst, src, 64 * 128 * sizeof(float));\n"
          "#endif\n"
          "}\n";
    if (!uses_mlu_h_ && !uses_bang_gemm_ && !uses_nram_gemm_lean_ &&
        !uses_nram_gemm_full_ && !uses_nram_gemm_bf16_lean_ &&
        !uses_nram_gemm_bf16_full_ && !uses_nram_gemm_f16_lean_ &&
        !uses_nram_gemm_f16_full_ && !uses_elementwise_ &&
        !uses_reduce_max_ && !uses_reduce_min_ && !uses_reduce_bf16_ &&
        !uses_reduce_f16_ && !uses_reduce_sum_ && !uses_transpose_) {
      return;
    }
    // mlu.h is the umbrella BANG header (types + device functions + math
    // extensions such as __bang_expand_*); cncc only auto-includes the base
    // device functions.
    os << "#include <mlu.h>\n";
    if (uses_scratch_f32_) {
      // Single uninitialized 32 KiB NRAM scratch shared across leaf 2D reduce
      // and row-broadcast helpers (avoids 4x duplicate static NRAM bloat).
      os << "__nram__ float __tl_mlu_scratch_f32[8192];\n";
    }
    if (uses_elementwise_) {
      os << R"(

// Contiguous NRAM elementwise helpers. Callers guarantee count is a positive
// multiple of 64, the BANG NFU granularity on MLU590. The generated source is
// wrapped in extern "C", so dtype-specific names are used instead of templates.
#define TL_MLU_EW_DEFINE(T, I, suffix)                                                \
__mlu_func__ void __tl_mlu_ew_##suffix##_fill(T* dst, T value, int32_t count) {      \
  __bang_write_value(dst, count, value);                                               \
}                                                                                      \
__mlu_func__ void __tl_mlu_ew_##suffix##_add(                                         \
    T* dst, const T* lhs, const T* rhs, int32_t count) {                              \
  __bang_add(dst, lhs, rhs, count);                                                    \
}                                                                                      \
__mlu_func__ void __tl_mlu_ew_##suffix##_sub(                                         \
    T* dst, const T* lhs, const T* rhs, int32_t count) {                              \
  __bang_sub(dst, lhs, rhs, count);                                                    \
}                                                                                      \
__mlu_func__ void __tl_mlu_ew_##suffix##_mul(                                         \
    T* dst, const T* lhs, const T* rhs, int32_t count) {                              \
  __bang_mul(dst, lhs, rhs, count);                                                    \
}                                                                                      \
__mlu_func__ void __tl_mlu_ew_##suffix##_max(                                         \
    T* dst, const T* lhs, const T* rhs, int32_t count) {                              \
  __bang_maxequal(dst, lhs, rhs, count);                                               \
}                                                                                      \
__mlu_func__ void __tl_mlu_ew_##suffix##_min(                                         \
    T* dst, const T* lhs, const T* rhs, int32_t count) {                              \
  __bang_minequal(dst, lhs, rhs, count);                                               \
}                                                                                      \
__mlu_func__ void __tl_mlu_ew_##suffix##_mul_scalar(                                  \
    T* dst, const T* src, T scalar, int32_t count) {                                  \
  __bang_mul_scalar(dst, src, scalar, count);                                         \
}                                                                                      \
__mlu_func__ void __tl_mlu_ew_##suffix##_add_scalar(                                  \
    T* dst, const T* src, T scalar, int32_t count) {                                  \
  __bang_add_scalar(dst, src, scalar, count);                                         \
}                                                                                      \
__mlu_func__ void __tl_mlu_ew_##suffix##_sub_scalar(                                  \
    T* dst, const T* src, T scalar, int32_t count) {                                  \
  __bang_sub_scalar(dst, src, scalar, count);                                         \
}                                                                                      \
__mlu_func__ void __tl_mlu_ew_##suffix##_max_scalar(                                  \
    T* dst, T* src, T scalar, int32_t count) {                                        \
  __bang_maximum_scalar(dst, src, scalar, count);                                     \
}                                                                                      \
__mlu_func__ void __tl_mlu_ew_##suffix##_min_scalar(                                  \
    T* dst, T* src, T scalar, int32_t count) {                                        \
  __bang_minimum_scalar(dst, src, scalar, count);                                     \
}                                                                                      \
__mlu_func__ void __tl_mlu_ew_##suffix##_exp2(                                        \
    T* dst, const T* src, int32_t count) {                                            \
  __bang_pow2(dst, src, count);                                                        \
}                                                                                      \
__mlu_func__ void __tl_mlu_ew_##suffix##_select_zero(                                 \
    T* dst, T* mask, const T* t_val, int32_t count) {                                 \
  I* mi = (I*)mask;                                                                    \
  __bang_ne_scalar(mi, mi, (I)0, (uint32_t)count);                                    \
  __bang_mul_scalar(mi, mi, (I)-1, (uint32_t)count);                                  \
  __bang_band(dst, t_val, (const T*)mask, (uint32_t)count);                           \
}                                                                                      \
__mlu_func__ void __tl_mlu_ew_##suffix##_select(                                      \
    T* dst, T* mask, T* t_scratch, const T* t_val, const T* f_val, int32_t count) {   \
  I* mi = (I*)mask;                                                                    \
  __bang_ne_scalar(mi, mi, (I)0, (uint32_t)count);                                    \
  __bang_mul_scalar(mi, mi, (I)-1, (uint32_t)count);                                  \
  __bang_band(t_scratch, t_val, (const T*)mask, (uint32_t)count);                     \
  __bang_bnot(mask, (const T*)mask, (uint32_t)count);                                 \
  __bang_band(dst, f_val, (const T*)mask, (uint32_t)count);                           \
  __bang_bor(dst, dst, t_scratch, (uint32_t)count);                                   \
}
TL_MLU_EW_DEFINE(float, int32_t, f32)
TL_MLU_EW_DEFINE(bfloat16_t, int16_t, bf16)
#undef TL_MLU_EW_DEFINE
#define TL_MLU_EW_DEFINE_F16(T, I, suffix)                                            \
__mlu_func__ void __tl_mlu_ew_##suffix##_fill(T* dst, T value, int32_t count) {      \
  __bang_write_value(dst, count, value);                                               \
}                                                                                      \
__mlu_func__ void __tl_mlu_ew_##suffix##_add(                                         \
    T* dst, const T* lhs, const T* rhs, int32_t count) {                              \
  __bang_add(dst, lhs, rhs, count);                                                    \
}                                                                                      \
__mlu_func__ void __tl_mlu_ew_##suffix##_sub(                                         \
    T* dst, const T* lhs, const T* rhs, int32_t count) {                              \
  __bang_sub(dst, lhs, rhs, count);                                                    \
}                                                                                      \
__mlu_func__ void __tl_mlu_ew_##suffix##_mul(                                         \
    T* dst, const T* lhs, const T* rhs, int32_t count) {                              \
  __bang_mul(dst, lhs, rhs, count);                                                    \
}                                                                                      \
__mlu_func__ void __tl_mlu_ew_##suffix##_max(                                         \
    T* dst, const T* lhs, const T* rhs, int32_t count) {                              \
  __bang_maxequal(dst, lhs, rhs, count);                                               \
}                                                                                      \
__mlu_func__ void __tl_mlu_ew_##suffix##_min(                                         \
    T* dst, const T* lhs, const T* rhs, int32_t count) {                              \
  __bang_minequal(dst, lhs, rhs, count);                                               \
}                                                                                      \
__mlu_func__ void __tl_mlu_ew_##suffix##_mul_scalar(                                  \
    T* dst, const T* src, T scalar, int32_t count) {                                  \
  __bang_mul_scalar(dst, src, scalar, count);                                         \
}                                                                                      \
__mlu_func__ void __tl_mlu_ew_##suffix##_add_scalar(                                  \
    T* dst, const T* src, T scalar, int32_t count) {                                  \
  __bang_add_scalar(dst, src, scalar, count);                                         \
}                                                                                      \
__mlu_func__ void __tl_mlu_ew_##suffix##_sub_scalar(                                  \
    T* dst, const T* src, T scalar, int32_t count) {                                  \
  __bang_sub_scalar(dst, src, scalar, count);                                         \
}                                                                                      \
__mlu_func__ void __tl_mlu_ew_##suffix##_max_scalar(                                  \
    T* dst, T* src, T scalar, int32_t count) {                                        \
  __bang_maximum_scalar(dst, src, scalar, count);                                     \
}                                                                                      \
__mlu_func__ void __tl_mlu_ew_##suffix##_min_scalar(                                  \
    T* dst, T* src, T scalar, int32_t count) {                                        \
  __bang_minimum_scalar(dst, src, scalar, count);                                     \
}                                                                                      \
__mlu_func__ void __tl_mlu_ew_##suffix##_select_zero(                                 \
    T* dst, T* mask, const T* t_val, int32_t count) {                                 \
  I* mi = (I*)mask;                                                                    \
  __bang_ne_scalar(mi, mi, (I)0, (uint32_t)count);                                    \
  __bang_mul_scalar(mi, mi, (I)-1, (uint32_t)count);                                  \
  __bang_band(dst, t_val, (const T*)mask, (uint32_t)count);                           \
}                                                                                      \
__mlu_func__ void __tl_mlu_ew_##suffix##_select(                                      \
    T* dst, T* mask, T* t_scratch, const T* t_val, const T* f_val, int32_t count) {   \
  I* mi = (I*)mask;                                                                    \
  __bang_ne_scalar(mi, mi, (I)0, (uint32_t)count);                                    \
  __bang_mul_scalar(mi, mi, (I)-1, (uint32_t)count);                                  \
  __bang_band(t_scratch, t_val, (const T*)mask, (uint32_t)count);                     \
  __bang_bnot(mask, (const T*)mask, (uint32_t)count);                                 \
  __bang_band(dst, f_val, (const T*)mask, (uint32_t)count);                           \
  __bang_bor(dst, dst, t_scratch, (uint32_t)count);                                   \
}
TL_MLU_EW_DEFINE_F16(half, int16_t, f16)
#undef TL_MLU_EW_DEFINE_F16
)";
      if (uses_scratch_f32_) {
        os << R"(
#define TL_MLU_EW_ROWBCAST_F32(op, cycle_fn, scalar_fn)                          \
__mlu_func__ void __tl_mlu_ew_f32_rowbcast_##op(                                 \
    float* dst, const float* src, const float* vec, int32_t rows, int32_t cols) {\
  if ((rows & 63) == 0 && (cols & 63) == 0 && cols <= 128) {                     \
    float* tmp = __tl_mlu_scratch_f32;                                           \
    for (int32_t r0 = 0; r0 < rows; r0 += 64) {                                  \
      __bang_transpose(tmp, (float*)(src + r0 * cols), 64, cols);                \
      cycle_fn(tmp, tmp, (float*)(vec + r0), 64 * cols, 64);                     \
      __bang_transpose(dst + r0 * cols, tmp, cols, 64);                          \
    }                                                                            \
  } else {                                                                       \
    for (int32_t r = 0; r < rows; ++r) {                                         \
      scalar_fn(dst + r * cols, src + r * cols, vec[r], cols);                   \
    }                                                                            \
  }                                                                              \
}
TL_MLU_EW_ROWBCAST_F32(sub, __bang_cycle_sub, __bang_sub_scalar)
TL_MLU_EW_ROWBCAST_F32(add, __bang_cycle_add, __bang_add_scalar)
TL_MLU_EW_ROWBCAST_F32(mul, __bang_cycle_mul, __bang_mul_scalar)
#undef TL_MLU_EW_ROWBCAST_F32
)";
      }
    }
    if (uses_reduce_max_) {
      os << R"(

// One contiguous float row. n is a positive multiple of 64. The row loop stays
// outside these helpers so the cluster pass can keep each IPU on its own rows.
__mlu_func__ void __tl_mlu_reduce_max(float* dst, const float* src, int32_t n, int32_t clear) {
  __nram__ float partial[64];
  __bang_maxpool(partial, src, 1, 1, (uint32_t)n, 1, (uint32_t)n, 1, 1);
  *dst = clear ? partial[0] : fmaxf(*dst, partial[0]);
}

// Full-buffer float max via one hardware __bang_argmax (count is a positive
// multiple of 64, e.g. fused 2D dim=0 + 1D block-max reduction).
__mlu_func__ void __tl_mlu_reduce_all_max(float* dst, const float* src, int32_t count, int32_t clear) {
  __nram__ float partial[64];
  __bang_argmax(partial, (float*)src, (uint32_t)count);
  *dst = clear ? partial[0] : fmaxf(*dst, partial[0]);
}
)";
      if (uses_scratch_f32_) {
        os << R"(
// One 2D float panel [rows, cols] with cols a positive multiple of 64 (< 65536).
// On mtp_592, 64-aligned panels use transpose + pool.max.mstride + vector
// __bang_maxequal (avoiding software-emulated large-window __bang_maxpool and
// scalar clear=0 loops); other shapes/arches keep the 9-arg __bang_maxpool path.
__mlu_func__ void __tl_mlu_reduce2d_max(float* dst, const float* src, int32_t rows, int32_t cols, int32_t clear) {
#if __BANG_ARCH__ == 592
  if ((rows & 63) == 0 && (cols & 63) == 0 && cols <= 128) {
    float* tmp = __tl_mlu_scratch_f32;
    __nram__ float partial[64];
    for (int32_t r0 = 0; r0 < rows; r0 += 64) {
      __bang_transpose(tmp, (float*)(src + r0 * cols), 64, cols);
      __tl_mlu_pool_max(partial, tmp, 64, 1, cols, 1, cols, 1, 1, 1);
      if (clear) {
        __bang_move(dst + r0, partial, 64 * sizeof(float));
      } else {
        __bang_maxequal(dst + r0, dst + r0, partial, 64);
      }
    }
    return;
  }
#endif
  __nram__ float partial[256];
  for (int32_t r0 = 0; r0 < rows; r0 += 256) {
    int32_t chunk = rows - r0;
    if (chunk > 256) chunk = 256;
    __bang_maxpool(partial, src + r0 * cols, 1, (uint32_t)chunk, (uint32_t)cols,
                   1, (uint32_t)cols, (uint32_t)cols, 1);
    if (clear) {
      __bang_move(dst + r0, partial, chunk * sizeof(float));
    } else {
      for (int32_t i = 0; i < chunk; ++i) {
        dst[r0 + i] = fmaxf(dst[r0 + i], partial[i]);
      }
    }
  }
}
)";
      }
      os << R"(
// Axis-0 pool reduce on a [rows, cols] panel: dst[j] = reduce over src[:, j].
// On mtp_592, 64-aligned cols use __tl_mlu_pool_max directly (zero scratch,
// arbitrary rows*cols); otherwise falls back to the halving tree.
__mlu_func__ void __tl_mlu_reduce2da_max(float* dst, const float* src, int32_t rows, int32_t cols, int32_t clear) {
#if __BANG_ARCH__ == 592
  if ((cols & 63) == 0 && cols <= 256) {
    __nram__ float partial[256];
    __tl_mlu_pool_max(partial, (float*)src, cols, 1, rows, 1, rows, 1, 1, 1);
    if (clear) {
      __bang_move(dst, partial, cols * sizeof(float));
    } else {
      __bang_maxequal(dst, dst, partial, cols);
    }
    return;
  }
#endif
  if (((rows & (rows - 1)) != 0) || rows * cols > 8192 || rows < 2) {
    for (int32_t c = 0; c < cols; ++c) {
      float acc = src[c];
      for (int32_t r = 1; r < rows; ++r) {
        acc = fmaxf(acc, src[r * cols + c]);
      }
      dst[c] = clear ? acc : fmaxf(dst[c], acc);
    }
    return;
  }
  __nram__ float bufA[4096];
  __nram__ float bufB[2048];
  int32_t h = rows;
  __bang_maxequal(bufA, src, src + h / 2 * cols, h / 2 * cols);
  h /= 2;
  const float* in = bufA;
  float* out = bufB;
  while (h > 1) {
    __bang_maxequal(out, in, in + h / 2 * cols, h / 2 * cols);
    h /= 2;
    const float* t = in;
    in = out;
    out = (float*)t;
  }
  if (clear) {
    __bang_move(dst, in, cols * sizeof(float));
  } else {
    for (int32_t i = 0; i < cols; ++i) {
      dst[i] = fmaxf(dst[i], in[i]);
    }
  }
}

)";;
    }
    if (uses_reduce_min_) {
      os << R"(

// Mirror of the max helpers using __bang_minpool / __bang_minequal / fminf.
__mlu_func__ void __tl_mlu_reduce_min(float* dst, const float* src, int32_t n, int32_t clear) {
  __nram__ float partial[64];
  __bang_minpool(partial, src, 1, 1, (uint32_t)n, 1, (uint32_t)n, 1, 1);
  *dst = clear ? partial[0] : fminf(*dst, partial[0]);
}
__mlu_func__ void __tl_mlu_reduce2d_min(float* dst, const float* src, int32_t rows, int32_t cols, int32_t clear) {
  __nram__ float partial[256];
  for (int32_t r0 = 0; r0 < rows; r0 += 256) {
    int32_t chunk = rows - r0;
    if (chunk > 256) chunk = 256;
    __bang_minpool(partial, src + r0 * cols, 1, (uint32_t)chunk, (uint32_t)cols,
                   1, (uint32_t)cols, (uint32_t)cols, 1);
    if (clear) {
      __bang_move(dst + r0, partial, chunk * sizeof(float));
    } else {
      for (int32_t i = 0; i < chunk; ++i) {
        dst[r0 + i] = fminf(dst[r0 + i], partial[i]);
      }
    }
  }
}
__mlu_func__ void __tl_mlu_reduce2da_min(float* dst, const float* src, int32_t rows, int32_t cols, int32_t clear) {
  if (((rows & (rows - 1)) != 0) || rows * cols > 8192 || rows < 2) {
    for (int32_t c = 0; c < cols; ++c) {
      float acc = src[c];
      for (int32_t r = 1; r < rows; ++r) {
        acc = fminf(acc, src[r * cols + c]);
      }
      dst[c] = clear ? acc : fminf(dst[c], acc);
    }
    return;
  }
  __nram__ float bufA[4096];
  __nram__ float bufB[2048];
  int32_t h = rows;
  __bang_minequal(bufA, src, src + h / 2 * cols, h / 2 * cols);
  h /= 2;
  const float* in = bufA;
  float* out = bufB;
  while (h > 1) {
    __bang_minequal(out, in, in + h / 2 * cols, h / 2 * cols);
    h /= 2;
    const float* t = in;
    in = out;
    out = (float*)t;
  }
  if (clear) {
    __bang_move(dst, in, cols * sizeof(float));
  } else {
    for (int32_t i = 0; i < cols; ++i) {
      dst[i] = fminf(dst[i], in[i]);
    }
  }
}

)";;
    }
    if (uses_reduce_bf16_) {
      // Contiguous bf16 row reduce. n is a positive multiple of 64. clear=0
      // merges in f32 then casts back so we reuse fmaxf/fminf without bf16
      // scalar math helpers that vary across BANG arches.
      os << R"(

__mlu_func__ void __tl_mlu_reduce_max_bf16(bfloat16_t* dst, const bfloat16_t* src, int32_t n, int32_t clear) {
  __nram__ bfloat16_t partial[64];
  __bang_maxpool(partial, src, 1, 1, (uint32_t)n, 1, (uint32_t)n, 1, 1);
  if (clear) {
    *dst = partial[0];
  } else {
    *dst = __float2bfloat16(fmaxf(__bfloat162float(*dst), __bfloat162float(partial[0])));
  }
}
__mlu_func__ void __tl_mlu_reduce_min_bf16(bfloat16_t* dst, const bfloat16_t* src, int32_t n, int32_t clear) {
  __nram__ bfloat16_t partial[64];
  __bang_minpool(partial, src, 1, 1, (uint32_t)n, 1, (uint32_t)n, 1, 1);
  if (clear) {
    *dst = partial[0];
  } else {
    *dst = __float2bfloat16(fminf(__bfloat162float(*dst), __bfloat162float(partial[0])));
  }
}
__mlu_func__ void __tl_mlu_reduce_sum_bf16(bfloat16_t* dst, const bfloat16_t* src, int32_t n, int32_t clear) {
  bfloat16_t partial = __bang_sum(src, (uint32_t)n);
  if (clear) {
    *dst = partial;
  } else {
    *dst = __float2bfloat16(__bfloat162float(*dst) + __bfloat162float(partial));
  }
}
// Opt-in 2D panel helpers (TL_MLU_REDUCE2D). cols is a positive multiple of 64.
__mlu_func__ void __tl_mlu_reduce2d_max_bf16(bfloat16_t* dst, const bfloat16_t* src, int32_t rows, int32_t cols, int32_t clear) {
  __nram__ bfloat16_t partial[256];
  for (int32_t r0 = 0; r0 < rows; r0 += 256) {
    int32_t chunk = rows - r0;
    if (chunk > 256) chunk = 256;
    __bang_maxpool(partial, src + r0 * cols, 1, (uint32_t)chunk, (uint32_t)cols,
                   1, (uint32_t)cols, (uint32_t)cols, 1);
    if (clear) {
      __bang_move(dst + r0, partial, chunk * sizeof(bfloat16_t));
    } else {
      for (int32_t i = 0; i < chunk; ++i) {
        dst[r0 + i] = __float2bfloat16(
            fmaxf(__bfloat162float(dst[r0 + i]), __bfloat162float(partial[i])));
      }
    }
  }
}
__mlu_func__ void __tl_mlu_reduce2d_min_bf16(bfloat16_t* dst, const bfloat16_t* src, int32_t rows, int32_t cols, int32_t clear) {
  __nram__ bfloat16_t partial[256];
  for (int32_t r0 = 0; r0 < rows; r0 += 256) {
    int32_t chunk = rows - r0;
    if (chunk > 256) chunk = 256;
    __bang_minpool(partial, src + r0 * cols, 1, (uint32_t)chunk, (uint32_t)cols,
                   1, (uint32_t)cols, (uint32_t)cols, 1);
    if (clear) {
      __bang_move(dst + r0, partial, chunk * sizeof(bfloat16_t));
    } else {
      for (int32_t i = 0; i < chunk; ++i) {
        dst[r0 + i] = __float2bfloat16(
            fminf(__bfloat162float(dst[r0 + i]), __bfloat162float(partial[i])));
      }
    }
  }
}
__mlu_func__ void __tl_mlu_reduce2d_sum_bf16(bfloat16_t* dst, const bfloat16_t* src, int32_t rows, int32_t cols, int32_t clear) {
  for (int32_t r = 0; r < rows; ++r) {
    bfloat16_t partial = __bang_sum(src + r * cols, (uint32_t)cols);
    if (clear) {
      dst[r] = partial;
    } else {
      dst[r] = __float2bfloat16(__bfloat162float(dst[r]) + __bfloat162float(partial));
    }
  }
}

)";;
    }
    if (uses_reduce_f16_) {
      os << R"(

__mlu_func__ void __tl_mlu_reduce_max_f16(half* dst, const half* src, int32_t n, int32_t clear) {
  __nram__ half partial[64];
  __bang_maxpool(partial, src, 1, 1, (uint32_t)n, 1, (uint32_t)n, 1, 1);
  if (clear) {
    *dst = partial[0];
  } else {
    *dst = __float2half(fmaxf(__half2float(*dst), __half2float(partial[0])));
  }
}
__mlu_func__ void __tl_mlu_reduce_min_f16(half* dst, const half* src, int32_t n, int32_t clear) {
  __nram__ half partial[64];
  __bang_minpool(partial, src, 1, 1, (uint32_t)n, 1, (uint32_t)n, 1, 1);
  if (clear) {
    *dst = partial[0];
  } else {
    *dst = __float2half(fminf(__half2float(*dst), __half2float(partial[0])));
  }
}
__mlu_func__ void __tl_mlu_reduce_sum_f16(half* dst, const half* src, int32_t n, int32_t clear) {
  half partial = __bang_sum(src, (uint32_t)n);
  if (clear) {
    *dst = partial;
  } else {
    *dst = __float2half(__half2float(*dst) + __half2float(partial));
  }
}
// Opt-in 2D panel helpers (TL_MLU_REDUCE2D). cols is a positive multiple of 64.
__mlu_func__ void __tl_mlu_reduce2d_max_f16(half* dst, const half* src, int32_t rows, int32_t cols, int32_t clear) {
  __nram__ half partial[256];
  for (int32_t r0 = 0; r0 < rows; r0 += 256) {
    int32_t chunk = rows - r0;
    if (chunk > 256) chunk = 256;
    __bang_maxpool(partial, src + r0 * cols, 1, (uint32_t)chunk, (uint32_t)cols,
                   1, (uint32_t)cols, (uint32_t)cols, 1);
    if (clear) {
      __bang_move(dst + r0, partial, chunk * sizeof(half));
    } else {
      for (int32_t i = 0; i < chunk; ++i) {
        dst[r0 + i] = __float2half(fmaxf(__half2float(dst[r0 + i]), __half2float(partial[i])));
      }
    }
  }
}
__mlu_func__ void __tl_mlu_reduce2d_min_f16(half* dst, const half* src, int32_t rows, int32_t cols, int32_t clear) {
  __nram__ half partial[256];
  for (int32_t r0 = 0; r0 < rows; r0 += 256) {
    int32_t chunk = rows - r0;
    if (chunk > 256) chunk = 256;
    __bang_minpool(partial, src + r0 * cols, 1, (uint32_t)chunk, (uint32_t)cols,
                   1, (uint32_t)cols, (uint32_t)cols, 1);
    if (clear) {
      __bang_move(dst + r0, partial, chunk * sizeof(half));
    } else {
      for (int32_t i = 0; i < chunk; ++i) {
        dst[r0 + i] = __float2half(fminf(__half2float(dst[r0 + i]), __half2float(partial[i])));
      }
    }
  }
}
__mlu_func__ void __tl_mlu_reduce2d_sum_f16(half* dst, const half* src, int32_t rows, int32_t cols, int32_t clear) {
  for (int32_t r = 0; r < rows; ++r) {
    half partial = __bang_sum(src + r * cols, (uint32_t)cols);
    if (clear) {
      dst[r] = partial;
    } else {
      dst[r] = __float2half(__half2float(dst[r]) + __half2float(partial));
    }
  }
}

)";;
    }
    if (uses_reduce_sum_) {
      if (uses_scratch_f32_) {
        os << R"(
__mlu_func__ void __tl_mlu_reduce2d_sum(float* dst, const float* src, int32_t rows, int32_t cols, int32_t clear) {
#if __BANG_ARCH__ == 592
  if ((rows & 63) == 0 && (cols & 63) == 0 && cols <= 128) {
    float* tmp = __tl_mlu_scratch_f32;
    __nram__ float partial[64];
    for (int32_t r0 = 0; r0 < rows; r0 += 64) {
      __bang_transpose(tmp, (float*)(src + r0 * cols), 64, cols);
      __tl_mlu_pool_sum(partial, tmp, 64, cols);
      if (clear) {
        __bang_move(dst + r0, partial, 64 * sizeof(float));
      } else {
        __bang_add(dst + r0, dst + r0, partial, 64);
      }
    }
    return;
  }
#endif
  for (int32_t r = 0; r < rows; ++r) {
    float partial = __bang_sum(src + r * cols, (uint32_t)cols);
    dst[r] = clear ? partial : (dst[r] + partial);
  }
}
)";
      }
      os << R"(
// Pairwise-halving sum tree over a whole [rows, cols] panel: log2(cols)
// __bang_reduce_sum calls replace one call per row. The scratch ping-pongs
// between the first two levels' sizes (rows*cols/2 and rows*cols/4 floats).
__mlu_func__ void __tl_mlu_reduce2d_tree_sum(float* dst, const float* src, int32_t rows, int32_t cols, int32_t clear) {
  if (((cols & (cols - 1)) != 0) || rows * cols > 8192 || cols < 2) {
    for (int32_t r = 0; r < rows; ++r) {
      float partial = __bang_sum(src + r * cols, (uint32_t)cols);
      dst[r] = clear ? partial : (dst[r] + partial);
    }
    return;
  }
  __nram__ float bufA[4096];
  __nram__ float bufB[2048];
  __bang_reduce_sum(bufA, src, (uint32_t)(rows * cols));
  int32_t width = cols / 2;
  const float* in = bufA;
  float* out = bufB;
  while (width > 1) {
    __bang_reduce_sum(out, in, (uint32_t)(rows * width));
    width /= 2;
    const float* t = in;
    in = out;
    out = (float*)t;
  }
  if (clear) {
    __bang_move(dst, in, rows * sizeof(float));
  } else {
    for (int32_t i = 0; i < rows; ++i) {
      dst[i] = dst[i] + in[i];
    }
  }
}
__mlu_func__ void __tl_mlu_reduce_sum(float* dst, const float* src, int32_t n, int32_t clear) {
  float partial = __bang_sum(src, (uint32_t)n);
  *dst = clear ? partial : (*dst + partial);
}
__mlu_func__ void __tl_mlu_reduce2da_sum(float* dst, const float* src, int32_t rows, int32_t cols, int32_t clear) {
#if __BANG_ARCH__ == 592
  if ((cols & 63) == 0 && cols <= 256) {
    __nram__ float partial[256];
    __tl_mlu_pool_sum(partial, src, cols, rows);
    if (clear) {
      __bang_move(dst, partial, cols * sizeof(float));
    } else {
      __bang_add(dst, dst, partial, cols);
    }
    return;
  }
#endif
  if (((rows & (rows - 1)) != 0) || rows * cols > 8192 || rows < 2) {
    for (int32_t c = 0; c < cols; ++c) {
      float acc = src[c];
      for (int32_t r = 1; r < rows; ++r) {
        acc = acc + src[r * cols + c];
      }
      dst[c] = clear ? acc : (dst[c] + acc);
    }
    return;
  }
  __nram__ float bufA[4096];
  __nram__ float bufB[2048];
  int32_t h = rows;
  __bang_add(bufA, src, src + h / 2 * cols, h / 2 * cols);
  h /= 2;
  const float* in = bufA;
  float* out = bufB;
  while (h > 1) {
    __bang_add(out, in, in + h / 2 * cols, h / 2 * cols);
    h /= 2;
    const float* t = in;
    in = out;
    out = (float*)t;
  }
  if (clear) {
    __bang_move(dst, in, cols * sizeof(float));
  } else {
    for (int32_t i = 0; i < cols; ++i) {
      dst[i] = dst[i] + in[i];
    }
  }
}
)";;
    }
    if (uses_bang_gemm_) {
    os << R"(

__mlu_func__ void __tl_mlu_bang_gemm(float* C, const float* A,
                                      const float* B, int32_t M, int32_t N,
                                      int32_t K, bool clear_accum) {
  constexpr int32_t kTile = 64;
  __nram__ float a_nram[64 * 64];
  __nram__ float b_kn[64 * 64];
  __nram__ float b_nk[64 * 64];
  __nram__ float b_filter[64 * 64];
  __nram__ float c_tile[64 * 64];
  // One N=64 panel; every task owns its whole M-row tile (M <= 64) and
  // streams its own B tiles: no MPU/SRAM staging (SRAM is unavailable
  // under the flat task launch).
  __nram__ float c_panel[64 * 64];
  __wram__ float b_wram[64 * 64];
  const int32_t rows = M;
  const int32_t row_begin = 0;
  for (int32_t n0 = 0; n0 < N; n0 += kTile) {
    if (clear_accum) {
      __bang_write_value(c_panel, rows * kTile, 0.0f);
    } else {
      for (int32_t row = 0; row < rows; ++row) {
        __memcpy(c_panel + row * kTile, C + (row_begin + row) * N + n0,
                 kTile * sizeof(float), GDRAM2NRAM);
      }
    }
    for (int32_t k0 = 0; k0 < K; k0 += kTile) {
      for (int32_t k = 0; k < kTile; ++k) {
        __memcpy(b_kn + k * kTile, B + (k0 + k) * N + n0,
                 kTile * sizeof(float), GDRAM2NRAM);
      }
      // B tile is [K, N]. __bang_matmul wants the filter as [N, K] in WRAM.
      __bang_transpose(b_nk, b_kn, kTile, kTile);
      __bang_reshape_filter(b_filter, b_nk, kTile, 1, 1, kTile);
      __memcpy(b_wram, b_filter, kTile * kTile * sizeof(float), NRAM2WRAM);
      for (int32_t row = 0; row < rows; ++row) {
        __memcpy(a_nram + row * kTile, A + (row_begin + row) * K + k0,
                 kTile * sizeof(float), GDRAM2NRAM);
      }
      __bang_matmul(c_tile, a_nram, b_wram, rows, kTile, kTile);
        __bang_add(c_panel, c_panel, c_tile, rows * kTile);
    }
    for (int32_t row = 0; row < rows; ++row) {
      __memcpy(C + (row_begin + row) * N + n0, c_panel + row * kTile,
               kTile * sizeof(float), NRAM2GDRAM);
    }
  }
}
)";
    }
    auto emit_lowp_gemm_lean = [&](const char *sfx, const char *type_name,
                                   const char *stream_fn, int maxnk,
                                   bool use_conv) {
      std::string conv_branch;
      if (use_conv) {
        conv_branch = R"(
#if __BANG_ARCH__ == 592
  // MLU590 1x1 conv.nram (~31 TF/core vs ~1.2 TF/core for __bang_matmul on
  // small-K tiles). Requires WRAM filter base offset < 32 KiB inside the
  // 512 KiB WRAM bank and 128B-aligned NRAM A/C pointers.
  if ((((unsigned long)b_wram) & 0x7FFFFul) < 32768ul &&
      (((unsigned long)(A + row_begin * K)) & 63ul) == 0ul &&
      (((unsigned long)(C + row_begin * N)) & 63ul) == 0ul &&
      (K & 63) == 0 && (N & 63) == 0) {
    __bang_reshape_filter(b_wram, B, N, 1, 1, K, NRAM2WRAM);
    __sync_move();
    __tl_mlu_conv_gen(C + row_begin * N, A + row_begin * K, b_wram, 1.0f,
                      K, rows, N, clear_accum ? 0 : 1, 0);
    __sync_compute();
    return;
  }
#endif
)";
      }
      std::string text = R"(

// LOWP_TYPE A and B, trans_b single-shot lean form: the staging panels
// (a_panel/b_nk) are never touched, so the lean helper only carries the
// caller-allocated WRAM filter.
__mlu_func__ void __tl_mlu_nram_gemm_LOWP_SFX_impl_lean(float* C, const LOWP_TYPE* A,
                                                    const LOWP_TYPE* B, int32_t M,
                                                    int32_t N, int32_t K,
                                                    bool clear_accum, bool trans_b,
                                                    int32_t row_begin, int32_t rows,
                                                    __wram__ LOWP_TYPE* b_wram) {
  (void)M; (void)trans_b;
  if (__is_mpu()) {
    return;
  }
LOWP_CONV_FASTPATH  if (clear_accum) {
#if __BANG_ARCH__ == 592
    // Zero then accumulate: the stream-muladd instruction is ~4x the
    // per-FLOP rate of plain __bang_matmul on mtp_592, so even a clear
    // gemm runs through it (C is pre-zeroed, so the add is a no-op).
    __bang_write_value(C + row_begin * N, rows * N, 0.0f);
    __bang_reshape_filter(b_wram, B, N, 1, 1, K, NRAM2WRAM);
    __sync_move();
    LOWP_STREAM(
        C + row_begin * N, A + row_begin * K, b_wram, 1.0f,
        C + row_begin * N, rows, K, N);
#else
    __bang_reshape_filter(b_wram, B, N, 1, 1, K, NRAM2WRAM);
    __sync_move();
    __bang_matmul(C + row_begin * N, A + row_begin * K, b_wram, rows, K, N);
#endif
  } else {
    __bang_reshape_filter(b_wram, B, N, 1, 1, K, NRAM2WRAM);
    __sync_move();
#if __BANG_ARCH__ == 592
    // Fused accumulate: C += A@B in one matmul post-op, so no c_part
    // scratch (32 KB NRAM) and no separate 8192-wide add.
    LOWP_STREAM(
        C + row_begin * N, A + row_begin * K, b_wram, 1.0f,
        C + row_begin * N, rows, K, N);
#else
    __nram__ float c_part[8192];
    __bang_matmul(c_part, A + row_begin * K, b_wram, rows, K, N);
    __bang_add(C + row_begin * N, C + row_begin * N, c_part, rows * N);
#endif
  }
}
__mlu_func__ void __tl_mlu_nram_gemm_LOWP_SFX_task_lean(
    float* C, const LOWP_TYPE* A, const LOWP_TYPE* B, __wram__ LOWP_TYPE* b_wram,
    int32_t M, int32_t N, int32_t K, bool clear_accum, bool trans_b,
    int32_t row_begin) {
  __tl_mlu_nram_gemm_LOWP_SFX_impl_lean(C, A, B, M, N, K, clear_accum, trans_b,
                                    row_begin, M, b_wram);
}
)";
      text = ExpandStr(text, "LOWP_CONV_FASTPATH", conv_branch.c_str());
      text = ExpandStr(text, "LOWP_SFX", sfx);
      text = ExpandStr(text, "LOWP_TYPE", type_name);
      text = ExpandStr(text, "LOWP_STREAM", stream_fn);
      os << ExpandTag(text, "NKGEMM", maxnk);
      if (use_conv) {
        os << R"(
// Fused BF16 GEMM + scalar scale + scalar bias: C = (A @ B^T) * scale + bias.
__mlu_func__ void __tl_mlu_nram_gemm_bf16_task_lean_sb(
    float* C, const bfloat16_t* A, const bfloat16_t* B,
    __wram__ bfloat16_t* b_wram, int32_t M, int32_t N, int32_t K,
    bool clear_accum, bool trans_b, int32_t row_begin,
    float scale, float bias) {
  if (__is_mpu()) {
    return;
  }
#if __BANG_ARCH__ == 592
  if (clear_accum &&
      (((unsigned long)b_wram) & 0x7FFFFul) < 32768ul &&
      (((unsigned long)(A + row_begin * K)) & 63ul) == 0ul &&
      (((unsigned long)(C + row_begin * N)) & 63ul) == 0ul &&
      (K & 63) == 0 && (N & 63) == 0) {
    __bang_reshape_filter(b_wram, B, N, 1, 1, K, NRAM2WRAM);
    __sync_move();
    if (bias != 0.0f) {
      __tl_mlu_conv_gen_b(C + row_begin * N, A + row_begin * K, b_wram,
                          scale, bias, K, M, N, 0);
    } else {
      __tl_mlu_conv_gen(C + row_begin * N, A + row_begin * K, b_wram,
                        scale, K, M, N, 0, 0);
    }
    __sync_compute();
    return;
  }
#endif
  __tl_mlu_nram_gemm_bf16_impl_lean(C, A, B, M, N, K, clear_accum, trans_b,
                                    row_begin, M, b_wram);
  if (scale != 1.0f) {
    __bang_mul_scalar(C + row_begin * N, C + row_begin * N, scale, M * N);
  }
  if (bias != 0.0f) {
    __bang_add_scalar(C + row_begin * N, C + row_begin * N, bias, M * N);
  }
}

// Mixed f32 A x bf16 B^T -> f32 C via MLU590 conv.nram .cvt.src.rn.f32()
// (eliminates separate float->bf16 cast pass and NRAM bf16 staging buffer).
__mlu_func__ void __tl_mlu_nram_gemm_f32bf16_task_lean(
    float* C, const float* A, const bfloat16_t* B,
    __wram__ bfloat16_t* b_wram, int32_t M, int32_t N, int32_t K,
    bool clear_accum, bool trans_b, int32_t row_begin) {
  (void)trans_b;
  if (__is_mpu()) {
    return;
  }
#if __BANG_ARCH__ == 592
  if ((((unsigned long)b_wram) & 0x7FFFFul) < 32768ul &&
      (((unsigned long)(A + row_begin * K)) & 63ul) == 0ul &&
      (((unsigned long)(C + row_begin * N)) & 63ul) == 0ul &&
      (K & 63) == 0 && (N & 63) == 0) {
    __bang_reshape_filter(b_wram, B, N, 1, 1, K, NRAM2WRAM);
    __sync_move();
    __tl_mlu_conv_gen(C + row_begin * N, (const void*)(A + row_begin * K),
                      b_wram, 1.0f, K, M, N, clear_accum ? 0 : 1, 1);
    __sync_compute();
    return;
  }
#endif
  __bang_reshape_filter(b_wram, B, N, 1, 1, K, NRAM2WRAM);
  __sync_move();
  __nram__ bfloat16_t a_bf[4096];
  int32_t chunk_rows = 4096 / K;
  if (chunk_rows < 1) chunk_rows = 1;
  for (int32_t r = 0; r < M; r += chunk_rows) {
    int32_t cur = M - r;
    if (cur > chunk_rows) cur = chunk_rows;
    __bang_float2bfloat16(a_bf, A + (row_begin + r) * K, cur * K);
    if (clear_accum) {
      __bang_write_value(C + (row_begin + r) * N, cur * N, 0.0f);
    }
#if __BANG_ARCH__ == 592
    __mlvm_stream_matmul_muladd_scal_part_f32_bf16_bf16_f32(
        C + (row_begin + r) * N, a_bf, b_wram, 1.0f,
        C + (row_begin + r) * N, cur, K, N);
#else
    __bang_matmul(C + (row_begin + r) * N, a_bf, b_wram, cur, K, N);
#endif
  }
}
)";
      }
    };
    auto emit_lowp_gemm_full = [&](const char *sfx, const char *type_name,
                                   int maxnk) {
      std::string text = R"(

// LOWP_TYPE A and B. __bang_matmul writes float and does not accumulate, so a
// non-clear product lands in c_part and is added into the float C tile.
__mlu_func__ void __tl_mlu_nram_gemm_LOWP_SFX_impl(float* C, const LOWP_TYPE* A,
                                               const LOWP_TYPE* B, int32_t M,
                                               int32_t N, int32_t K,
                                               bool clear_accum, bool trans_b,
                                               int32_t row_begin, int32_t rows,
                                               __wram__ LOWP_TYPE* b_wram,
                                               __nram__ LOWP_TYPE* a_panel,
                                               __nram__ LOWP_TYPE* b_nk,
                                               float* c_part) {
  constexpr int32_t kTile = 64;
  // Full-size A/C fragments keep the legacy per-IPU panel base (the
  // default); kernels that realize the quarter-size per-IPU allocation
  // pass row_begin = 0 explicitly.
  if (__is_mpu()) {
    return;
  }
  if ((int64_t)N * K <= NKGEMM &&
      (int64_t)K * (int64_t)sizeof(LOWP_TYPE) <= 8192 &&
      (int64_t)N * (int64_t)sizeof(float) <= 32768 &&
      (clear_accum || rows * N <= 8192)) {
    // Single shot: one matmul covers the whole tile and every operand is
    // dense, so no per-row packing is needed. QK (trans_b) already stores B
    // as [N, K]; its filter reshapes straight into WRAM.
    if (clear_accum) {
      __bang_write_value(C + row_begin * N, rows * N, 0.0f);
    }
    if (trans_b) {
      __bang_reshape_filter(b_wram, B, N, 1, 1, K, NRAM2WRAM);
    } else {
      // Do NOT stage B through an NRAM2NRAM __memcpy first: that direction
      // is pathologically slow on mtp_592. a_panel and B are disjoint, so
      // transpose straight from B into the panel scratch.
      __bang_transpose(a_panel, B, K, N);
      // BANG C Developer Guide §3.20.6/§3.20.7: __bang_transpose is on Compute
      // while __bang_reshape_filter(..., NRAM2WRAM) is on Move. Wait for both
      // Move and Compute producers without draining IO.
      __sync_io_move_compute(false, true, true, false, true, true);
      __bang_reshape_filter(b_wram, a_panel, N, 1, 1, K, NRAM2WRAM);
    }
    __sync_move();
    if (clear_accum) {
      __bang_matmul(C + row_begin * N, A + row_begin * K, b_wram, rows, K, N);
    } else {
      __bang_matmul(c_part, A + row_begin * K, b_wram, rows, K, N);
      __bang_add(C + row_begin * N, C + row_begin * N, c_part, rows * N);
    }
    return;
  }
  for (int32_t n0 = 0; n0 < N; n0 += kTile) {
    for (int32_t k0 = 0; k0 < K; k0 += kTile) {
      if (clear_accum && k0 == 0) {
        for (int32_t row = 0; row < rows; ++row) {
          __bang_write_value(C + (row_begin + row) * N + n0, kTile, 0.0f);
        }
      }
      if (trans_b) {
        for (int32_t column = 0; column < kTile; ++column) {
          __memcpy(b_nk + column * kTile, B + (n0 + column) * K + k0,
                   kTile * sizeof(LOWP_TYPE), NRAM2NRAM);
        }
      } else {
        for (int32_t k = 0; k < kTile; ++k) {
          __memcpy(a_panel + k * kTile, B + (k0 + k) * N + n0,
                   kTile * sizeof(LOWP_TYPE), NRAM2NRAM);
        }
        __bang_transpose(b_nk, a_panel, kTile, kTile);
        __sync_io_move_compute(false, true, true, false, true, true);
      }
      __bang_reshape_filter(a_panel, b_nk, kTile, 1, 1, kTile);
      __memcpy(b_wram, a_panel, kTile * kTile * sizeof(LOWP_TYPE), NRAM2WRAM);
      for (int32_t row = 0; row < rows; ++row) {
        __memcpy(a_panel + row * kTile, A + (row_begin + row) * K + k0,
                 kTile * sizeof(LOWP_TYPE), NRAM2NRAM);
      }
      __bang_matmul(c_part, a_panel, b_wram, rows, kTile, kTile);
      for (int32_t row = 0; row < rows; ++row) {
        float* sum = C + (row_begin + row) * N + n0;
        __bang_add(sum, sum, c_part + row * kTile, kTile);
      }
    }
  }
}
__mlu_func__ void __tl_mlu_nram_gemm_LOWP_SFX_task(
    float* C, const LOWP_TYPE* A, const LOWP_TYPE* B, __wram__ LOWP_TYPE* b_wram,
    __nram__ LOWP_TYPE* a_panel, __nram__ LOWP_TYPE* b_nk, float* c_part,
    int32_t M, int32_t N, int32_t K, bool clear_accum, bool trans_b,
    int32_t row_begin) {
  __tl_mlu_nram_gemm_LOWP_SFX_impl(C, A, B, M, N, K, clear_accum, trans_b, row_begin,
                               M, b_wram, a_panel, b_nk, c_part);
}
)";
      text = ExpandStr(text, "LOWP_SFX", sfx);
      text = ExpandStr(text, "LOWP_TYPE", type_name);
      os << ExpandTag(text, "NKGEMM", maxnk);
    };
    if (uses_nram_gemm_bf16_lean_) {
      emit_lowp_gemm_lean("bf16", "bfloat16_t",
                          "__mlvm_stream_matmul_muladd_scal_part_f32_bf16_bf16_f32",
                          nram_gemm_bf16_maxnk_, /*use_conv=*/true);
    }
    if (uses_nram_gemm_bf16_full_) {
      emit_lowp_gemm_full("bf16", "bfloat16_t", nram_gemm_bf16_maxnk_);
    }
    if (uses_nram_gemm_f16_lean_) {
      emit_lowp_gemm_lean("f16", "half",
                          "__mlvm_stream_matmul_muladd_scal_part_f32_f16_f16_f32",
                          nram_gemm_f16_maxnk_, /*use_conv=*/false);
    }
    if (uses_nram_gemm_f16_full_) {
      emit_lowp_gemm_full("f16", "half", nram_gemm_f16_maxnk_);
    }
    if (uses_nram_gemm_lean_ || uses_nram_gemm_full_) {
      std::string text = R"(

// Per-IPU f32 NRAM GEMM (64x64 tiled path). b_nk holds the filter, then the
// matmul output after that filter has been copied to WRAM. a_panel holds A,
// and also the [K, N] pack when B is not already [N, K].
__mlu_func__ void __tl_mlu_nram_gemm_impl(float* C, const float* A, const float* B,
                                          int32_t M, int32_t N, int32_t K,
                                          bool clear_accum, bool trans_b,
                                          int32_t row_begin, int32_t rows,
                                          __wram__ float* b_wram,
                                          __nram__ float* a_panel,
                                          __nram__ float* b_nk) {
  (void)M;
  constexpr int32_t kTile = 64;
  if (__is_mpu()) {
    return;
  }
  for (int32_t n0 = 0; n0 < N; n0 += kTile) {
    for (int32_t k0 = 0; k0 < K; k0 += kTile) {
      if (clear_accum && k0 == 0) {
        for (int32_t row = 0; row < rows; ++row) {
          __bang_write_value(C + (row_begin + row) * N + n0, kTile, 0.0f);
        }
      }
      if (trans_b) {
        for (int32_t column = 0; column < kTile; ++column) {
          __memcpy(b_nk + column * kTile, B + (n0 + column) * K + k0,
                   kTile * sizeof(float), NRAM2NRAM);
        }
      } else {
        for (int32_t k = 0; k < kTile; ++k) {
          __memcpy(a_panel + k * kTile, B + (k0 + k) * N + n0,
                   kTile * sizeof(float), NRAM2NRAM);
        }
        __bang_transpose(b_nk, a_panel, kTile, kTile);
        __sync_io_move_compute(false, true, true, false, true, true);
      }
      // Same filter layout as the global GEMM path, which matches
      // __bang_matmul. The filter has moved to WRAM, so b_nk is free to
      // receive the matmul result.
      __bang_reshape_filter(a_panel, b_nk, kTile, 1, 1, kTile);
      __memcpy(b_wram, a_panel, kTile * kTile * sizeof(float), NRAM2WRAM);
      for (int32_t row = 0; row < rows; ++row) {
        __memcpy(a_panel + row * kTile, A + (row_begin + row) * K + k0,
                 kTile * sizeof(float), NRAM2NRAM);
      }
      __bang_matmul(b_nk, a_panel, b_wram, rows, kTile, kTile);
      for (int32_t row = 0; row < rows; ++row) {
        float* sum = C + (row_begin + row) * N + n0;
        __bang_add(sum, sum, b_nk + row * kTile, kTile);
      }
    }
  }
}
)";
      if (uses_nram_gemm_lean_) {
        text += R"(
__mlu_func__ void __tl_mlu_nram_gemm_task_lean(float* C, const float* A,
                                               const float* B, __wram__ float* b_wram,
                                               int32_t M, int32_t N, int32_t K,
                                               bool clear_accum, bool trans_b,
                                               int32_t row_begin) {
  __nram__ float a_panel[4096];
  __nram__ float b_nk[4096];
  __tl_mlu_nram_gemm_impl(C, A, B, M, N, K, clear_accum, trans_b, row_begin, M,
                          b_wram, a_panel, b_nk);
}
)";
      }
      if (uses_nram_gemm_full_) {
        text += R"(
__mlu_func__ void __tl_mlu_nram_gemm_task(float* C, const float* A,
                                          const float* B, __wram__ float* b_wram,
                                          __nram__ float* a_panel, __nram__ float* b_nk,
                                          float* c_part, int32_t M, int32_t N,
                                          int32_t K, bool clear_accum, bool trans_b,
                                          int32_t row_begin) {
  (void)c_part;
  __tl_mlu_nram_gemm_impl(C, A, B, M, N, K, clear_accum, trans_b, row_begin, M,
                          b_wram, a_panel, b_nk);
}
)";
      }
      os << ExpandTag(text, "NKGEMM", nram_gemm_maxnk_);
    }
    if (uses_device_assert_) {
      os << R"(
#include <assert.h>
__mlu_func__ void __tl_mlu_device_assert(int32_t cond) {
  assert(cond != 0);
}
__mlu_func__ void __tl_mlu_device_assert_with_msg(int32_t cond, const char* msg) {
  if (!cond) {
    __bang_printf("[MLU device_assert failed] taskId=%d: %s\n", (int)taskId, msg);
    assert(0);
  }
}
)";
    }
    if (uses_print_) {
      os << R"(
__mlu_func__ void __tl_mlu_print_msg(int32_t tid, const char* msg) {
  if (tid < 0 || (int32_t)taskId == tid) {
    __bang_printf("[task %d] %s\n", (int)taskId, msg);
  }
}
__mlu_func__ void __tl_mlu_print_f32(int32_t tid, const char* msg, float val) {
  if (tid < 0 || (int32_t)taskId == tid) {
    __bang_printf("[task %d] %s = %f\n", (int)taskId, msg, val);
  }
}
__mlu_func__ void __tl_mlu_print_i32(int32_t tid, const char* msg, int32_t val) {
  if (tid < 0 || (int32_t)taskId == tid) {
    __bang_printf("[task %d] %s = %d\n", (int)taskId, msg, (int)val);
  }
}
__mlu_func__ void __tl_mlu_print_i64(int32_t tid, const char* msg, int64_t val) {
  if (tid < 0 || (int32_t)taskId == tid) {
    __bang_printf("[task %d] %s = %lld\n", (int)taskId, msg, (long long)val);
  }
}
__mlu_func__ void __tl_mlu_print_buf_f32(
    int32_t tid, const char* msg, const float* ptr, int32_t n, int32_t max_elems) {
  if (tid < 0 || (int32_t)taskId == tid) {
    int32_t limit = (max_elems > 0 && max_elems < n) ? max_elems : n;
    for (int32_t i = 0; i < limit; ++i) {
      __bang_printf("[task %d] %s[%d] = %f\n", (int)taskId, msg, (int)i, ptr[i]);
    }
  }
}
__mlu_func__ void __tl_mlu_print_buf_bf16(
    int32_t tid, const char* msg, const bfloat16_t* ptr, int32_t n, int32_t max_elems) {
  if (tid < 0 || (int32_t)taskId == tid) {
    int32_t limit = (max_elems > 0 && max_elems < n) ? max_elems : n;
    for (int32_t i = 0; i < limit; ++i) {
      __bang_printf("[task %d] %s[%d] = %f\n", (int)taskId, msg, (int)i, __bfloat162float(ptr[i]));
    }
  }
}
__mlu_func__ void __tl_mlu_print_buf_f16(
    int32_t tid, const char* msg, const half* ptr, int32_t n, int32_t max_elems) {
  if (tid < 0 || (int32_t)taskId == tid) {
    int32_t limit = (max_elems > 0 && max_elems < n) ? max_elems : n;
    for (int32_t i = 0; i < limit; ++i) {
      __bang_printf("[task %d] %s[%d] = %f\n", (int)taskId, msg, (int)i, __half2float(ptr[i]));
    }
  }
}
__mlu_func__ void __tl_mlu_print_buf_i32(
    int32_t tid, const char* msg, const int32_t* ptr, int32_t n, int32_t max_elems) {
  if (tid < 0 || (int32_t)taskId == tid) {
    int32_t limit = (max_elems > 0 && max_elems < n) ? max_elems : n;
    for (int32_t i = 0; i < limit; ++i) {
      __bang_printf("[task %d] %s[%d] = %d\n", (int)taskId, msg, (int)i, (int)ptr[i]);
    }
  }
}
)";
    }
  }

 private:
  static std::string ExpandStr(std::string text, const std::string &tag,
                               const std::string &replacement) {
    size_t pos = 0;
    while ((pos = text.find(tag, pos)) != std::string::npos) {
      text.replace(pos, tag.size(), replacement);
      pos += replacement.size();
    }
    return text;
  }

  static std::string ExpandTag(std::string text, const std::string &tag,
                               int value) {
    return ExpandStr(std::move(text), tag, std::to_string(value));
  }

  static bool PointerElementIsBf16(const tvm::PrimExpr &expr) {
    const auto *call = expr.as<tirx::CallNode>();
    if (call == nullptr || call->args.empty()) {
      return false;
    }
    const auto *load = call->args[0].as<tirx::BufferLoadNode>();
    return load != nullptr && load->buffer->dtype.is_bfloat16();
  }

  static bool PointerElementIsFp16(const tvm::PrimExpr &expr) {
    const auto *call = expr.as<tirx::CallNode>();
    if (call == nullptr || call->args.empty()) {
      return false;
    }
    const auto *load = call->args[0].as<tirx::BufferLoadNode>();
    return load != nullptr && load->buffer->dtype.is_float16();
  }

  bool uses_bang_gemm_{false};
  bool uses_nram_gemm_lean_{false};
  bool uses_nram_gemm_full_{false};
  bool uses_nram_gemm_bf16_lean_{false};
  bool uses_nram_gemm_bf16_full_{false};
  bool uses_nram_gemm_f16_lean_{false};
  bool uses_nram_gemm_f16_full_{false};
  bool uses_transpose_{false};
  // Largest N*K over the nram-gemm call sites; sizes the helper's staging
  // arrays so the single-shot path can cover every call in this kernel.
  mutable int nram_gemm_maxnk_{4096};
  mutable int nram_gemm_bf16_maxnk_{4096};
  mutable int nram_gemm_f16_maxnk_{4096};
  bool uses_mlu_h_{false};
  bool uses_scratch_f32_{false};
  bool uses_elementwise_{false};
  bool uses_reduce_max_{false};
  bool uses_reduce_min_{false};
  bool uses_reduce_bf16_{false};
  bool uses_reduce_f16_{false};
  bool uses_reduce_sum_{false};
  bool uses_print_{false};
  bool uses_device_assert_{false};
  bool cluster_program_{false};
  std::unordered_map<const tirx::VarNode *, int64_t> unroll_factor_;
};

namespace {

ffi::Module BuildTileLangMLU(IRModule mod, Target target, bool compile_device) {
  CodeGenBANG cg;
  cg.Init(/*output_ssa=*/false);

  ffi::Array<ffi::String> names;
  for (auto kv : mod->functions) {
    ICHECK(kv.second->IsInstance<PrimFuncNode>())
        << "CodeGenBANG: can only take PrimFunc";
    auto gvar = Downcast<GlobalVar>(kv.first);
    auto func = Downcast<PrimFunc>(kv.second);
    // All MLU launches use flat per-IPU task grids (blockIdx.x == taskIdX),
    // matching MLUModuleCreate's kBlock / kUnion1Flat / kUnion1Cluster modes.
    cg.SetClusterProgram(false);
    auto calling_conv = func->GetAttr<Integer>(tvm::attr::kCallingConv);
    ICHECK(calling_conv == CallingConv::kDeviceKernelLaunch)
        << "CodeGenBANG: " << gvar << " is not a device kernel";
    cg.AddFunction(gvar, func);
    if (auto symbol = func->GetAttr<ffi::String>(tvm::attr::kGlobalSymbol)) {
      names.push_back(symbol.value());
    }
  }
  std::string target_arch = "mtp_592";
  if (target.defined()) {
    if (auto mcpu = target->GetAttr<ffi::String>("mcpu");
        mcpu.has_value() && !mcpu.value().empty()) {
      target_arch = std::string(mcpu.value());
    } else if (auto arch = target->GetAttr<ffi::String>("arch");
               arch.has_value() && !arch.value().empty()) {
      target_arch = std::string(arch.value());
    }
  }
  std::string code = "// tilelang-mlu-arch: " + target_arch + "\n" + cg.Finish();
  if (compile_device) {
    // MLUModuleCreate runs cncc + objcopy + link directly; avoid a redundant
    // throwaway cncc -c invocation via tilelang_callback_mlu_compile.
    return runtime::MLUModuleCreate(mod, code);
  }
  return CSourceModuleCreate(code, "mlu", names);
}

} // namespace

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef()
      .def("target.build.tilelang_mlu",
           [](IRModule mod, Target target) {
             return BuildTileLangMLU(mod, target, true);
           })
      .def("target.build.tilelang_mlu_without_compile",
           [](IRModule mod, Target target) {
             return BuildTileLangMLU(mod, target, false);
           });
}

} // namespace codegen
} // namespace tvm
