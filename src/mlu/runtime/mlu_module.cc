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
 * \file tl/mlu/runtime/mlu_module.cc
 * \brief Load a BANG kernel and launch it with cnrtFuncTypeBlock.
 *
 * cnrtInvokeKernel takes a host function pointer, not a loose object file.
 * The source is wrapped in extern "C", linked to a shared library with cncc,
 * and the symbol is loaded with dlsym. libcnrt is opened at launch time, so
 * this file does not include cnrt.h and a build without CNToolkit still links.
 *
 * Scalar kernels use cnrtFuncTypeBlock and dim equal to the TileLang grid.
 * A cluster kernel (BANG GEMM) uses cnrtFuncTypeUnion1. Its TileLang grid
 * counts logical clusters; dim.x is that count times 4, one task per IPU.
 * taskId is not a TileLang index. Codegen recovers the cluster index as
 * taskIdX / 4.
 */

#include <dlfcn.h>

#include <tvm/ffi/extra/module.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/module.h>
#include <tvm/ir/op.h>
#include <tvm/runtime/device_api.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/stmt_functor.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "runtime/metadata.h"
#include "runtime/pack_args.h"
#include "runtime/thread_storage_scope.h"
#include "support/bytes_io.h"

namespace tvm {
namespace support {

template <>
struct Serializer<Integer> {
  static constexpr bool enabled = true;

  static void Write(Stream* strm, const Integer& data) {
    Serializer<int64_t>::Write(strm, data.IntValue());
  }

  static bool Read(Stream* strm, Integer* data) {
    int64_t value = 0;
    if (!Serializer<int64_t>::Read(strm, &value)) {
      return false;
    }
    *data = Integer(static_cast<int>(value));
    return true;
  }
};

}  // namespace support
}  // namespace tvm

namespace {

struct CnrtDim3 {
  unsigned int x;
  unsigned int y;
  unsigned int z;
};

struct CnrtApi {
  void *library{nullptr};
  int (*set_device)(int){nullptr};
  int (*get_device)(int *){nullptr};
  int (*queue_create)(void **){nullptr};
  int (*queue_destroy)(void *){nullptr};
  int (*queue_sync)(void *){nullptr};
  int (*malloc)(void **, size_t){nullptr};
  int (*free)(void *){nullptr};
  int (*memcpy)(void *, void *, size_t, int){nullptr};
  int (*invoke)(const void *, CnrtDim3, int, void **, size_t, void *){nullptr};
  int (*notifier_create)(void **){nullptr};
  int (*notifier_destroy)(void *){nullptr};
  int (*place_notifier)(void *, void *){nullptr};
  int (*queue_wait_notifier)(void *, void *, unsigned){nullptr};
};

// cnrtFuncTypeBlock. One cluster's tasks; dim.x is the task count.
constexpr int kFuncTypeBlock = 1;
constexpr int kFuncTypeUnion1 = 4;
constexpr int kMemcpyHostToDev = 0;
constexpr int kMemcpyDevToHost = 2;

bool LoadCnrt(CnrtApi *api, std::string *error) {
  const char *neuware = std::getenv("NEUWARE_HOME");
  std::string home = neuware && neuware[0] ? neuware : "/usr/local/neuware";
  std::string library = home + "/lib64/libcnrt.so";
  api->library = dlopen(library.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (api->library == nullptr) {
    *error = dlerror();
    return false;
  }
  auto symbol = [&](const char *name) -> void * {
    return dlsym(api->library, name);
  };
  api->set_device = reinterpret_cast<int (*)(int)>(symbol("cnrtSetDevice"));
  api->get_device = reinterpret_cast<int (*)(int *)>(symbol("cnrtGetDevice"));
  api->queue_create = reinterpret_cast<int (*)(void **)>(symbol("cnrtQueueCreate"));
  api->queue_destroy = reinterpret_cast<int (*)(void *)>(symbol("cnrtQueueDestroy"));
  api->queue_sync = reinterpret_cast<int (*)(void *)>(symbol("cnrtQueueSync"));
  api->malloc = reinterpret_cast<int (*)(void **, size_t)>(symbol("cnrtMalloc"));
  api->free = reinterpret_cast<int (*)(void *)>(symbol("cnrtFree"));
  api->memcpy = reinterpret_cast<int (*)(void *, void *, size_t, int)>(symbol("cnrtMemcpy"));
  api->invoke = reinterpret_cast<int (*)(const void *, CnrtDim3, int, void **, size_t, void *)>(
      symbol("cnrtInvokeKernel"));
  api->notifier_create = reinterpret_cast<int (*)(void **)>(symbol("cnrtNotifierCreate"));
  api->notifier_destroy = reinterpret_cast<int (*)(void *)>(symbol("cnrtNotifierDestroy"));
  api->place_notifier = reinterpret_cast<int (*)(void *, void *)>(symbol("cnrtPlaceNotifier"));
  api->queue_wait_notifier = reinterpret_cast<int (*)(void *, void *, unsigned)>(
      symbol("cnrtQueueWaitNotifier"));
  if (!api->set_device || !api->queue_create || !api->queue_destroy || !api->queue_sync ||
      !api->malloc || !api->free || !api->memcpy || !api->invoke) {
    *error = "libcnrt is missing a launch symbol";
    return false;
  }
  return true;
}

// Validate a BANG architecture name such as "mtp_592" or "mtp_617" before
// passing it to cncc via std::system().
bool IsValidMLUArch(const std::string &arch) {
  if (arch.size() <= 4 || arch.size() > 12 || arch.compare(0, 4, "mtp_") != 0) {
    return false;
  }
  for (size_t i = 4; i < arch.size(); ++i) {
    if (arch[i] < '0' || arch[i] > '9') {
      return false;
    }
  }
  return true;
}

// Resolve the target BANG arch from an embedded source header comment
// (`// tilelang-mlu-arch: mtp_617`), then `TL_MLU_ARCH`, falling back to
// `mtp_592` for backward compatibility with existing callers/caches.
std::string ResolveMLUArch(const std::string &source_in) {
  static constexpr const char *kTag = "// tilelang-mlu-arch:";
  std::istringstream in(source_in);
  std::string line;
  for (int scanned = 0; scanned < 16 && std::getline(in, line); ++scanned) {
    size_t first = line.find_first_not_of(" \t");
    if (first == std::string::npos) {
      continue;
    }
    if (line.compare(first, 21, kTag) == 0) {
      size_t val_start = line.find_first_not_of(" \t", first + 21);
      if (val_start != std::string::npos) {
        size_t val_end = line.find_first_of(" \t\r\n", val_start);
        std::string candidate = (val_end == std::string::npos)
                                    ? line.substr(val_start)
                                    : line.substr(val_start, val_end - val_start);
        if (IsValidMLUArch(candidate)) {
          return candidate;
        }
      }
      break;
    }
  }
  if (const char *env_arch = std::getenv("TL_MLU_ARCH"); env_arch && env_arch[0]) {
    std::string candidate(env_arch);
    if (IsValidMLUArch(candidate)) {
      return candidate;
    }
  }
  return "mtp_592";
}

// The official MLU-OPS kernels declare their SRAM pools at file scope.
// A function-scoped __mlu_shared__ array compiles but its address window is
// not mapped at launch (MEMORY_ILLEGAL on any access), so hoist the
// declarations next to the includes before handing the source to cncc.
bool CompileShared(const std::string &source_in, const std::string &directory, std::string *error,
                   bool build_cnbin = false) {
  const char *neuware = std::getenv("NEUWARE_HOME");
  std::string home = neuware && neuware[0] ? neuware : "/usr/local/neuware";
  const std::string arch = ResolveMLUArch(source_in);
  // hoist function-scoped __mlu_shared__ declarations to file scope
  std::vector<std::string> decls;
  std::vector<std::string> keep;
  bool inserted_include = false;
  {
    std::istringstream in(source_in);
    std::string line;
    while (std::getline(in, line)) {
      size_t first = line.find_first_not_of(" \t");
      if (first != std::string::npos &&
          line.compare(first, 14, "__mlu_shared__") == 0) {
        decls.push_back(line);
      } else {
        keep.push_back(line);
      }
    }
  }
  std::ostringstream source_os;
  if (!decls.empty()) {
    for (const auto &line : keep) {
      source_os << line << "\n";
      if (!inserted_include && line.rfind("#include", 0) == 0) {
        for (const auto &d : decls) {
          source_os << d << "\n";
        }
        inserted_include = true;
      }
    }
    if (!inserted_include) {
      for (const auto &d : decls) {
        source_os << d << "\n";
      }
    }
  } else {
    source_os << source_in;
  }
  std::string source = source_os.str();
  std::string path = directory + "/kernel.mlu";
  {
    std::ofstream file(path);
    if (!file) {
      *error = "cannot write " + path;
      return false;
    }
    // Wrap in extern "C" so the kernel symbol matches dlsym(library, symbol).
    file << "extern \"C\" {\n" << source << "\n}\n";
  }
  // cncc's module ctor registers the fatbin (with the SRAM metadata) and
  // stores the handle in __bang_mlubin_handle; that symbol is local in the
  // object, so globalize it before linking -- the runtime dlsym's it to
  // pass the registered handle (not the stub) to cnrtInvokeKernel.
  std::ostringstream command;
  command << home << "/bin/cncc -c -fPIC -O3 -std=c++11 --bang-mlu-arch=" << arch
          << " -Xbang-cnas -fno-srefine -I" << home << "/include " << path
          << " -o " << directory << "/kernel.o >" << directory
          << "/cncc.log 2>&1";
  if (std::system(command.str().c_str()) != 0) {
    std::ifstream log(directory + "/cncc.log");
    std::ostringstream text;
    text << log.rdbuf();
    *error = "cncc -c failed\n" + text.str();
    return false;
  }
  std::ostringstream objcopy;
  objcopy << "objcopy --globalize-symbol=__bang_mlubin_handle " << directory
          << "/kernel.o >" << directory << "/objcopy.log 2>&1";
  if (std::system(objcopy.str().c_str()) != 0) {
    *error = "objcopy globalize failed";
    return false;
  }
  std::ostringstream link;
  link << home << "/bin/cncc -shared -fPIC -O3 -std=c++11 --bang-mlu-arch=" << arch << " "
       << directory << "/kernel.o -o " << directory << "/kernel.so -L" << home
       << "/lib64 -lcnrt >" << directory << "/cncc_link.log 2>&1";
  if (std::system(link.str().c_str()) != 0) {
    std::ifstream log(directory + "/cncc_link.log");
    std::ostringstream text;
    text << log.rdbuf();
    *error = "cncc -shared failed\n" + text.str();
    return false;
  }
  // Only build .cnfatbin (with .cnbin fallback) for cluster/SRAM kernels or
  // when opt-in driver-module launch is requested; skipping them avoids extra
  // cncc runs + cnlink on every default compile.
  const char *cnbin_env = std::getenv("TILELANG_MLU_CNBIN");
  if (build_cnbin || (cnbin_env != nullptr && std::string(cnbin_env) == "1")) {
    bool fatbin_ok = false;
    std::ostringstream rel;
    rel << home << "/bin/cncc --bang-mlu-arch=" << arch << " --bang-enable-rdc"
        << " --bang-cnbin-only -std=c++11 " << path << " -o " << directory
        << "/kernel_rel.cnbin >" << directory << "/cncc_rel.log 2>&1";
    if (std::system(rel.str().c_str()) == 0) {
      std::ostringstream lk;
      lk << home << "/bin/cnlink --fatbin -i " << directory
         << "/kernel_rel.cnbin -o " << directory
         << "/kernel.cnfatbin >" << directory << "/cncc_cnlink.log 2>&1";
      if (std::system(lk.str().c_str()) == 0) {
        fatbin_ok = true;
      } else {
        std::ifstream log(directory + "/cncc_cnlink.log");
        std::ostringstream text;
        text << log.rdbuf();
        std::fprintf(stderr, "MLU cnlink failed: %s\n", text.str().c_str());
      }
    } else {
      std::ifstream log(directory + "/cncc_rel.log");
      std::ostringstream text;
      text << log.rdbuf();
      std::fprintf(stderr, "MLU REL cnbin compile failed: %s\n", text.str().c_str());
    }
    if (!fatbin_ok) {
      std::ostringstream cnbin;
      cnbin << home << "/bin/cncc --bang-mlu-arch=" << arch << " --bang-cnbin-only"
            << " -fbang-new-launch-api"
            << " -std=c++11 " << path << " -o " << directory
            << "/kernel.cnbin >" << directory << "/cncc_cnbin.log 2>&1";
      if (std::system(cnbin.str().c_str()) != 0) {
        std::ifstream log(directory + "/cncc_cnbin.log");
        std::ostringstream text;
        text << log.rdbuf();
        std::fprintf(stderr, "MLU cnbin compile failed: %s\n", text.str().c_str());
      }
    }
  }
  return true;
}

}  // namespace

extern "C" __attribute__((visibility("default"))) int tilelang_mlu_launch_add_one(
    const char *source, const char *symbol, int grid_x, int n) {
  if (source == nullptr || symbol == nullptr || grid_x <= 0 || n <= 0) {
    return -1;
  }
  char directory_template[] = "/tmp/tl_mlu_XXXXXX";
  char *directory = mkdtemp(directory_template);
  if (directory == nullptr) {
    return -2;
  }
  std::string error;
  if (!CompileShared(source, directory, &error)) {
    std::fprintf(stderr, "%s\n", error.c_str());
    return -3;
  }
  std::string library_path = std::string(directory) + "/kernel.so";
  void *library = dlopen(library_path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (library == nullptr) {
    std::fprintf(stderr, "%s\n", dlerror());
    return -4;
  }
  void *kernel = dlsym(library, symbol);
  if (kernel == nullptr) {
    std::fprintf(stderr, "missing symbol %s\n", symbol);
    dlclose(library);
    return -5;
  }

  CnrtApi cnrt;
  if (!LoadCnrt(&cnrt, &error)) {
    std::fprintf(stderr, "%s\n", error.c_str());
    dlclose(library);
    return -6;
  }
  // Do NOT blindly cnrtSetDevice(0): on a distributed run the rank lives
  // on mlu:N (torch did cnrtSetDevice(N) at startup), and switching to 0
  // here (a) creates the private queue on the wrong device and (b) leaves
  // the thread's CNRT device stuck at 0, so the later caller-stream query
  // reads device 0 and launches device-N kernels on device-0 queues
  // (invoke 632015 / MEMORY_ILLEGAL). Only establish a context when the
  // thread has none (legacy single-device behavior).
  int cur_dev = -1;
  bool has_ctx = cnrt.get_device != nullptr && cnrt.get_device(&cur_dev) == 0;
  if (!has_ctx && cnrt.set_device(0) != 0) {
    dlclose(library);
    dlclose(cnrt.library);
    return -7;
  }
  void *queue = nullptr;
  if (cnrt.queue_create(&queue) != 0) {
    dlclose(library);
    dlclose(cnrt.library);
    return -8;
  }

  std::vector<float> host_in(static_cast<size_t>(n));
  std::vector<float> host_out(static_cast<size_t>(n), -1.0f);
  for (int i = 0; i < n; ++i) {
    host_in[static_cast<size_t>(i)] = static_cast<float>(i);
  }
  void *dev_in = nullptr;
  void *dev_out = nullptr;
  size_t bytes = static_cast<size_t>(n) * sizeof(float);
  int mismatches = -9;
  if (cnrt.malloc(&dev_in, bytes) == 0 && cnrt.malloc(&dev_out, bytes) == 0 &&
      cnrt.memcpy(dev_in, host_in.data(), bytes, kMemcpyHostToDev) == 0) {
    CnrtDim3 dim{static_cast<unsigned int>(grid_x), 1u, 1u};
    void *args[] = {&dev_in, &dev_out};
    if (cnrt.invoke(kernel, dim, kFuncTypeBlock, args, 0, queue) == 0 && cnrt.queue_sync(queue) == 0 &&
        cnrt.memcpy(host_out.data(), dev_out, bytes, kMemcpyDevToHost) == 0) {
      mismatches = 0;
      for (int i = 0; i < n; ++i) {
        if (host_out[static_cast<size_t>(i)] != host_in[static_cast<size_t>(i)] + 1.0f) {
          ++mismatches;
        }
      }
    }
  }
  if (dev_in != nullptr) {
    cnrt.free(dev_in);
  }
  if (dev_out != nullptr) {
    cnrt.free(dev_out);
  }
  cnrt.queue_destroy(queue);
  dlclose(library);
  dlclose(cnrt.library);
  return mismatches;
}

/* The driver-side module launch (how Triton's launcher works): the
 * kernel artifact is a .cnbin loaded with cnModuleLoad and launched
 * through a kernel HANDLE with cnInvokeKernel -- no dlsym, no host
 * stub. The SRAM/cluster sections are mapped by cnModuleLoad, and the
 * context is shared with cnrt via cnSharedContextAcquire. */
struct CndrvApi {
  void *library{nullptr};
  int (*init)(unsigned){nullptr};
  int (*shared_ctx)(void **, int){nullptr};
  int (*get_ctx)(void **){nullptr};
  int (*set_ctx)(void *){nullptr};
  int (*module_load)(const char *, void **){nullptr};
  int (*module_get_kernel)(void *, const char *, void **){nullptr};
  int (*invoke)(void *, unsigned, unsigned, unsigned, unsigned, unsigned,
                void *, void **, void *){nullptr};
  int (*queue_sync)(void *){nullptr};
  int (*queue_create)(void **){nullptr};
  void *queue{nullptr};
};

bool LoadCndrv(CndrvApi *api, std::string *error) {
  // The ldconfig-resolved libcndrv is the one the working examples
  // load; only fall back to the NEUWARE_HOME copy.
  api->library = dlopen("libcndrv.so", RTLD_NOW | RTLD_LOCAL);
  if (api->library == nullptr) {
    const char *neuware = std::getenv("NEUWARE_HOME");
    std::string home = neuware && neuware[0] ? neuware : "/usr/local/neuware";
    api->library = dlopen((home + "/lib64/libcndrv.so").c_str(),
                          RTLD_NOW | RTLD_LOCAL);
  }
  if (api->library == nullptr) {
    *error = dlerror();
    return false;
  }
  auto symbol = [&](const char *name) -> void * {
    return dlsym(api->library, name);
  };
  api->init = reinterpret_cast<int (*)(unsigned)>(symbol("cnInit"));
  api->shared_ctx =
      reinterpret_cast<int (*)(void **, int)>(symbol("cnSharedContextAcquire"));
  api->get_ctx = reinterpret_cast<int (*)(void **)>(symbol("cnCtxGetCurrent"));
  api->set_ctx = reinterpret_cast<int (*)(void *)>(symbol("cnCtxSetCurrent"));
  api->module_load =
      reinterpret_cast<int (*)(const char *, void **)>(symbol("cnModuleLoad"));
  api->module_get_kernel = reinterpret_cast<int (*)(void *, const char *,
                                                    void **)>(
      symbol("cnModuleGetKernel"));
  api->invoke = reinterpret_cast<int (*)(void *, unsigned, unsigned, unsigned,
                                         unsigned, unsigned, void *, void **,
                                         void *)>(symbol("cnInvokeKernel"));
  api->queue_sync =
      reinterpret_cast<int (*)(void *)>(symbol("cnQueueSync"));
  api->queue_create =
      reinterpret_cast<int (*)(void **)>(symbol("cnCreateQueue"));
  if (!api->init || !api->shared_ctx || !api->set_ctx || !api->module_load ||
      !api->module_get_kernel || !api->invoke || !api->queue_sync ||
      !api->queue_create) {
    *error = "libcndrv is missing a module-launch symbol";
    return false;
  }
  return true;
}

CndrvApi &GetCndrv() {
  static CndrvApi api;
  static bool ready = []() {
    CndrvApi tmp;
    std::string error;
    if (!LoadCndrv(&tmp, &error)) {
      std::fprintf(stderr, "MLU cndrv load failed: %s\n", error.c_str());
      return false;
    }
    if (tmp.init(0) != 0) {
      std::fprintf(stderr, "MLU cnInit failed\n");
      return false;
    }
    // Preserve an existing driver context (e.g. torch_mlu on distributed rank
    // mlu:N) instead of overwriting it with device 0.
    void *cur_ctx = nullptr;
    const bool has_ctx =
        tmp.get_ctx != nullptr && tmp.get_ctx(&cur_ctx) == 0 && cur_ctx != nullptr;
    if (!has_ctx) {
      void *ctx = nullptr;
      if (tmp.shared_ctx(&ctx, 0) != 0 || tmp.set_ctx(ctx) != 0) {
        std::fprintf(stderr, "MLU cnSharedContextAcquire failed\n");
        return false;
      }
    }
    void *queue = nullptr;
    if (tmp.queue_create(&queue) != 0) {
      std::fprintf(stderr, "MLU cndrv queue create failed\n");
      return false;
    }
    api = tmp;
    api.queue = queue;
    return true;
  }();
  (void)ready;
  return api;
}

// Host-side task geometry used by unregistered / eagerly-built kernel
// launch glue. BANG treats taskDim/clusterId as device builtins, so these
// cannot live inside kernel.so; they are process-global and must be
// published under g_task_geometry_mutex around each cnrt invoke.
extern "C" {
int taskDim = 1;
int taskDimX = 1, taskDimY = 1, taskDimZ = 1;
int taskIdx = 0, taskIdxX = 0, taskIdxY = 0, taskIdxZ = 0;
int clusterId = 0;
}

namespace {

// Serializes process-global taskDim* updates across concurrent MLU modules.
std::mutex g_task_geometry_mutex;

void PublishTaskGeometry(const CnrtDim3 &dim) {
  taskDim = static_cast<int>(dim.x * dim.y * dim.z);
  taskDimX = static_cast<int>(dim.x);
  taskDimY = static_cast<int>(dim.y);
  taskDimZ = static_cast<int>(dim.z);
  taskIdx = 0;
  taskIdxX = 0;
  taskIdxY = 0;
  taskIdxZ = 0;
  clusterId = 0;
}

}  // namespace

namespace tvm {
namespace runtime {

namespace {

// The caller's stream handle, published by the Python adapter through
// the GLOBAL function "tl.mlu.set_stream" (below). Process-global on
// purpose: the tvm-ffi env-stream TLS turned out to be per-.so-instance
// and the adapter's setter kept landing on a different copy than the
// launcher's getter.
std::atomic<void *> g_caller_stream{nullptr};

// The caller's stream, queried DIRECTLY from torch at launch time (the
// Triton design: its launcher calls
// torch.mlu.current_stream(idx).mlu_stream in python per launch and
// hands the handle to cnInvokeKernel). We do the same from C++: the
// torch_mlu low-level accessor is resolved once, and every launch asks
// for the current stream -- so our kernels run on the SAME queue as
// torch's ops (ordering free) with no adapter plumbing at all.
// dlsym(RTLD_DEFAULT) keeps the python C-API out of our headers.
struct TorchPyApi {
  void *(*import_module)(const char *);
  void *(*get_attr_string)(void *, const char *);
  void *(*call_object)(void *, void *);
  void *(*build_value)(const char *, ...);
  long (*long_as_long)(void *);
  void (*decref)(void *);
  void (*incref)(void *);
  int (*err_occurred)();
  void (*err_clear)();
  int (*gil_ensure)();
  void (*gil_release)(int);
  bool ok{false};
};

const TorchPyApi &TorchPy() {
  static TorchPyApi api = [] {
    TorchPyApi p{};
    void *raw = dlsym(RTLD_DEFAULT, "PyImport_ImportModule");
    p.import_module = reinterpret_cast<void *(*)(const char *)>(raw);
    p.get_attr_string =
        reinterpret_cast<void *(*)(void *, const char *)>(dlsym(RTLD_DEFAULT, "PyObject_GetAttrString"));
    p.call_object =
        reinterpret_cast<void *(*)(void *, void *)>(dlsym(RTLD_DEFAULT, "PyObject_CallObject"));
    p.build_value =
        reinterpret_cast<void *(*)(const char *, ...)>(dlsym(RTLD_DEFAULT, "Py_BuildValue"));
    p.long_as_long = reinterpret_cast<long (*)(void *)>(dlsym(RTLD_DEFAULT, "PyLong_AsLong"));
    p.decref = reinterpret_cast<void (*)(void *)>(dlsym(RTLD_DEFAULT, "Py_DecRef"));
    p.incref = reinterpret_cast<void (*)(void *)>(dlsym(RTLD_DEFAULT, "Py_IncRef"));
    p.err_occurred = reinterpret_cast<int (*)()>(dlsym(RTLD_DEFAULT, "PyErr_Occurred"));
    p.err_clear = reinterpret_cast<void (*)()>(dlsym(RTLD_DEFAULT, "PyErr_Clear"));
    p.gil_ensure = reinterpret_cast<int (*)()>(dlsym(RTLD_DEFAULT, "PyGILState_Ensure"));
    p.gil_release = reinterpret_cast<void (*)(int)>(dlsym(RTLD_DEFAULT, "PyGILState_Release"));
    p.ok = p.import_module && p.get_attr_string && p.call_object && p.build_value &&
           p.long_as_long && p.decref && p.incref && p.err_occurred && p.err_clear &&
           p.gil_ensure && p.gil_release;
    return p;
  }();
  return api;
}

// Resolved once: torch_mlu._C._mlu_getCurrentRawStream, or (older
// builds) torch.mlu.current_stream -- the launch callback then runs one
// or two python calls per kernel launch (~us, amortized against the
// launch overhead).
// a minimal PyGILState RAII guard (the python C-API comes in through
// dlsym: this module deliberately keeps Python.h out of its headers)
struct PyGilGuard {
  explicit PyGilGuard(const TorchPyApi &p)
      : py(p), state(0), held(p.ok && p.gil_ensure != nullptr) {
    if (held) {
      state = p.gil_ensure();
    }
  }
  ~PyGilGuard() {
    if (held && py.gil_release != nullptr) {
      py.gil_release(state);
    }
  }
  PyGilGuard(const PyGilGuard &) = delete;
  PyGilGuard &operator=(const PyGilGuard &) = delete;

 private:
  const TorchPyApi &py;
  int state;
  bool held;
};

void *QueryTorchCurrentStream() {
  const TorchPyApi &py = TorchPy();
  if (!py.ok) {
    return nullptr;
  }
  // the launch runs after tvm-ffi releases the GIL -- REACQUIRE it for
  // the python calls below (the exchange-hook design never hit this
  // because its callback ran inside the argument converter, GIL held)
  PyGilGuard gil(py);
  static void *raw_getter = nullptr;        // torch_mlu._MLUC._mlu_getCurrentRawStream
  static void *current_stream_fn = nullptr;  // torch.mlu.current_stream
  static void *current_device_fn = nullptr;  // torch.mlu.current_device
  static bool resolved = false;
  if (!resolved) {
    void *mlu_mod = py.import_module("torch_mlu");
    if (mlu_mod != nullptr) {
      void *c = py.get_attr_string(mlu_mod, "_MLUC");
      if (c != nullptr) {
        raw_getter = py.get_attr_string(c, "_mlu_getCurrentRawStream");
        py.decref(c);
      }
      py.decref(mlu_mod);
    }
    if (raw_getter == nullptr && py.err_occurred()) {
      py.err_clear();
    }
    void *torch_mod = py.import_module("torch");
    if (torch_mod != nullptr) {
      void *mlu = py.get_attr_string(torch_mod, "mlu");
      py.decref(torch_mod);
      if (mlu != nullptr) {
        current_device_fn = py.get_attr_string(mlu, "current_device");
        current_stream_fn = py.get_attr_string(mlu, "current_stream");
        py.decref(mlu);
      }
    }
    if (py.err_occurred()) {
      py.err_clear();
    }
    resolved = true;
  }
  // the caller's CURRENT device: cnrtGetDevice is USELESS here -- torch_mlu
  // drives devices through contexts, never calls cnrtSetDevice on the
  // training thread, so the CNRT thread device stays 0 on every rank.
  // torch.mlu.current_device() is the ground truth (== local_rank).
  static const bool dbg_stream =
      std::getenv("TILELANG_MLU_DEBUG_STREAM") != nullptr;
  int dev = 0;
  if (current_device_fn != nullptr) {
    void *args0 = py.build_value("()");
    void *r = args0 ? py.call_object(current_device_fn, args0) : nullptr;
    py.decref(args0);
    if (r != nullptr) {
      long d = py.long_as_long(r);
      py.decref(r);
      if (!py.err_occurred()) {
        dev = static_cast<int>(d);
      } else if (dbg_stream) {
        std::fprintf(stderr, "[tl-stream] long_as err\n");
      }
    } else if (dbg_stream) {
      std::fprintf(stderr, "[tl-stream] current_device call returned null\n");
    }
    if (py.err_occurred()) {
      py.err_clear();
    }
  } else if (dbg_stream) {
    std::fprintf(stderr, "[tl-stream] current_device_fn unresolved\n");
  }
  if (dbg_stream) {
    std::fprintf(stderr, "[tl-stream] dev=%d raw_getter=%d cs_fn=%d\n",
                 dev, raw_getter != nullptr, current_stream_fn != nullptr);
    std::fflush(stderr);
  }
  if (raw_getter != nullptr) {
    void *args = py.build_value("(i)", dev);
    void *r = args ? py.call_object(raw_getter, args) : nullptr;
    py.decref(args);
    if (r != nullptr) {
      long v = py.long_as_long(r);
      py.decref(r);
      if (!py.err_occurred()) {
        if (dbg_stream) {
          std::fprintf(stderr, "[tl-stream] raw(dev=%d)=%lx\n", dev,
                       static_cast<unsigned long>(v));
          std::fflush(stderr);
        }
        return reinterpret_cast<void *>(static_cast<intptr_t>(v));
      }
      py.err_clear();
    } else {
      py.err_clear();
    }
  } else if (current_stream_fn != nullptr) {
    // torch.mlu.current_stream(dev) is also device-aware (the no-arg form
    // already is, but the explicit index keeps the two paths symmetric)
    void *args = py.build_value("(i)", dev);
    void *s = args ? py.call_object(current_stream_fn, args) : nullptr;
    py.decref(args);
    if (s != nullptr) {
      void *h = py.get_attr_string(s, "mlu_stream");
      py.decref(s);
      if (h != nullptr) {
        long v = py.long_as_long(h);
        py.decref(h);
        if (!py.err_occurred()) {
          return reinterpret_cast<void *>(static_cast<intptr_t>(v));
        }
        py.err_clear();
      } else {
        py.err_clear();
      }
    } else {
      py.err_clear();
    }
  }
  return nullptr;
}

enum class KernelLaunchMode : int64_t {
  kBlock = 0,
  kUnion1 = 1,
  // Union1 with the TileLang grid counting IPU tasks directly: no x4.
  kUnion1Flat = 2,
  // Union1 AND staging through shared SRAM: the ONLY class that needs
  // the driver-module launch (cnModuleLoad maps the .data.sram section).
  // Plain Union1/Block kernels must stay on the cnrt invoke path: the
  // same binary measured 0.237 ms (Block) vs 2.72 ms (module path)
  // @2048 -- the module launch itself is the regression (2026-11-03).
  kUnion1Cluster = 3,
};

class BangGemmFinder : public tirx::StmtExprVisitor {
 public:
  bool found{false};
  int max_m{0};
  // cluster/SRAM kernels: __sync_cluster calls (and shared-scope
  // staging) need the driver-module launch, which maps the SRAM
  // sections; the plain dlsym+cnrtInvokeKernel loose path does not.
  bool cluster_sync{false};

  void VisitExpr_(const tirx::CallNode *op) final {
    const auto *callee = op->op.as<OpNode>();
    // extern-call forms carry the real callee as args[0] (a string);
    // only the registered tile ops carry it in op->name
    std::string name;
    if (callee != nullptr) {
      name = callee->name;
    }
    if ((name == "call_extern" || name == "tir.call_extern" ||
         name == "tirx.call_extern") &&
        op->args.size() >= 1) {
      if (const auto *str = op->args[0].as<tirx::StringImmNode>()) {
        name = str->value;
      }
    }
    if (name == "tl.mlu_bang_gemm" || name == "tl.mlu_nram_gemm") {
      found = true;
      size_t m_idx = 3;
      if (name == "tl.mlu_nram_gemm") {
        m_idx = (op->args.size() == 13U) ? 7 : 4;
      }
      if (op->args.size() > m_idx) {
        if (const auto *m_imm = op->args[m_idx].as<tirx::IntImmNode>()) {
          if (m_imm->value > max_m) {
            max_m = static_cast<int>(m_imm->value);
          }
        }
      }
      return;
    }
    if (name == "__sync_cluster" ||
        name.rfind("__sync_cluster_cmv", 0) == 0 ||
        name.rfind("__tl_mlu_bar_tag_", 0) == 0) {
      cluster_sync = true;
    }
    StmtExprVisitor::VisitExpr_(op);
  }
};

KernelLaunchMode InferLaunchMode(const tirx::PrimFunc &func) {
  BangGemmFinder finder;
  finder(func->body);
  static const bool dbg_launch =
      std::getenv("TILELANG_MLU_DEBUG_LAUNCH") != nullptr;
  if (dbg_launch) {
    std::fprintf(stderr, "[launch-mode] gemm=%d cluster_sync=%d\n",
                 (int)finder.found, (int)finder.cluster_sync);
  }
  // Cluster kernels that stage through shared SRAM launch on the
  // driver-module path (the grid counts tasks directly) -- and ONLY
  // those: the module launch taxes plain kernels 3-12x.
  if (finder.cluster_sync) {
    return KernelLaunchMode::kUnion1Cluster;
  }
  if (!finder.found) {
    return KernelLaunchMode::kBlock;
  }
  // Gems are per-IPU (M <= 64 enforced by the gemm op): the grid counts
  // tasks directly; the x4 cluster row-split launch form no longer exists.
  return KernelLaunchMode::kUnion1Flat;
}

// The TIR-level cluster_sync detection misses inline-asm barriers (the
// SRAM-FA barrier is emitted as asm, not a call_extern), so the SOURCE
// is the ground truth: a __mlu_shared__ declaration (or an explicit
// __sync_cluster) is exactly the "needs the module launch" class --
// only cnModuleLoad maps the .data.sram section; the cnrt loose path
// faults with 632015 on the first SRAM access. Applied on BOTH entry
// points: fresh compiles AND cached deserializations (the cache stores
// launch modes computed by older rules).
void ApplyClusterLaunchOverride(
    const std::string &source, ffi::Map<ffi::String, Integer> *launch_modes) {
  // NOTE: only the shared-memory declaration counts. A bare
  // "sync_cluster" substring would false-positive on EVERY kernel --
  // the preamble emits helpers whose NAMES contain it
  // (__sync_cluster_cmv0..3). BIDIRECTIONAL: cached modules serialized
  // by the buggy rule carry kUnion1Cluster for plain kernels -- demote
  // them back, otherwise the slow module launch taxes them 35x.
  const bool cluster = source.find("__mlu_shared__") != std::string::npos;
  ffi::Map<ffi::String, Integer> fixed;
  for (auto kv : *launch_modes) {
    int64_t mode = kv.second->value;
    if (cluster) {
      mode = static_cast<int64_t>(KernelLaunchMode::kUnion1Cluster);
    } else if (mode == static_cast<int64_t>(KernelLaunchMode::kUnion1Cluster)) {
      mode = static_cast<int64_t>(KernelLaunchMode::kUnion1Flat);
    }
    fixed.Set(kv.first, Integer(mode));
  }
  *launch_modes = fixed;
}

}  // namespace

class MLUModuleNode : public ffi::ModuleObj {
 public:
  MLUModuleNode(ffi::String source, ffi::Map<ffi::String, FunctionInfo> fmap, void *library,
                CnrtApi cnrt, void *queue, ffi::Map<ffi::String, Integer> launch_modes,
                std::string cnbin_path, std::string cnfatbin_path)
      : source_(std::move(source)),
        fmap_(std::move(fmap)),
        library_(library),
        cnrt_(cnrt),
        queue_(queue),
        launch_modes_(std::move(launch_modes)),
        cnbin_path_(std::move(cnbin_path)),
        cnfatbin_path_(std::move(cnfatbin_path)) {}

  ~MLUModuleNode() {
    if (queue_ != nullptr && cnrt_.queue_destroy != nullptr) {
      cnrt_.queue_destroy(queue_);
    }
    if (cnrt_queue_ != nullptr && cnrt_.queue_destroy != nullptr) {
      cnrt_.queue_destroy(cnrt_queue_);
    }
    if (notifier_ != nullptr && cnrt_.notifier_destroy != nullptr) {
      cnrt_.notifier_destroy(notifier_);
    }
    if (cnbin_module_ != nullptr || fatbin_module_ != nullptr) {
      CndrvApi &cndrv = GetCndrv();
      if (cndrv.library != nullptr) {
        using unload_fn = int (*)(void *);
        auto unload = reinterpret_cast<unload_fn>(
            dlsym(cndrv.library, "cnModuleUnload"));
        if (unload != nullptr) {
          if (cnbin_module_ != nullptr) {
            unload(cnbin_module_);
          }
          if (fatbin_module_ != nullptr) {
            unload(fatbin_module_);
          }
        }
      }
    }
    if (library_ != nullptr) {
      dlclose(library_);
    }
    if (cnrt_.library != nullptr) {
      dlclose(cnrt_.library);
    }
    const char *keep_tmp = std::getenv("TILELANG_MLU_KEEP_TMP");
    if ((keep_tmp == nullptr || std::string(keep_tmp) != "1") &&
        !cnbin_path_.empty()) {
      std::error_code ec;
      std::filesystem::path dir =
          std::filesystem::path(cnbin_path_).parent_path();
      if (!dir.empty()) {
        std::filesystem::remove_all(dir, ec);
      }
    }
  }

  const char *kind() const final { return "mlu"; }

  int GetPropertyMask() const final {
    return ffi::Module::kRunnable | ffi::Module::kBinarySerializable;
  }

  ffi::Bytes SaveToBytes() const final {
    constexpr uint32_t kBinaryCacheMagic = 0x4D4C5542u;  // "MLUB"
    auto read_file_bytes = [](const std::string &path) -> std::string {
      if (path.empty()) {
        return {};
      }
      std::ifstream fin(path, std::ios::binary);
      if (!fin) {
        return {};
      }
      return std::string((std::istreambuf_iterator<char>(fin)),
                         std::istreambuf_iterator<char>());
    };

    std::string buffer;
    support::BytesOutStream stream(&buffer);
    stream.Write(source_);
    stream.Write(fmap_);
    stream.Write(launch_modes_);
    std::string so_path;
    if (!cnbin_path_.empty()) {
      so_path = (std::filesystem::path(cnbin_path_).parent_path() / "kernel.so").string();
    }
    std::string so_bytes = read_file_bytes(so_path);
    if (!so_bytes.empty()) {
      stream.Write(kBinaryCacheMagic);
      stream.Write(so_bytes);
      stream.Write(read_file_bytes(cnfatbin_path_));
      stream.Write(read_file_bytes(cnbin_path_));
    }
    return ffi::Bytes(std::move(buffer));
  }

  ffi::String InspectSource(const ffi::String &format) const final {
    if (format.empty() || format == "mlu") {
      return source_;
    }
    return ffi::String();
  }

  ffi::Optional<ffi::Function> GetFunction(const ffi::String &name) final {
    auto found = fmap_.Get(name);
    if (!found.has_value()) {
      return ffi::Function();
    }
    FunctionInfo info = found.value();
    ffi::ObjectPtr<ffi::Object> self = ffi::GetObjectPtr<ffi::Object>(this);
    std::string symbol(name);
    auto launch_mode = launch_modes_.Get(name);
    TVM_FFI_CHECK(launch_mode.has_value(), RuntimeError)
        << "MLU module has no launch metadata for " << symbol;
    const int64_t mode = launch_mode.value()->value;
    bool uses_union1 = mode != static_cast<int64_t>(KernelLaunchMode::kBlock);
    bool flat_grid = mode == static_cast<int64_t>(KernelLaunchMode::kUnion1Flat) ||
                     mode == static_cast<int64_t>(KernelLaunchMode::kUnion1Cluster);
    using launch_fn = int (*)(void **, unsigned, unsigned, unsigned, int, void *);
    void *cached_kernel = dlsym(library_, symbol.c_str());
    if (cached_kernel == nullptr) {
      TVM_FFI_THROW(RuntimeError) << "MLU module is missing symbol " << symbol;
    }
    auto cached_tl_launch =
        reinterpret_cast<launch_fn>(dlsym(library_, "__tl_kernel_launch"));
    auto launch = [this, self, info, symbol, uses_union1, flat_grid,
                   cached_kernel, cached_tl_launch](
                      ffi::PackedArgs args, ffi::Any * /*rv*/,
                      void **kernel_args) {
      std::lock_guard<std::mutex> lock(mutex_);
      static const bool dbg_launch =
          std::getenv("TILELANG_MLU_DEBUG_LAUNCH") != nullptr;
      // The driver-module launch: opt-in via TILELANG_MLU_CNBIN=1 only.
      const char *cnbin_env = std::getenv("TILELANG_MLU_CNBIN");
      bool cnbin_enabled =
          (cnbin_env != nullptr && std::string(cnbin_env) == "1");
      if (cnbin_enabled && !cnbin_tried_) {
        cnbin_tried_ = true;
        CndrvApi &cndrv = GetCndrv();
        if (dbg_launch) {
          std::fprintf(stderr, "[cnbin-launch] lazy load begin, queue=%p\n",
                       cndrv.queue);
          std::fflush(stderr);
        }
        {
          fatbin_tried_ = true;
          std::ifstream fin(cnfatbin_path_, std::ios::binary);
          std::vector<char> bytes((std::istreambuf_iterator<char>(fin)),
                                  std::istreambuf_iterator<char>());
          using load_fat_fn = int (*)(const void *, void **);
          auto load_fat = reinterpret_cast<load_fat_fn>(
              dlsym(cndrv.library, "cnModuleLoadFatBinary"));
          if (load_fat != nullptr && !bytes.empty()) {
            void *m = nullptr;
            int st = load_fat(bytes.data(), &m);
            if (dbg_launch) {
              std::fprintf(stderr, "[fatbin-launch] load_fat st=%d mod=%p\n",
                           st, m);
              std::fflush(stderr);
            }
            if (st == 0 && m != nullptr) {
              void *k = nullptr;
              if (cndrv.module_get_kernel(m, symbol.c_str(), &k) == 0 &&
                  k != nullptr) {
                fatbin_module_ = m;
                fatbin_kernel_ = k;
              }
            }
          }
        }
        if (fatbin_kernel_ == nullptr && cndrv.module_load != nullptr) {
          void *mod = nullptr;
          if (cndrv.module_load(cnbin_path_.c_str(), &mod) == 0 && mod != nullptr) {
            void *k = nullptr;
            if (cndrv.module_get_kernel(mod, symbol.c_str(), &k) == 0 &&
                k != nullptr) {
              cnbin_module_ = mod;
              cnbin_kernel_ = k;
            } else {
              std::fprintf(stderr, "MLU cnModuleGetKernel(%s) failed\n",
                           symbol.c_str());
            }
          } else {
            std::fprintf(stderr, "MLU cnModuleLoad(%s) failed\n",
                         cnbin_path_.c_str());
          }
        }
      }

      LaunchParamConfig config;
      config.Init(info->arg_types.size(), info->launch_param_tags);
      ThreadWorkLoad workload = config.Extract(args);
      for (int axis = 0; axis < 3; ++axis) {
        if (workload.grid_dim(axis) == 0 ||
            workload.grid_dim(axis) > std::numeric_limits<unsigned int>::max()) {
          TVM_FFI_THROW(RuntimeError)
              << "MLU grid extent for " << symbol << " axis " << axis
              << " is " << workload.grid_dim(axis);
        }
      }
      unsigned int grid_x = static_cast<unsigned int>(workload.grid_dim(0));
      if (uses_union1 && grid_x % 4 != 0) {
        // Union1 launches are cluster-granular: the hardware rejects a
        // task count that does not fill whole clusters (CN_ERROR 100006).
        TVM_FFI_THROW(RuntimeError)
            << "MLU Union1 launch for " << symbol << " needs grid.x ("
            << grid_x << ") to be a multiple of 4";
      }
      if (uses_union1 && !flat_grid) {
        if (grid_x > std::numeric_limits<unsigned int>::max() / 4) {
          TVM_FFI_THROW(RuntimeError)
              << "MLU cluster grid.x " << grid_x << " does not fit in four tasks per cluster";
        }
        grid_x *= 4;
      }
      CnrtDim3 dim{grid_x, static_cast<unsigned int>(workload.grid_dim(1)),
                   static_cast<unsigned int>(workload.grid_dim(2))};
      if (cnbin_enabled && (fatbin_kernel_ != nullptr || cnbin_kernel_ != nullptr)) {
        CndrvApi &cndrv = GetCndrv();
        holders_.clear();
        holders_.reserve(info->arg_types.size());
        is_handle_.clear();
        is_handle_.reserve(info->arg_types.size());
        for (size_t i = 0; i < info->arg_types.size(); ++i) {
          const DLDataType &dt = info->arg_types[i];
          bool handle = DataType(dt.code, dt.bits, dt.lanes).is_handle();
          is_handle_.push_back(handle);
          if (handle) {
            holders_.push_back(kernel_args[i]
                                  ? *reinterpret_cast<void **>(kernel_args[i])
                                  : nullptr);
          } else {
            holders_.push_back(kernel_args[i]);
          }
        }
        unpacked_.clear();
        unpacked_.reserve(holders_.size());
        for (size_t i = 0; i < holders_.size(); ++i) {
          unpacked_.push_back(is_handle_[i] ? &holders_[i] : holders_[i]);
        }
        void *invoke_queue = QueryTorchCurrentStream();
        if (invoke_queue == nullptr) {
          invoke_queue = g_caller_stream.load();
        }
        const bool own_queue = (invoke_queue == nullptr);
        if (own_queue) {
          invoke_queue = cndrv.queue;
          static const char *q_env = std::getenv("TILELANG_MLU_QUEUE");
          if (q_env != nullptr && std::string(q_env) == "cnrt") {
            if (cnrt_queue_ == nullptr && cnrt_.queue_create(&cnrt_queue_) != 0) {
              cnrt_queue_ = nullptr;
            }
            if (cnrt_queue_ != nullptr) {
              invoke_queue = cnrt_queue_;
            }
          }
        }
        void *kern_handle = fatbin_kernel_ != nullptr ? fatbin_kernel_ : cnbin_kernel_;
        unsigned kernel_class = uses_union1 ? 4u : 1u;
        if (const char *cls_env = std::getenv("TILELANG_MLU_CLASS")) {
          kernel_class = static_cast<unsigned int>(atoi(cls_env));
        }
        if (dbg_launch) {
          std::fprintf(stderr, "[cnbin-launch] invoke dim=%u/%u/%u class=%u\n",
                       dim.x, dim.y, dim.z, kernel_class);
          std::fflush(stderr);
        }
        int status = cndrv.invoke(kern_handle,
                                  static_cast<unsigned int>(dim.x),
                                  static_cast<unsigned int>(dim.y),
                                  static_cast<unsigned int>(dim.z),
                                  kernel_class,
                                  /*prio*/ 0u, invoke_queue, unpacked_.data(), nullptr);
        if (status != 0) {
          TVM_FFI_THROW(RuntimeError)
              << "cnInvokeKernel failed for " << symbol << " with status "
              << status;
        }
        if (own_queue) {
          status = (invoke_queue == cnrt_queue_ && cnrt_queue_ != nullptr)
                       ? cnrt_.queue_sync(invoke_queue)
                       : cndrv.queue_sync(invoke_queue);
          if (status != 0) {
            TVM_FFI_THROW(RuntimeError)
                << "cnrtQueueSync failed for " << symbol << " with status "
                << status;
          }
        }
        return;
      }

      // Queue priority: caller's torch stream -> explicitly published stream
      // -> module's private queue. own_queue is true iff we use queue_.
      void *invoke_queue = QueryTorchCurrentStream();
      if (invoke_queue == nullptr) {
        invoke_queue = g_caller_stream.load();
      }
      const bool own_queue = (invoke_queue == nullptr);
      if (own_queue) {
        invoke_queue = queue_;
      }
      // Process-global taskDim* is shared by every MLU module in this
      // process. Hold g_task_geometry_mutex across publish + invoke so
      // concurrent launches from different modules cannot interleave a
      // stale geometry into another kernel's host launch glue.
      int status = 0;
      {
        std::lock_guard<std::mutex> task_lock(g_task_geometry_mutex);
        PublishTaskGeometry(dim);
        if (cached_tl_launch != nullptr) {
          status = cached_tl_launch(kernel_args, dim.x, dim.y, dim.z,
                                    uses_union1 ? kFuncTypeUnion1 : kFuncTypeBlock,
                                    invoke_queue);
        } else {
          status = cnrt_.invoke(cached_kernel, dim,
                                uses_union1 ? kFuncTypeUnion1 : kFuncTypeBlock,
                                kernel_args, 0, invoke_queue);
        }
      }
      if (status != 0) {
        TVM_FFI_THROW(RuntimeError)
            << "cnrtInvokeKernel failed for " << symbol << " with status " << status;
      }
      if (own_queue) {
        // only our own queue needs the explicit sync; on the caller's
        // stream the ordering is the caller's business (Triton never
        // syncs either)
        status = cnrt_.queue_sync(queue_);
        if (status != 0) {
          TVM_FFI_THROW(RuntimeError)
              << "cnrtQueueSync failed for " << symbol << " with status " << status;
        }
      }
    };
    return PackFuncVoidAddr(launch, info->arg_types);
  }

 private:
  ffi::String source_;
  ffi::Map<ffi::String, FunctionInfo> fmap_;
  void *library_;
  CnrtApi cnrt_;
  void *queue_;
  ffi::Map<ffi::String, Integer> launch_modes_;
  std::string cnbin_path_;
  std::string cnfatbin_path_;
  // the driver-module handles, resolved lazily on the first launch
  void *cnbin_module_{nullptr};
  void *cnbin_kernel_{nullptr};
  bool cnbin_tried_{false};
  void *cnrt_queue_ = nullptr;
  void *fatbin_module_ = nullptr;
  void *fatbin_kernel_ = nullptr;
  bool fatbin_tried_ = false;
  // the caller's stream ordering edge (see the fallback launch)
  void *notifier_{nullptr};
  // the launch-argument storage: cnInvokeKernel queues asynchronously,
  // so the parameter memory must outlive this call
  std::vector<void *> holders_;
  std::vector<bool> is_handle_;
  std::vector<void *> unpacked_;
  std::mutex mutex_;
};


struct LoadedMLU {
  void *library;
  CnrtApi cnrt;
  void *queue;
  std::string cnbin_path;
  std::string cnfatbin_path;
};

bool HasClusterLaunchMode(const ffi::Map<ffi::String, Integer> &launch_modes) {
  for (const auto &kv : launch_modes) {
    if (kv.second->value == static_cast<int64_t>(KernelLaunchMode::kUnion1Cluster)) {
      return true;
    }
  }
  return false;
}

LoadedMLU LoadMLUShared(const std::string &source, bool build_cnbin = false,
                        const std::string *cached_so = nullptr,
                        const std::string *cached_cnfatbin = nullptr,
                        const std::string *cached_cnbin = nullptr) {
  char directory_template[] = "/tmp/tl_mlu_XXXXXX";
  char *directory = mkdtemp(directory_template);
  if (directory == nullptr) {
    TVM_FFI_THROW(RuntimeError) << "mkdtemp failed";
  }
  const std::string dir_str(directory);
  auto cleanup_dir = [&]() {
    const char *keep_tmp = std::getenv("TILELANG_MLU_KEEP_TMP");
    if (keep_tmp == nullptr || std::string(keep_tmp) != "1") {
      std::error_code ec;
      std::filesystem::remove_all(dir_str, ec);
    }
  };
  auto write_file_bytes = [](const std::string &path, const std::string &data) -> bool {
    std::ofstream fout(path, std::ios::binary);
    if (!fout) {
      return false;
    }
    fout.write(data.data(), static_cast<std::streamsize>(data.size()));
    return static_cast<bool>(fout);
  };

  std::string library_path = dir_str + "/kernel.so";
  std::string cnbin_path = dir_str + "/kernel.cnbin";
  std::string cnfatbin_path = dir_str + "/kernel.cnfatbin";
  const char *cnbin_env = std::getenv("TILELANG_MLU_CNBIN");
  const bool need_cnbin =
      build_cnbin || (cnbin_env != nullptr && std::string(cnbin_env) == "1");
  const bool has_cached_cnbin =
      (cached_cnfatbin != nullptr && !cached_cnfatbin->empty()) ||
      (cached_cnbin != nullptr && !cached_cnbin->empty());

  void *library = nullptr;
  if (cached_so != nullptr && !cached_so->empty() &&
      (!need_cnbin || has_cached_cnbin)) {
    bool ok = write_file_bytes(library_path, *cached_so);
    if (ok && cached_cnfatbin != nullptr && !cached_cnfatbin->empty()) {
      ok = write_file_bytes(cnfatbin_path, *cached_cnfatbin);
    }
    if (ok && cached_cnbin != nullptr && !cached_cnbin->empty()) {
      ok = write_file_bytes(cnbin_path, *cached_cnbin);
    }
    if (ok) {
      library = dlopen(library_path.c_str(), RTLD_NOW | RTLD_LOCAL);
    }
  }

  std::string error;
  if (library == nullptr) {
    if (!CompileShared(source, dir_str, &error, build_cnbin)) {
      cleanup_dir();
      TVM_FFI_THROW(RuntimeError) << error;
    }
    library = dlopen(library_path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (library == nullptr) {
      const std::string dl_err = dlerror() ? dlerror() : "dlopen failed";
      cleanup_dir();
      TVM_FFI_THROW(RuntimeError) << dl_err;
    }
  }
  CnrtApi cnrt;
  if (!LoadCnrt(&cnrt, &error)) {
    dlclose(library);
    cleanup_dir();
    TVM_FFI_THROW(RuntimeError) << error;
  }
  // Same rule as the module-init path above: never blind-set device 0 on
  // a distributed rank (wrong-device queue + poisoned thread device).
  int cur_dev_eager = -1;
  bool has_ctx_eager =
      cnrt.get_device != nullptr && cnrt.get_device(&cur_dev_eager) == 0;
  if (!has_ctx_eager && cnrt.set_device(0) != 0) {
    dlclose(library);
    dlclose(cnrt.library);
    cleanup_dir();
    TVM_FFI_THROW(RuntimeError) << "cnrtSetDevice failed";
  }
  void *queue = nullptr;
  if (cnrt.queue_create(&queue) != 0) {
    dlclose(library);
    dlclose(cnrt.library);
    cleanup_dir();
    TVM_FFI_THROW(RuntimeError) << "cnrtQueueCreate failed";
  }
  return LoadedMLU{library, cnrt, queue, cnbin_path, cnfatbin_path};
}

ffi::Module MLUModuleCreate(IRModule mod, ffi::String source) {
  ffi::Map<ffi::String, FunctionInfo> fmap;
  ffi::Map<ffi::String, Integer> launch_modes;
  for (auto kv : mod->functions) {
    auto func = Downcast<tirx::PrimFunc>(kv.second);
    auto calling_conv = func->GetAttr<Integer>(tvm::attr::kCallingConv);
    TVM_FFI_ICHECK(calling_conv == CallingConv::kDeviceKernelLaunch)
        << "MLU module received a non-kernel function";
    ffi::Array<DLDataType> arg_types;
    for (const auto &param : func->params) {
      DataType dtype = param.dtype();
      if (dtype.is_bool()) {
        dtype = DataType::Int(32);
      }
      arg_types.push_back(dtype);
    }
    ffi::Array<ffi::String> launch_param_tags;
    if (auto tags = func->GetAttr<ffi::Array<ffi::String>>(tirx::attr::kKernelLaunchParams)) {
      launch_param_tags = tags.value();
    }
    std::string symbol = Downcast<GlobalVar>(kv.first)->name_hint;
    if (auto global_symbol = func->GetAttr<ffi::String>(tvm::attr::kGlobalSymbol)) {
      symbol = global_symbol.value();
    }
    fmap.Set(symbol, FunctionInfo(symbol, arg_types, launch_param_tags, {}));
    launch_modes.Set(symbol, Integer(static_cast<int64_t>(InferLaunchMode(func))));
  }
  ApplyClusterLaunchOverride(source, &launch_modes);

  LoadedMLU loaded = LoadMLUShared(source, HasClusterLaunchMode(launch_modes));
  return ffi::Module(ffi::make_object<MLUModuleNode>(std::move(source), std::move(fmap),
                                                     loaded.library, loaded.cnrt, loaded.queue,
                                                     std::move(launch_modes),
                                                     loaded.cnbin_path,
                                                     loaded.cnfatbin_path));
}

ffi::Module MLUModuleLoadFromBytes(const ffi::Bytes &bytes) {
  constexpr uint32_t kBinaryCacheMagic = 0x4D4C5542u;  // "MLUB"
  support::BytesInStream stream(bytes);
  ffi::String source;
  ffi::Map<ffi::String, FunctionInfo> fmap;
  ffi::Map<ffi::String, Integer> launch_modes;
  TVM_FFI_ICHECK(stream.Read(&source));
  TVM_FFI_ICHECK(stream.Read(&fmap));
  TVM_FFI_ICHECK(stream.Read(&launch_modes));
  ApplyClusterLaunchOverride(source, &launch_modes);
  uint32_t magic = 0;
  std::string so_bytes;
  std::string cnfatbin_bytes;
  std::string cnbin_bytes;
  bool has_cached_bins = stream.Read(&magic) && magic == kBinaryCacheMagic &&
                         stream.Read(&so_bytes) && !so_bytes.empty() &&
                         stream.Read(&cnfatbin_bytes) &&
                         stream.Read(&cnbin_bytes);
  LoadedMLU loaded =
      has_cached_bins
          ? LoadMLUShared(source, HasClusterLaunchMode(launch_modes),
                          &so_bytes, &cnfatbin_bytes, &cnbin_bytes)
          : LoadMLUShared(source, HasClusterLaunchMode(launch_modes));
  return ffi::Module(ffi::make_object<MLUModuleNode>(std::move(source), std::move(fmap),
                                                     loaded.library, loaded.cnrt, loaded.queue,
                                                     std::move(launch_modes),
                                                     loaded.cnbin_path,
                                                     loaded.cnfatbin_path));
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("ffi.Module.load_from_bytes.mlu", MLUModuleLoadFromBytes);
}

// The MLU target uses kDLExtDev. MakePackedAPI emits __tvm_set_device for that
// type, which looks up "device_api.ext_dev". Torch owns the buffers.
class MLUDeviceAPI final : public DeviceAPI {
 public:
  void SetDevice(Device dev) final {}

  void GetAttr(Device dev, DeviceAttrKind kind, ffi::Any *rv) final {
    if (kind == kExist) {
      *rv = 1;
    }
  }

  void *AllocDataSpace(Device dev, size_t nbytes, size_t alignment, DLDataType type_hint) final {
    TVM_FFI_THROW(RuntimeError) << "MLUDeviceAPI does not allocate device memory";
    TVM_FFI_UNREACHABLE();
  }

  void FreeDataSpace(Device dev, void *ptr) final {
    TVM_FFI_THROW(RuntimeError) << "MLUDeviceAPI does not free device memory";
    TVM_FFI_UNREACHABLE();
  }

  void StreamSync(Device dev, TVMStreamHandle stream) final {}

  static MLUDeviceAPI *Global() {
    static auto *inst = new MLUDeviceAPI();
    return inst;
  }

 protected:
  void CopyDataFromTo(const void *from, size_t from_offset, void *to, size_t to_offset, size_t size,
                      Device dev_from, Device dev_to, DLDataType type_hint,
                      TVMStreamHandle stream) final {
    TVM_FFI_THROW(RuntimeError) << "MLUDeviceAPI does not copy device memory";
  }
};

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def_packed("device_api.ext_dev", [](ffi::PackedArgs args, ffi::Any *rv) {
    *rv = static_cast<void *>(MLUDeviceAPI::Global());
  });
  // The Python adapter publishes torch_mlu's current queue handle here
  // (an int64, cast through intptr_t); the launcher uses it as the
  // invoke queue -- the Triton caller-stream design.
  refl::GlobalDef().def_packed("tl.mlu.set_stream", [](ffi::PackedArgs args, ffi::Any *rv) {
    (void)rv;
    g_caller_stream.store(reinterpret_cast<void *>(
        static_cast<intptr_t>(args[0].cast<int64_t>())));
  });
}

}  // namespace runtime
}  // namespace tvm
