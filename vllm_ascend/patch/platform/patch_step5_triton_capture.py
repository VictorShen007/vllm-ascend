#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tree-side replacement for triton-ascend's ``generate_npu_wrapper_src``.

10_fix_triton (2026-10-26): the step5 graph-capture compatibility template
previously lived as a hand patch inside site-packages
``triton/backends/ascend/driver.py`` (54366B, md5 35be4d12, activated by env
``TRITON_CAPTURE_PROBE=1``). This module moves that patched function into the
vllm-ascend tree and monkey-patches the triton driver module at import time,
so no triton package file is modified.

Function body is extracted verbatim from the site-packages copy (only the
``capture_probe`` gate changed to always-on, see inline comment); the
``[TRITON_CAPTURE_PROBE]`` log tags are kept verbatim for judgeability with
the 04-09 round logs.

Call-site closure (verified 2026-10-22 prototype + 10 round recon): the
function's only call site is driver.py:186 ``_make_launcher_stub_path``
(same-module call); compiler.py only from-imports NPUUtils, so a module
attribute setattr is sufficient. Patching at patch/platform/__init__.py
top-level import happens before any triton kernel compile (H-1).

2026-11-23 (3.2.2 A/B, 我们的树): 3.2.2 上服务能起、图捕获 6/6 正常，但**第一个
真实请求必挂**（eager prefill 的 4 个 PP0 rank 全部 AIV 自旋 →
``507034 vector core timeout``，dump 里所有核停在同一 PC）。判别实验：

* eager + ``ASCEND_LAUNCH_BLOCKING=1``（同步发射）⇒ 2/2 正确；
* eager 去掉 blocking（恢复 taskqueue 异步发射）⇒ 同样挂；
* 因此与 kernel 语义无关，是 **launcher 的 syncBlockLock 生命周期**问题。

两处修复（都在生成的 launcher 源码里）：

1. **lock init 改 stream 异步**：原版非捕获期用 host 同步 ``rtMemcpy`` 初始化
   lock，taskqueue 异步发射下它不保证落在 kernel 要发射的那个 ``stream`` 上
   → kernel 读到未初始化/上一发残留的 lock（参与者计数错误）→ 自旋。
   改为 ``aclrtMemsetAsync(ptr, size, 0, size, stream)``（实测所有 kernel 的
   ``lock_init_val == 0``；非 0 时仍走原 rtMemcpy 兜底）。
2. **每 launcher 一把常驻 lock**：原版 launch 返回即 ``release_npu_tensor_handle``，
   设备端尚未执行时这块内存就可能被下一个 kernel 的 lock 复用；捕获期更早的
   版本还按 size 跨 kernel 共享同一把。改为每个 launcher 首次分配后永久保留
   （与 3.6 侧 ``/data/lyq_pypto/triton36_capfix`` 的 keepalive 同构），捕获期
   复用这把 warmup 期分配到的 lock 并照旧录 in-graph reset。

回退：``VLLM_STEP5_TRITON_CAPTURE_PATCH=0``（会在 3.2.2 上重新出现该挂死）。
"""

import os

from triton.backends.ascend import driver as _npu_driver

# triton-ascend 3.6 起 launcher 模板搬进了 ``make_launcher``（不再有
# ``generate_npu_wrapper_src``），图捕获修复改由 site-packages 侧的
# ``/data/lyq_pypto/triton36_capfix`` overlay 提供。所以本模块只在 3.2.x 上
# 生效，3.6 下整体 no-op —— 起服脚本不需要按版本分叉（用户原则：中性移植
# 默认开，``VLLM_STEP5_TRITON_CAPTURE_PATCH=0`` 回退）。
_STEP5_CAPTURE_TEMPLATE_PRESENT = hasattr(_npu_driver, "generate_npu_wrapper_src")

if _STEP5_CAPTURE_TEMPLATE_PRESENT:
    from triton.backends.ascend.driver import (  # noqa: F401
        NPUUtils,
        extract_device_print_code_from_cann,
        generate_npu_header_src,
    )
    from triton.backends.ascend.utils import (  # noqa: F401
        _is_auto_map_parallel_blocks_enabled,
        convert_sigtype_to_int,
        force_disable_ffts,
        get_ascend_arch_from_env,
        get_backend_func,
        is_ffts_supported,
    )
else:
    NPUUtils = extract_device_print_code_from_cann = generate_npu_header_src = None
    _is_auto_map_parallel_blocks_enabled = convert_sigtype_to_int = None
    force_disable_ffts = get_ascend_arch_from_env = None
    get_backend_func = is_ffts_supported = None

def generate_npu_wrapper_src(constants, signature, metadata):
    import os
    workspace_size = int(metadata.workspace_size) \
                          if hasattr(metadata, 'workspace_size') else -1
    lock_init_value = int(
        metadata.lock_init_value if hasattr(metadata, 'lock_init_value')
        else metadata.lock_init_val if hasattr(metadata, 'lock_init_val')
        else 0
    )
    lock_num = int(metadata.lock_num) \
                          if hasattr(metadata, 'lock_num') else -1
    bs_task_type = metadata.bs_task_type if hasattr(metadata, 'bs_task_type') else 0
    mix_mode = metadata.mix_mode
    compile_on_910_95 = metadata.compile_on_910_95
    parallel_mode = metadata.parallel_mode
    enable_simt = ("simt" in parallel_mode) or metadata.force_simt_only

    def _ty_to_cpp(ty):
        if ty[0] == '*':
            return "void*"
        return {
            "i1": "int32_t",
            "i8": "int8_t",
            "i16": "int16_t",
            "i32": "int32_t",
            "i64": "int64_t",
            "u1": "uint32_t",
            "u8": "uint8_t",
            "u16": "uint16_t",
            "u32": "uint32_t",
            "u64": "uint64_t",
            "fp16": "float",
            "bf16": "float",
            "fp32": "float",
            "f32": "float",
            "fp64": "double",
        }[ty]

    def _extracted_ty(ty):
        if ty[0] == '*':
            return "PyObject*"
        return {
            'i1': 'int32_t',
            'i8': 'int8_t',
            'i16': 'int16_t',
            'i32': 'int32_t',
            'i64': 'int64_t',
            'u1': 'uint32_t',
            'u8': 'uint8_t',
            'u16': 'uint16_t',
            'u32': 'uint32_t',
            'u64': 'uint64_t',
            'fp16': 'float',
            'bf16': 'float',
            'fp32': 'float',
            'f32': 'float',
            'fp64': 'double',
        }[ty]

    def _format_of(ty):
        return {
            "PyObject*": "O",
            "float": "f",
            "double": "d",
            "long": "l",
            "int8_t": "b",
            "int16_t": "h",
            "int32_t": "i",
            "int64_t": "l",
            "uint8_t": "B",
            "uint16_t": "H",
            "uint32_t": "I",
            "uint64_t": "K",
        }[ty]

    def _format_of_msprof_task_type_ratio(bs_task_type, mix_mode):
        # Default fallback based on mix_mode
        default_task_type = "MSPROF_GE_TASK_TYPE_AIV" if mix_mode == "aiv" else "MSPROF_GE_TASK_TYPE_AI_CORE"

        if not bs_task_type:
            return default_task_type, 0

        task_type_num, mix_block_dim_ratio = divmod(int(bs_task_type), 10)
        task_type_map = {
            1: "MSPROF_GE_TASK_TYPE_AIV",
            2: "MSPROF_GE_TASK_TYPE_AI_CORE",
            3: "MSPROF_GE_TASK_TYPE_MIX_AIC",
            4: "MSPROF_GE_TASK_TYPE_MIX_AIV",
        }

        task_type = task_type_map.get(task_type_num, default_task_type)
        return task_type, mix_block_dim_ratio

    arg_decls = ', '.join(f"{_ty_to_cpp(ty)} arg{i}" for i, ty in signature.items())
    """
    args:
        int gridX, gridY, gridZ;
        rtStream_t stream;
        const void *functon;
        PyObject* packed_metadata,       
        *args_expand
    """

    format = "iiiKKOOOO" + ''.join([_format_of(_extracted_ty(ty)) for ty in signature.values()])
    grid_info = {'X': 'i32', 'Y': 'i32', 'Z': 'i32'}
    # TODO: automatically check if gather load ops are used.

    arch = get_ascend_arch_from_env()
    target_support_ffts = is_ffts_supported(arch) and (not force_disable_ffts())
    enable_device_print = os.getenv(
        "TRITON_DEVICE_PRINT", 'false').lower() in ('true', '1')
    enable_taskqueue = os.getenv(
        "TRITON_ENABLE_TASKQUEUE", 'true').lower() in ('true', '1')
    # [step5 probe] capture-conditional launch: when enabled, the generated
    # launcher queries ACL model-RI capture status on the launch stream. While
    # the stream is being captured it launches inline (no taskqueue dispatch,
    # no rtStreamSynchronize) so triton kernels get recorded; in eager mode the
    # original taskqueue/sync behaviour is preserved exactly. Also logs capture
    # status transitions. Default OFF.
    # [vllm-ascend uppick 2026-10-26, 10_fix_triton] Capture-compat template is
    # ALWAYS ON in this tree-side copy. The site-packages copy keeps its
    # TRITON_CAPTURE_PROBE env gate (dormant unless set); this tree copy is the
    # active path and must not depend on that env. Non-capture (eager) launches
    # query capture status and fall through to the original behavior unchanged.
    capture_probe = True
    enable_grid_warn_print = os.getenv(
        "TRITON_GRID_WARN_PRINT", 'false').lower() in ('true', '1')
    has_auto_blockify_blacklist_op = getattr(
      metadata,
      "has_auto_blockify_blacklist_op",
      False,
    )
    enable_auto_map_parallel_blocks = (
      _is_auto_map_parallel_blocks_enabled() and not has_auto_blockify_blacklist_op
    )
    npu_utils = NPUUtils()
    num_physical_blocks = npu_utils.get_aivector_core_num(
    ) if mix_mode == "aiv" else npu_utils.get_aicore_num()
    task_type, mix_block_dim_ratio = _format_of_msprof_task_type_ratio(bs_task_type, mix_mode)
    is_mix_task_type = "true" if ("MIX" in task_type) else "false"
    LINE_CHANGE_CHAR = chr(10)  # it is \n
    alloc_success_code = 'return 1;'
    sync_lock_fail_code = 'fprintf(stderr, "Error: syncBlockLock allocation failed\\n"); return;'
    workspace_fail_code = 'fprintf(stderr, "Error: workspace allocation failed\\n"); return;'
    if capture_probe:
        lock_memcpy_block = f'''if (capture_probe_in_capture) {{
    // [step5 probe] capture: reuse the warmup-cached lock pointer (capture-side
    // allocations are pool-scoped by torch_npu and dangle after capture ends; a
    // recorded reset onto a capture-side address faults at replay as an SDMA
    // task exception). Then record a device-side memset reset into the graph so
    // every replay starts from the lock init value.
    // [step5 lock keepalive] 不再按 size 跨 kernel 共享 warmup 缓存：上面已为
    // 每个 launcher 保留了自己的一把 lock（warmup 期分配），这里直接对这把自己的
    // lock 录 in-graph reset。共享一把 lock 会在两个 kernel 并发时互相覆盖参与者
    // 计数（910B2C 实测 AIV 自旋）。
    if (step5_retained_sync_lock == nullptr) {{
      fprintf(stderr, "[TRITON_STEP5_LOCK] %s lock not retained before capture\\n", kernelName);
    }}
    if ({lock_init_value} == 0) {{
      ret = aclrtMemsetAsync(syncBlockLock_ptr, syncBlockLockSize, 0, syncBlockLockSize, stream);
      if (ret != RT_ERROR_NONE) {{
        fprintf(stderr, "[TRITON_CAPTURE_PROBE] %s aclrtMemsetAsync lock reset failed rc=%d\\n", kernelName, (int)ret);
        return {'ret' if enable_taskqueue else ''};
      }}
      static bool probe_lock_memset_logged = false;
      if (!probe_lock_memset_logged) {{
        probe_lock_memset_logged = true;
        fprintf(stderr, "[TRITON_CAPTURE_PROBE] %s lock reset recorded in-graph via aclrtMemsetAsync\\n", kernelName);
      }}
    }} else {{
      std::vector<int64_t> lockInitData({lock_num}, {lock_init_value});
      ret = rtMemcpy(
          syncBlockLock_ptr, syncBlockLockSize,
          reinterpret_cast<void *>(lockInitData.data()), syncBlockLockSize,
          RT_MEMCPY_HOST_TO_DEVICE
      );
      if (ret != RT_ERROR_NONE) {{
        return {'ret' if enable_taskqueue else ''};
      }}
    }}
}} else if ({lock_init_value} == 0) {{
    // [step5 lock init async] 非捕获期同样走 stream 异步 memset：taskqueue 异步
    // 发射时 host 同步 rtMemcpy 会插队到尚未提交的 kernel 之前，改掉上一发
    // kernel 的 lock 参与者计数 → AIV 自旋（910B2C 实测首发 prefill 即挂）。
    ret = aclrtMemsetAsync(syncBlockLock_ptr, syncBlockLockSize, 0, syncBlockLockSize, stream);
    if (ret != RT_ERROR_NONE) {{
      fprintf(stderr, "[TRITON_STEP5_LOCK] %s aclrtMemsetAsync lock init failed rc=%d\\n", kernelName, (int)ret);
      return {'ret' if enable_taskqueue else ''};
    }}
    if (!capture_probe_in_capture && syncBlockLock_ptr) {{
      std::lock_guard<std::mutex> probe_lock_guard(probe_cache_mu);
      probe_lock_cache[syncBlockLockSize] = syncBlockLock_ptr;
    }}
}} else {{
    std::vector<int64_t> lockInitData({lock_num}, {lock_init_value});
    ret = rtMemcpy(
        syncBlockLock_ptr, syncBlockLockSize,
        reinterpret_cast<void *>(lockInitData.data()), syncBlockLockSize,
        RT_MEMCPY_HOST_TO_DEVICE
    );
    if (ret != RT_ERROR_NONE) {{
      return {'ret' if enable_taskqueue else ''};
    }}
}}'''
    else:
        lock_memcpy_block = f'''std::vector<int64_t> lockInitData({lock_num}, {lock_init_value});
    ret = rtMemcpy(
        syncBlockLock_ptr, syncBlockLockSize,
        reinterpret_cast<void *>(lockInitData.data()), syncBlockLockSize,
        RT_MEMCPY_HOST_TO_DEVICE
    );
    if (ret != RT_ERROR_NONE) {{
      return {'ret' if enable_taskqueue else ''};
    }}'''

    if capture_probe:
        ws_lookup = '''  if (capture_probe_mode && capture_probe_in_capture) {
    std::lock_guard<std::mutex> probe_ws_guard(probe_cache_mu);
    auto probe_ws_it = probe_ws_cache.find(totalWorkSpaceSize);
    if (probe_ws_it != probe_ws_cache.end()) {
      workspace_addr_ptr = probe_ws_it->second;
    }
  }'''
        ws_write = '''  if (capture_probe_mode && !capture_probe_in_capture && workspace_addr_ptr) {
    std::lock_guard<std::mutex> probe_ws_guard(probe_cache_mu);
    probe_ws_cache[totalWorkSpaceSize] = workspace_addr_ptr;
  }'''
    else:
        ws_lookup = ''
        ws_write = ''
    workspace_block = f'''
  uint64_t totalWorkSpaceSize = {workspace_size} * blockNum4Workspace;
  {get_backend_func("allocate_memory", "totalWorkSpaceSize", "stream")}
  if (!workspace_addr_ptr) {{
    {workspace_fail_code}
  }}
  '''
    launch_signature_items = [(i, ty) for i, ty in signature.items() if i not in constants]
    launch_arg_count = len(launch_signature_items)
    launch_arg_ptrs = ', '.join(
        f'static_cast<const void*>(&arg{i})' for i, ty in launch_signature_items
    )
    launch_arg_sizes = ', '.join(
        f'sizeof({_ty_to_cpp(ty)})' for i, ty in launch_signature_items
    )

    npu_utils_so_path = NPUUtils().get_so_path()
    cpp_npu_utils_dlopen = f"""
typedef void* (*triton_allocate_workspace_legacy_t)(uint64_t);
typedef void* (*triton_allocate_sync_block_lock_t)(uint64_t, void*, void**);
typedef void  (*triton_async_launch_t)(void*, const char*);
typedef void  (*triton_release_retained_tensor_t)(void*);

static triton_allocate_workspace_legacy_t g_allocate_workspace_legacy = nullptr;
static triton_allocate_sync_block_lock_t g_allocate_sync_block_lock = nullptr;
static triton_async_launch_t g_async_launch = nullptr;
static triton_release_retained_tensor_t g_release_retained_tensor = nullptr;

static bool npu_utils_ready() {{
    return g_allocate_workspace_legacy &&
           g_allocate_sync_block_lock &&
           g_async_launch &&
           g_release_retained_tensor;
}}

static void init_npu_utils() {{
    if (npu_utils_ready()) return;
    const char* so_path = "{npu_utils_so_path}";
    void* handle = dlopen(so_path, RTLD_LAZY);
    if (!handle) {{
        fprintf(stderr, "Error: dlopen %s failed: %s\\n", so_path, dlerror());
        return;
    }}
    g_allocate_workspace_legacy = (triton_allocate_workspace_legacy_t)dlsym(handle, "triton_allocate_workspace_legacy");
    g_allocate_sync_block_lock = (triton_allocate_sync_block_lock_t)dlsym(handle, "triton_allocate_sync_block_lock");
    g_async_launch = (triton_async_launch_t)dlsym(handle, "triton_async_launch");
    g_release_retained_tensor = (triton_release_retained_tensor_t)dlsym(handle, "triton_release_retained_tensor");
}}

static void release_npu_tensor_handle(void* handle) {{
    if (!handle) return;
    if (!g_release_retained_tensor) {{
        fprintf(stderr, "Error: triton_release_retained_tensor is unavailable\\n");
        return;
    }}
    g_release_retained_tensor(handle);
}}
"""

    # Full-TA tile/strided coalescing: the compiler recorded a coalesce factor H
    # and the program-id/grid axis it applies to. Each program now covers H tiles
    # along that axis, so the host shrinks the matching grid dim by H here (the
    # equivalent of what bishengir AutoBlockify used to do via hacc.coalesce_factor;
    # bishengir no longer touches it). The division is unconditional and mirrors the
    # old integer division -- the kernel rewrite assumes grid[axis] % H == 0.
    coalesce_factor = int(getattr(metadata, "coalesce_factor", 1) or 1)
    coalesce_axis = int(getattr(metadata, "coalesce_axis", -1))
    if coalesce_factor > 1 and coalesce_axis in (0, 1, 2):
        _coalesce_grid_var = {0: "gridX", 1: "gridY", 2: "gridZ"}[coalesce_axis]
        coalesce_grid_div = (
            f"// coalescing: each program covers {coalesce_factor} tiles along "
            f"axis {coalesce_axis}; shrink that grid dim.\n"
            f"  {_coalesce_grid_var} = {_coalesce_grid_var} / {coalesce_factor};"
        )
    else:
        coalesce_grid_div = ""

    cpp_device_pointer = """
typedef struct _DevicePtrInfo {
  void *dev_ptr;
  bool valid;
} DevicePtrInfo;

static inline DevicePtrInfo getPointer(PyObject *obj, int idx) {
  DevicePtrInfo ptr_info;
  ptr_info.dev_ptr = 0;
  ptr_info.valid = true;
  if (PyLong_Check(obj)) {
    ptr_info.dev_ptr = reinterpret_cast<void *>(PyLong_AsUnsignedLongLong(obj));
    return ptr_info;
  }
  if (obj == Py_None) {
    // valid nullptr
    return ptr_info;
  }
  // Cache the interned "data_ptr" key once instead of rebuilding a temporary
  // PyUnicode on every call. Function-local static init is thread-safe in C++11
  // and the GIL is held here, so the one-time init is safe.
  static PyObject *data_ptr_str = PyUnicode_InternFromString("data_ptr");
  PyObject *ptr = PyObject_GetAttr(obj, data_ptr_str);
  if(ptr){
    PyObject *empty_tuple = PyTuple_New(0);
    PyObject *ret = PyObject_Call(ptr, empty_tuple, NULL);
    Py_DECREF(empty_tuple);
    Py_DECREF(ptr);
    if (!PyLong_Check(ret)) {
      PyErr_SetString(PyExc_TypeError, "data_ptr method of Pointer object must return 64-bit int");
      ptr_info.valid = false;
      return ptr_info;
    }
    ptr_info.dev_ptr = reinterpret_cast<void *>(PyLong_AsUnsignedLongLong(ret));
    if(!ptr_info.dev_ptr)
      return ptr_info;
        aclrtPtrAttributes attributes;
        aclError status = aclrtPointerGetAttributes(ptr_info.dev_ptr, &attributes);

        if (status == ACL_SUCCESS) {
          if (attributes.location.type != ACL_MEM_LOCATION_TYPE_DEVICE && attributes.location.type != 4) {
            Py_DECREF(ret);
            PyErr_Format(PyExc_ValueError,
                         "Pointer argument (at %d) cannot be accessed from Triton (cpu tensor?)", idx);
            ptr_info.valid = false;
            return ptr_info;
          }
        } else {
          Py_DECREF(ret);
          PyErr_Format(PyExc_RuntimeError,
                       "Failed to query pointer attributes at argument %d. "
                       "Error code: %d. This may indicate invalid memory address "
                       "or NPU device error.",
                       idx, status);
          ptr_info.valid = false;
          return ptr_info;
        }
    Py_DECREF(ret);
    return ptr_info;
  }
  PyErr_SetString(PyExc_TypeError, "Pointer argument must be either uint64 or have data_ptr method");
  ptr_info.valid = false;
  return ptr_info;
}
"""

    cpp_msprof_extern = """
extern "C" {
  typedef int (* callback)(unsigned int type, void* data, unsigned int len);
  extern int MsprofReportApi(unsigned int  agingFlag, const MsprofApi *api);
  extern unsigned long int  MsprofSysCycleTime();
  extern int MsprofRegisterCallback(unsigned int moduleId, callback handle);
  static unsigned int __MsprofFlagL0  = 0;
  static unsigned int __MsprofFlagL1  = 0;

  int ProfCtrlHandle(unsigned int CtrlType, void* CtrlData, unsigned int DataLen) {
    if ((CtrlData == nullptr) || (DataLen == 0U)) {
      return 1;
    }

    if (CtrlType == 1) {
      MsprofCommandHandle* handle = (MsprofCommandHandle *)(CtrlData);
      if (handle->type >= 6)  // 6 is not used here
        return 1;
      if (handle->type == 1) {  // init - 0  , start - 1
        __MsprofFlagL0 = ((0x00000800ULL & handle->profSwitch) == 0x00000800ULL) ? 1 : 0;
        __MsprofFlagL1 = ((0x00000002ULL & handle->profSwitch) == 0x00000002ULL) ? 1 : 0;
      }
    }
    return 0;
  }
}
"""

    cpp_msprof_callback = """
  MsprofRegisterCallback(8, ProfCtrlHandle);      // 8 - CCE defined in msprof headerfile slog.h
"""

    cpp_msprof_call_before_launch = """
    unsigned long int beginTime = 0;
    unsigned long int endTime = 0;
    unsigned long int opNameHashID = 0;
    unsigned int threadId = 0;
    char* _kernelName = const_cast<char*>(name.c_str());
    size_t length = name.length();
    if (__MsprofFlagL0 || __MsprofFlagL1)
    {
      beginTime = MsprofSysCycleTime();
    }
"""

    cpp_msprof_call_after_launch = f"""
    if (__MsprofFlagL0 || __MsprofFlagL1)
    {{
      endTime = MsprofSysCycleTime();
      opNameHashID = MsprofGetHashId(_kernelName, length);
      threadId = (unsigned int)(syscall(SYS_gettid));
      MsprofApi info;
      info.level = MSPROF_REPORT_NODE_LEVEL;
      info.magicNumber = 0x5a5a;      //MSPROF_REPORT_DATA_MAGIC_NUM
      info.type = MSPROF_REPORT_NODE_LAUNCH_TYPE;
      info.threadId = threadId;
      info.reserve = 0;
      info.beginTime = beginTime;
      info.endTime = endTime;
      info.itemId = opNameHashID;
      MsprofReportApi(false, &info);
    }}
    if (__MsprofFlagL1)
    {{
      MsprofCompactInfo nodeBasicInfo;
      nodeBasicInfo.level = MSPROF_REPORT_NODE_LEVEL;
      nodeBasicInfo.magicNumber = 0x5a5a;      //MSPROF_REPORT_DATA_MAGIC_NUM
      nodeBasicInfo.type = MSPROF_REPORT_NODE_BASIC_INFO_TYPE;
      nodeBasicInfo.threadId = threadId;
      nodeBasicInfo.timeStamp = endTime;
      nodeBasicInfo.data.nodeBasicInfo.opName = opNameHashID;
      nodeBasicInfo.data.nodeBasicInfo.opType = opNameHashID;
      nodeBasicInfo.data.nodeBasicInfo.taskType = {task_type};
      nodeBasicInfo.data.nodeBasicInfo.blockDim = nodeBasicBlockDim;
      MsprofReportCompactInfo(0, static_cast<void *>(&nodeBasicInfo), sizeof(MsprofCompactInfo));

      // 'mix' kernel need to report the ctxID
      if ({is_mix_task_type} > 0) {{
        MsprofAdditionalInfo info;
        info.level = MSPROF_REPORT_NODE_LEVEL;
        info.type = MSPROF_REPORT_NODE_CONTEXT_ID_INFO_TYPE;
        info.threadId = threadId;
        info.timeStamp = endTime;
        MsprofContextIdInfo ctxId;
        ctxId.opName = opNameHashID;
        ctxId.ctxIdNum = 1;
        for (uint32_t i = 0; i < ctxId.ctxIdNum; i++) {{
          ctxId.ctxIds[i] = i;
        }}
        size_t copyLen = sizeof(MsprofContextIdInfo);
        if (copyLen > MSPROF_ADDTIONAL_INFO_DATA_LENGTH) {{
          copyLen = MSPROF_ADDTIONAL_INFO_DATA_LENGTH;
        }}
        memcpy(info.data, &ctxId, copyLen);
        MsprofReportAdditionalInfo(false, static_cast<void *>(&info), sizeof(MsprofAdditionalInfo));
      }}

      // Report tensor info
      int max_tensors_num = tensorShapes.size() < MSPROF_GE_TENSOR_DATA_NUM ? tensorShapes.size() : MSPROF_GE_TENSOR_DATA_NUM;
      MsprofAdditionalInfo tensorInfo;
      tensorInfo.level = MSPROF_REPORT_NODE_LEVEL;
      tensorInfo.type = MSPROF_REPORT_NODE_TENSOR_INFO_TYPE;
      tensorInfo.threadId = threadId;
      tensorInfo.timeStamp = endTime;
      auto profTensorData = reinterpret_cast<MsprofTensorInfo *>(tensorInfo.data);
      profTensorData->opName = opNameHashID;
      int tensorCount = 0;
      int dataTypes[MSPROF_GE_TENSOR_DATA_NUM];
      if (tensorShapes.size() > 0) {{
        {LINE_CHANGE_CHAR.join(
          f'dataTypes[{i}] = {convert_sigtype_to_int(ty[1:])};'
          for i, ty in signature.items()
          if ty.startswith("*") and i < 5
        )}
      }}
      for (int i = 0; i < tensorShapes.size() && tensorCount < MSPROF_GE_TENSOR_DATA_NUM; i++) {{
        auto fillTensorData = [&](int index, int tensorType) {{
          profTensorData->tensorData[index].tensorType = tensorType;
          profTensorData->tensorData[index].format = 2; // GeDataFormat: ND = 2
          profTensorData->tensorData[index].dataType = dataTypes[i];
          int nDim = tensorShapes[i].size();
          nDim = nDim < MSPROF_GE_TENSOR_DATA_SHAPE_LEN ? nDim : MSPROF_GE_TENSOR_DATA_SHAPE_LEN;
          for (int j = 0; j < nDim; j++) {{
            profTensorData->tensorData[index].shape[j] = tensorShapes[i][j];
          }}
          for (int j = nDim; j < MSPROF_GE_TENSOR_DATA_SHAPE_LEN; j++) {{
            profTensorData->tensorData[index].shape[j] = 0;
          }}
        }};
        int tensorType = (i < tensorKinds.size()) ? tensorKinds[i] : 0;  // DeFault tensor type is input
        if (tensorType == TENSOR_KIND_INPUT || tensorType == TENSOR_KIND_INPUT_OUTPUT) {{
          fillTensorData(tensorCount, MSPROF_GE_TENSOR_TYPE_INPUT);
          tensorCount++;
        }}
        if ((tensorType == TENSOR_KIND_OUTPUT || tensorType == TENSOR_KIND_INPUT_OUTPUT) && tensorCount < MSPROF_GE_TENSOR_DATA_NUM){{
          fillTensorData(tensorCount, MSPROF_GE_TENSOR_TYPE_OUTPUT);
          tensorCount++;
        }}
      }}
      profTensorData->tensorNum = tensorCount;
      MsprofReportAdditionalInfo(false, static_cast<void *>(&tensorInfo), sizeof(MsprofAdditionalInfo));
    }}
"""

    cpp_kernel_launch = f"""
    ret = rtKernelLaunch(func, blockNum, static_cast<void*>(launch_args.data()), launch_args.size(), NULL, stream);
"""
    if compile_on_910_95 and enable_simt:
        cpp_kernel_launch = f"""
    rtArgsEx_t argsInfo = {{}};
    argsInfo.args = static_cast<void*>(launch_args.data());
    argsInfo.argsSize = launch_args.size();
    rtTaskCfgInfo_t cfgInfo = {{}};
    cfgInfo.localMemorySize = {metadata.shared_mem_dynamic_size};
    ret = rtKernelLaunchWithFlagV2(func, blockNum, &argsInfo, NULL, stream, 0, &cfgInfo);
"""
    cpp_kernel_launch_local = f"""
    ret = rtKernelLaunch(func, blockNum, static_cast<void*>(&args), sizeof(args), NULL, stream);
"""
    if compile_on_910_95 and enable_simt:
        cpp_kernel_launch_local = f"""
    rtArgsEx_t argsInfo = {{}};
    argsInfo.args = static_cast<void*>(&args);
    argsInfo.argsSize = sizeof(args);
    rtTaskCfgInfo_t cfgInfo = {{}};
    cfgInfo.localMemorySize = {metadata.shared_mem_dynamic_size};
    ret = rtKernelLaunchWithFlagV2(func, blockNum, &argsInfo, NULL, stream, 0, &cfgInfo);
"""

    npu_headers = generate_npu_header_src()

    return f"""
{npu_headers}{'#include <map>\n#include <mutex>\n' if capture_probe else ''}
{'#define __CCE_ENABLE_PRINT__' if enable_device_print else ''}
{extract_device_print_code_from_cann() if enable_device_print else ''}
#define PY_SSIZE_T_CLEAN
{'#define ENABLE_GRID_WARN_PRINT' if enable_grid_warn_print else ''}
#define TENSOR_KIND_INPUT 0
#define TENSOR_KIND_OUTPUT 1
#define TENSOR_KIND_INPUT_OUTPUT 2

{cpp_msprof_extern}

{cpp_npu_utils_dlopen}

{cpp_device_pointer}

static inline size_t _align_launch_offset(size_t offset, size_t alignment) {{
  return (offset + alignment - 1) & ~(alignment - 1);
}}

extern "C" {{
void triton_launch_kernel(
    const char* kernelName, const void* func, rtStream_t stream,
    int gridX, int gridY, int gridZ,
    const int64_t* shapes_data, const int* shape_dims, int num_tensors,
    const int* tensor_kinds,
    const void* const* kernel_args, const size_t* arg_sizes, int num_args) {{
  std::vector<std::vector<int64_t>> tensorShapes;
  if (shapes_data != nullptr && shape_dims != nullptr) {{
    int shapes_idx = 0;
    for (int tensor_idx = 0; tensor_idx < num_tensors; ++tensor_idx) {{
      std::vector<int64_t> tensorShape;
      for (int dim_idx = 0; dim_idx < shape_dims[tensor_idx]; ++dim_idx) {{
        tensorShape.push_back(shapes_data[shapes_idx++]);
      }}
      tensorShapes.push_back(tensorShape);
    }}
  }}
  std::vector<int> tensorKinds;
  if (tensor_kinds != nullptr && num_tensors > 0) {{
    tensorKinds.assign(tensor_kinds, tensor_kinds + num_tensors);
  }}
  if (num_args > 0 && (kernel_args == nullptr || arg_sizes == nullptr)) {{
    return;
  }}
  std::vector<size_t> launch_arg_sizes;
  launch_arg_sizes.reserve(num_args);
  std::vector<std::vector<char>> copied_kernel_args;
  copied_kernel_args.reserve(num_args);
  for (int arg_idx = 0; arg_idx < num_args; ++arg_idx) {{
    launch_arg_sizes.push_back(arg_sizes[arg_idx]);
    copied_kernel_args.emplace_back(arg_sizes[arg_idx]);
    memcpy(copied_kernel_args.back().data(), kernel_args[arg_idx], arg_sizes[arg_idx]);
  }}

  // only 1D parallelization is supported for NPU
  // Pointer type becomes flattend 1-D Memref tuple: base_ptr, data_ptr, offset, shape, stride
  // base_ptr offset shape and stride are not used, arbitrarily set for now
  std::string name = "";
  name.append(kernelName);
  void *workspace_addr_ptr = NULL;
  {coalesce_grid_div}
  uint32_t blockNum4Workspace = gridX * gridY * gridZ;
  {get_backend_func("pre_launch", True)}
  {f'''
  uint64_t totalWorkSpaceSize = {workspace_size} * blockNum4Workspace;
  {get_backend_func("allocate_memory", "totalWorkSpaceSize", "stream")}
  if (!workspace_addr_ptr) {{
    {workspace_fail_code}
  }}
  ''' if workspace_size > 0 else ''}
  {'std::function<rtError_t()> launch_call = [=]() -> rtError_t' if enable_taskqueue else ''} {{
    {get_backend_func("pre_launch", False)}
    uint32_t blockNum = gridX * gridY * gridZ;

    #ifdef ENABLE_GRID_WARN_PRINT
      static bool warned = false;
      if (!warned && blockNum > (uint32_t){num_physical_blocks}) {{
        printf("WARNING: Grid %u > physical limit {num_physical_blocks}, performance maybe reduced.\\n",blockNum);
        warned = true;
    }}
    #endif
    {'blockNum = std::min(blockNum, (uint32_t)' + str(num_physical_blocks) + ');' if enable_auto_map_parallel_blocks else ''}
    // set mixBlockNumRation for nodeBasicBlockDim for msprof report
    uint32_t mixBlockNumRation = {mix_block_dim_ratio};
    uint32_t nodeBasicBlockDim = (mixBlockNumRation << 16) + blockNum;

    {'cce::internal::DebugTunnelData *DTData = cce::internal::DebugTunnel::Open(blockNum);' if enable_device_print else ''}
    rtError_t ret = RT_ERROR_NONE;
    {'void *ffts_addr = NULL; uint32_t ffts_len; ret = rtGetC2cCtrlAddr((uint64_t*)&ffts_addr, &ffts_len);' if target_support_ffts else ''}
    {'if (ret != RT_ERROR_NONE) return ret;' if (target_support_ffts and enable_taskqueue) else 'if (ret != RT_ERROR_NONE) return;' if (target_support_ffts and (not enable_taskqueue)) else ''}
    // stub argument for workspace
    void *syncBlockLock_ptr = NULL;
    void *syncBlockLock_handle = NULL;
    uint16_t ModuleId = 0;
    {f'''
    uint64_t syncBlockLockSize = {lock_num} * sizeof(int64_t);
    static void *step5_retained_sync_lock = nullptr;
    static uint64_t step5_retained_sync_lock_size = 0;
    if (step5_retained_sync_lock != nullptr && step5_retained_sync_lock_size == syncBlockLockSize) {{
      syncBlockLock_ptr = step5_retained_sync_lock;
    }} else {{
      {get_backend_func("allocate_sync_block_lock", "syncBlockLockSize", "stream")}
      // [step5 lock keepalive] 3.2.x 原版在 launcher 返回时立刻 release handle。
      // taskqueue 默认开启（g_async_launch 异步发射）时设备端还没执行，同一块
      // 内存会被下一个 kernel 的 lock 复用 → 参与者计数被覆盖 → AIV 自旋
      // （910B2C 实测：首个 prefill 即 507034 vector core timeout）。
      // 这里改为「每个 launcher 首次分配后永久保留、每 kernel 一把」，捕获期也
      // 复用这把 warmup 期分配到的 lock（不在 capture 窗口内分配），与 3.6 侧
      // triton36_capfix 的 keepalive 修法同构。
      if (syncBlockLock_ptr) {{
        step5_retained_sync_lock = syncBlockLock_ptr;
        step5_retained_sync_lock_size = syncBlockLockSize;
      }}
    }}
    if (!syncBlockLock_ptr) {{
      {alloc_success_code if enable_taskqueue else sync_lock_fail_code}
    }}
    if ({lock_init_value} == 0) {{
      // [step5 lock init async] taskqueue 异步发射下，host 同步 rtMemcpy 不在
      // stream 序里，会插队到尚未提交的 kernel 之前 → 改掉上一发 kernel 的
      // 参与者计数 → AIV 自旋。改用 stream 上的异步 memset，保证先于本 kernel、
      // 晚于此前所有 enqueue。
      ret = aclrtMemsetAsync(syncBlockLock_ptr, syncBlockLockSize, 0, syncBlockLockSize, stream);
      if (ret != RT_ERROR_NONE) {{
        fprintf(stderr, "[TRITON_STEP5_LOCK] %s aclrtMemsetAsync lock init failed rc=%d\\n", kernelName, (int)ret);
        return {'ret' if enable_taskqueue else ''};
      }}
    }} else {{
      std::vector<int64_t> lockInitData({lock_num}, {lock_init_value});
      ret = rtMemcpy(
          syncBlockLock_ptr, syncBlockLockSize,
          reinterpret_cast<void *>(lockInitData.data()), syncBlockLockSize,
          RT_MEMCPY_HOST_TO_DEVICE
      );
      if (ret != RT_ERROR_NONE) {{
        return {'ret' if enable_taskqueue else ''};
      }}
    }}
    ''' if lock_num > 0 else ''}
    {'if (ret != RT_ERROR_NONE) return ret;' if (workspace_size > 0 and enable_taskqueue) else 'if (ret != RT_ERROR_NONE) return;' if (workspace_size > 0 and not enable_taskqueue) else ''}

    size_t args_offset = 0;
    auto reserve_slot = [&](size_t size, size_t alignment) -> size_t {{
      args_offset = _align_launch_offset(args_offset, alignment);
      size_t current_offset = args_offset;
      args_offset += size;
      return current_offset;
    }};
    {'size_t ffts_offset = reserve_slot(sizeof(void*), 8);' if target_support_ffts else ''}
    {'size_t sync_block_lock_offset = reserve_slot(sizeof(void*), 8);' if not metadata.force_simt_only else ''}
    {'size_t workspace_offset = reserve_slot(sizeof(void*), 8);' if not metadata.force_simt_only else ''}
    size_t kernel_args_offset = args_offset;
    for (int arg_idx = 0; arg_idx < num_args; ++arg_idx) {{
      size_t alignment = launch_arg_sizes[arg_idx] >= 8 ? 8 : (launch_arg_sizes[arg_idx] >= 4 ? 4 : 1);
      args_offset = _align_launch_offset(args_offset, alignment);
      args_offset += launch_arg_sizes[arg_idx];
    }}
    size_t grid_offset = reserve_slot(sizeof(int32_t), 4);
    reserve_slot(sizeof(int32_t), 4);
    reserve_slot(sizeof(int32_t), 4);
    {'size_t dtdata_offset = reserve_slot(sizeof(void*), 8);' if enable_device_print else ''}
    size_t total_size = args_offset;

    std::vector<char> launch_args(total_size, 0);
    {'memcpy(launch_args.data() + ffts_offset, &ffts_addr, sizeof(void*));' if target_support_ffts else ''}
    {f'memcpy(launch_args.data() + sync_block_lock_offset, &syncBlockLock_ptr, sizeof(void*));' if not metadata.force_simt_only else ''}
    {f'memcpy(launch_args.data() + workspace_offset, &workspace_addr_ptr, sizeof(void*));' if not metadata.force_simt_only else ''}
    size_t kernel_arg_offset = kernel_args_offset;
    for (int arg_idx = 0; arg_idx < num_args; ++arg_idx) {{
      size_t alignment = launch_arg_sizes[arg_idx] >= 8 ? 8 : (launch_arg_sizes[arg_idx] >= 4 ? 4 : 1);
      kernel_arg_offset = _align_launch_offset(kernel_arg_offset, alignment);
      memcpy(launch_args.data() + kernel_arg_offset, copied_kernel_args[arg_idx].data(), launch_arg_sizes[arg_idx]);
      kernel_arg_offset += launch_arg_sizes[arg_idx];
    }}
    memcpy(launch_args.data() + grid_offset, &gridX, sizeof(int32_t));
    memcpy(launch_args.data() + grid_offset + sizeof(int32_t), &gridY, sizeof(int32_t));
    memcpy(launch_args.data() + grid_offset + 2 * sizeof(int32_t), &gridZ, sizeof(int32_t));
    {'memcpy(launch_args.data() + dtdata_offset, &DTData, sizeof(void*));' if enable_device_print else ''}

    {cpp_msprof_call_before_launch}
    {cpp_kernel_launch}
    {'void *&stream_ref = const_cast<void*&>(stream);' if enable_device_print else ''}
    {'cce::internal::DebugTunnel::Close(DTData, stream_ref);' if enable_device_print else ''}
    {cpp_msprof_call_after_launch}
    {'return ret;' if enable_taskqueue else 'ret = rtStreamSynchronize(stream);'}
   }};
   {f'''{get_backend_func("async_launch", "launch_call") if enable_taskqueue else ''}'''}
  return;
}}
}} // extern "C"

static void _launch(const char* kernelName, const void* func, rtStream_t stream, int gridX, int gridY, int gridZ, std::vector<std::vector<int64_t>> &tensorShapes, std::vector<int> &tensorKinds{', ' + arg_decls if len(signature) > 0 else ''}) {{
  // Keep Python launcher on the stable local packing path.
  std::string name = "";
  name.append(kernelName);
  void *workspace_addr_ptr = NULL;{'\n  const bool capture_probe_mode = true;\n  bool capture_probe_in_capture = false;\n  static std::mutex probe_cache_mu;\n  static std::map<uint64_t, void*> probe_ws_cache;\n  static std::map<uint64_t, void*> probe_lock_cache;\n  if (capture_probe_mode) {\n    // [step5 probe] query capture status on the launch stream; reliable under\n    // GLOBAL capture (verified on 910B2C: ACTIVE while torch.npu.graph capture runs).\n    aclmdlRICaptureStatus probe_status = ACL_MODEL_RI_CAPTURE_STATUS_NONE;\n    aclmdlRI probe_model = nullptr;\n    if (aclmdlRICaptureGetInfo(stream, &probe_status, &probe_model) == ACL_SUCCESS) {\n      capture_probe_in_capture = (probe_status == ACL_MODEL_RI_CAPTURE_STATUS_ACTIVE);\n      static int probe_last_status = -1;\n      if ((int)probe_status != probe_last_status) {\n        probe_last_status = (int)probe_status;\n        fprintf(stderr, \"[TRITON_CAPTURE_PROBE] %s stream capture status -> %d\\n", kernelName, (int)probe_status);\n      }\n    } else {\n      fprintf(stderr, \"[TRITON_CAPTURE_PROBE] %s aclmdlRICaptureGetInfo failed\\n", kernelName);\n    }\n  }' if capture_probe else ''}
  {coalesce_grid_div}
  uint32_t blockNum4Workspace = gridX * gridY * gridZ;
  {get_backend_func("pre_launch", True)}
  {workspace_block if workspace_size > 0 else ''}
  {'std::function<rtError_t()> launch_call = [=]() -> rtError_t' if enable_taskqueue else ''} {{
    {get_backend_func("pre_launch", False)}
    uint32_t blockNum = gridX * gridY * gridZ;

    #ifdef ENABLE_GRID_WARN_PRINT
      static bool warned = false;
      if (!warned && blockNum > (uint32_t){num_physical_blocks}) {{
        printf("WARNING: Grid %u > physical limit {num_physical_blocks}, performance maybe reduced.\\n",blockNum);
        warned = true;
    }}
    #endif
    {'blockNum = std::min(blockNum, (uint32_t)' + str(num_physical_blocks) + ');' if enable_auto_map_parallel_blocks else ''}
    uint32_t mixBlockNumRation = {mix_block_dim_ratio};
    uint32_t nodeBasicBlockDim = (mixBlockNumRation << 16) + blockNum;

    {'cce::internal::DebugTunnelData *DTData = cce::internal::DebugTunnel::Open(blockNum);' if enable_device_print else ''}
    rtError_t ret = RT_ERROR_NONE;
    {'void *ffts_addr = NULL; uint32_t ffts_len; ret = rtGetC2cCtrlAddr((uint64_t*)&ffts_addr, &ffts_len);' if target_support_ffts else ''}
    {'if (ret != RT_ERROR_NONE) return ret;' if (target_support_ffts and enable_taskqueue) else 'if (ret != RT_ERROR_NONE) return;' if (target_support_ffts and (not enable_taskqueue)) else ''}
    void *syncBlockLock_ptr = NULL;
    void *syncBlockLock_handle = NULL;
    uint16_t ModuleId = 0;
    {f'''
    uint64_t syncBlockLockSize = {lock_num} * sizeof(int64_t);
    static void *step5_retained_sync_lock = nullptr;
    static uint64_t step5_retained_sync_lock_size = 0;
    if (step5_retained_sync_lock != nullptr && step5_retained_sync_lock_size == syncBlockLockSize) {{
      syncBlockLock_ptr = step5_retained_sync_lock;
    }} else {{
      {get_backend_func("allocate_sync_block_lock", "syncBlockLockSize", "stream")}
      // [step5 lock keepalive] 3.2.x 原版在 launcher 返回时立刻 release handle。
      // taskqueue 默认开启（g_async_launch 异步发射）时设备端还没执行，同一块
      // 内存会被下一个 kernel 的 lock 复用 → 参与者计数被覆盖 → AIV 自旋
      // （910B2C 实测：首个 prefill 即 507034 vector core timeout）。
      // 这里改为「每个 launcher 首次分配后永久保留、每 kernel 一把」，捕获期也
      // 复用这把 warmup 期分配到的 lock（不在 capture 窗口内分配），与 3.6 侧
      // triton36_capfix 的 keepalive 修法同构。
      if (syncBlockLock_ptr) {{
        step5_retained_sync_lock = syncBlockLock_ptr;
        step5_retained_sync_lock_size = syncBlockLockSize;
      }}
    }}
    if (!syncBlockLock_ptr) {{
      {alloc_success_code if enable_taskqueue else sync_lock_fail_code}
    }}
    {lock_memcpy_block}
    ''' if lock_num > 0 else ''}
    {'if (ret != RT_ERROR_NONE) return ret;' if (workspace_size > 0 and enable_taskqueue) else 'if (ret != RT_ERROR_NONE) return;' if (workspace_size > 0 and not enable_taskqueue) else ''}
    struct __attribute__((packed)) {{
      {'void* ffts_addr __attribute__((aligned(8)));' if target_support_ffts else ''}
      {'void* syncBlockLock __attribute__((aligned(8)));' if not metadata.force_simt_only else ''}
      {'void* workspace_addr __attribute__((aligned(8)));' if not metadata.force_simt_only else ''}
      {' '.join(f'{_ty_to_cpp(ty)} arg{i} __attribute__((aligned({4 if ty[0] != "*" and ty[-2:] != "64" else 8})));' for i, ty in signature.items() if i not in constants)}
      {' '.join(f'{_ty_to_cpp(ty)} grid{mark} __attribute__((aligned(4)));' for mark, ty in grid_info.items())}
      {'void* DTData __attribute__((aligned(8)));' if enable_device_print else ''}
    }} args = {{
      {'static_cast<void*>(ffts_addr),' if target_support_ffts else ''}
      {('static_cast<void*>(syncBlockLock_ptr),' if lock_num > 0 else 'nullptr,') if not metadata.force_simt_only else ''}
      {('static_cast<void*>(workspace_addr_ptr),' if workspace_size > 0 else 'nullptr,') if not metadata.force_simt_only else ''}
      {(lambda _rt: (', '.join(_rt) + ',') if _rt else '')(
        [f'static_cast<{_ty_to_cpp(ty)}>(arg{i})' for i, ty in signature.items() if i not in constants]
      )}
      {', '.join(f'static_cast<{_ty_to_cpp(ty)}>(grid{mark})' for mark, ty in grid_info.items())}
      {', static_cast<void*>(DTData)' if enable_device_print else ''}
    }};
    {cpp_msprof_call_before_launch}
    {cpp_kernel_launch_local}
    {'void *&stream_ref = const_cast<void*&>(stream);' if enable_device_print else ''}
    {'cce::internal::DebugTunnel::Close(DTData, stream_ref);' if enable_device_print else ''}
    {cpp_msprof_call_after_launch}
    {'return ret;' if enable_taskqueue else ('if (!capture_probe_in_capture) { ret = rtStreamSynchronize(stream); }' if capture_probe else 'ret = rtStreamSynchronize(stream);')}
   }};
   {f'''if (capture_probe_in_capture) {{ launch_call(); }} else {{ {get_backend_func("async_launch", "launch_call")} }}''' if (enable_taskqueue and capture_probe) else f'''{get_backend_func("async_launch", "launch_call") if enable_taskqueue else ''}'''}
  return;
}}

// Extract tensor shape from PyObject
static std::vector<int64_t> _get_tensor_shape(PyObject *tensor) {{
  std::vector<int64_t> shape;

  // Early return if tensor is None or null
  if (!tensor || tensor == Py_None) {{
    return shape;
  }}

  // Calling tensor.size()
  PyObject* size_result = PyObject_CallMethod(tensor, "size", NULL);
  if (!size_result) {{
    return shape;
  }}
  // Using PySequence_Fast to improve access efficiency
  PyObject* seq = PySequence_Fast(size_result, "Expected a sequence from tensor.size()");
  if (seq) {{
    Py_ssize_t len = PySequence_Fast_GET_SIZE(seq);
    PyObject** items = PySequence_Fast_ITEMS(seq);
    for (Py_ssize_t i = 0; i < len; ++i) {{
      PyObject* dim = items[i];
      if (PyLong_Check(dim)) {{
        shape.push_back(PyLong_AsLong(dim));
      }}
    }}
  }}
  Py_DECREF(seq);
  Py_DECREF(size_result);
  return shape;
}}

static PyObject* launch(PyObject* self, PyObject* args) {{
  int gridX, gridY, gridZ;
  rtStream_t stream;
  const void *function;
  PyObject *packedMetadata = NULL;
  PyObject *launch_metadata = NULL;
  PyObject *launch_enter_hook = NULL;
  PyObject *launch_exit_hook = NULL;
  std::vector<std::vector<int64_t>> tensorShapes;
  {' '.join([f"{_extracted_ty(ty)} _arg{i}; " for i, ty in signature.items()])}
  if(!PyArg_ParseTuple(
      args, \"{format}\",
      &gridX, &gridY, &gridZ, &stream, &function,
      &packedMetadata, &launch_metadata, &launch_enter_hook, &launch_exit_hook
      {', ' + ', '.join(f"&_arg{i}" for i, ty in signature.items()) if len(signature) > 0 else ''}
      )
    ) {{
    return NULL;
  }}
  if (__MsprofFlagL1)
  {{
    {
      LINE_CHANGE_CHAR.join(
        f"{{ auto tmp = _get_tensor_shape(_arg{i}); if (!tmp.empty()) tensorShapes.push_back(tmp); }}"
        for i, ty in signature.items() if ty[0] == "*"
      )
    }
  }}

  if (launch_enter_hook != Py_None){{
    PyObject* args = Py_BuildValue("(O)", launch_metadata);
    PyObject* ret = PyObject_CallObject(launch_enter_hook, args);
    Py_DECREF(args);
    if (!ret)
      return NULL;
  }}


  // get kernel_name
  PyObject *kernelNameObj = PyDict_GetItemString(packedMetadata, "kernel_name");
  const char *kernelName = PyUnicode_AsUTF8(kernelNameObj);
  // get tensor_kinds
  std::vector<int> tensorKinds;
  PyObject *tensorKindList = PyDict_GetItemString(packedMetadata, "tensor_kinds");
  if (tensorKindList) {{
    int size = PyObject_Size(tensorKindList);
    for (int i = 0; i < size; i++) {{
      PyObject *kind = PySequence_GetItem(tensorKindList, i);
      tensorKinds.push_back(PyLong_AsLong(kind));
    }}
  }}


  // raise exception asap
  {"; ".join([f"DevicePtrInfo ptr_info{i} = getPointer(_arg{i}, {i}); if (!ptr_info{i}.valid) return NULL;" if ty[0]=="*" else "" for i, ty in signature.items()])};
  _launch(kernelName, function, stream, gridX, gridY, gridZ, tensorShapes, tensorKinds{', ' + ', '.join(f"ptr_info{i}.dev_ptr" if ty[0]=="*" else f"_arg{i}" for i, ty in signature.items()) if len(signature) > 0 else ''});
  if (PyErr_Occurred()) {{
    return NULL;
  }}
  if(launch_exit_hook != Py_None){{
    PyObject* args = Py_BuildValue("(O)", launch_metadata);
    PyObject* ret = PyObject_CallObject(launch_exit_hook, args);
    Py_DECREF(args);
    if (!ret)
      return NULL;
  }}
  Py_RETURN_NONE;
}}

static PyMethodDef ModuleMethods[] = {{
  {{"launch", launch, METH_VARARGS, "Entry point for all kernels with this signature"}},
  {{NULL, NULL, 0, NULL}} // sentinel
}};

static struct PyModuleDef ModuleDef = {{
  PyModuleDef_HEAD_INIT,
  \"__triton_launcher\",
  NULL, //documentation
  -1, //size
  ModuleMethods
}};

PyMODINIT_FUNC PyInit___triton_launcher(void) {{
  PyObject *m = PyModule_Create(&ModuleDef);
  if(m == NULL) {{
    return NULL;
  }}
  PyModule_AddFunctions(m, ModuleMethods);
  {cpp_msprof_callback}
  return m;
}}
"""

def _apply_patch() -> None:
    """Module-level instant monkey-patch (H-1: runs at import time, before any
    triton kernel compile). See module docstring for call-site closure."""
    import sys

    if not _STEP5_CAPTURE_TEMPLATE_PRESENT:
        # triton-ascend >= 3.6：launcher 走 make_launcher + triton36_capfix overlay。
        return
    if os.getenv("VLLM_STEP5_TRITON_CAPTURE_PATCH", "1") == "0":
        print("[TRITON_CAPTURE_UPPICK] disabled by "
              "VLLM_STEP5_TRITON_CAPTURE_PATCH=0", file=sys.stderr, flush=True)
        return

    # 实例 1：常规 import 实例（sys.modules key = triton.backends.ascend.driver）。
    _npu_driver.generate_npu_wrapper_src = generate_npu_wrapper_src

    # 实例 2（编译真正走的实例）：triton/backends/__init__.py::_load_module 用
    # spec_from_file_location("ascend", driver.py) + exec_module 私有加载 driver.py，
    # 不注册 sys.modules —— 与实例 1 是两个独立模块对象。NPUDriver/NPULauncher
    # 出自该实例，driver.py:186 的裸名调用查它自己的 globals，故必须也挂这里。
    # 通过 NPUDriver.__init__.__globals__（== spec 实例 __dict__）触达。
    from triton.backends import backends as _tb_backends

    _spec_globals = _tb_backends["ascend"].driver.__init__.__globals__
    _spec_globals["generate_npu_wrapper_src"] = generate_npu_wrapper_src

    print(f"[TRITON_CAPTURE_UPPICK] patch applied in pid={os.getpid()} "
          f"module={_npu_driver.__name__} "
          f"spec_instance_patched={_spec_globals['generate_npu_wrapper_src'] is generate_npu_wrapper_src}",
          file=sys.stderr, flush=True)


_apply_patch()
