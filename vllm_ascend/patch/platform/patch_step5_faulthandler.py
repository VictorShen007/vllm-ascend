#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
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
"""Dump every thread's Python stack on SIGUSR1 (debug helper, env-gated).

``VLLM_STEP5_FAULTHANDLER=1`` registers ``faulthandler`` in every process that
imports vllm-ascend (engine core + workers).  ``kill -USR1 <pid>`` then prints
all thread stacks to stderr (i.e. the serve log), which is how a distributed
hang (shm_broadcast timeouts, HCCL deadlocks) is attributed to a call site
without py-spy/gdb on this box.
"""

from __future__ import annotations

import faulthandler
import os
import signal

_ENABLED = os.environ.get("VLLM_STEP5_FAULTHANDLER", "0") == "1"
_CLOCK = os.environ.get("VLLM_STEP5_FAULTHANDLER_CLOCK", "0") not in ("0", "")

if _ENABLED:
    try:
        faulthandler.register(signal.SIGUSR1, all_threads=True)
    except Exception:  # pragma: no cover - debug only
        pass
    # 兜底：worker 主线程若卡在 C++ 调用里（GIL 不返回解释器），SIGUSR1 的
    # Python handler 永远不会执行（11-17 实测 worker 无输出）。盯着线程的
    # watchdog 不受此限制，每 N 秒无条件把全部线程栈打到 stderr（serve log）。
    # 仅调试用：VLLM_STEP5_FAULTHANDLER_CLOCK=1（默认关，避免日志噪声）。
    if _CLOCK:
        try:
            # VLLM_STEP5_FAULTHANDLER_CLOCK=1  → 打 stderr（serve log，混在一起）；
            # =<dir>                            → 每进程独立文件 <dir>/fh_<pid>.txt
            #                                     （崩溃后还能拿到该进程最后一次全线程栈）
            # VLLM_STEP5_FAULTHANDLER_CLOCK_DELAY=<s>：延迟启动（默认 300s），避免
            # 在 Triton 编译/图 capture 窗口里每 15s 全线程 dump 扰动时序
            # （实测 11-17 未延迟时 warmup 期 worker 静默死亡）。
            _clock_val = os.environ.get("VLLM_STEP5_FAULTHANDLER_CLOCK", "0")
            _fh = None
            if _clock_val not in ("0", "1"):
                os.makedirs(_clock_val, exist_ok=True)
                _fh = open(os.path.join(_clock_val, f"fh_{os.getpid()}.txt"), "a")
            _delay = float(os.environ.get("VLLM_STEP5_FAULTHANDLER_CLOCK_DELAY", "300"))
            if _delay > 0:
                import threading

                def _start_dump(_fh=_fh):
                    try:
                        faulthandler.dump_traceback_later(15, repeat=True, file=_fh)
                    except Exception:
                        pass

                _t = threading.Timer(_delay, _start_dump)
                _t.daemon = True
                _t.start()
            else:
                faulthandler.dump_traceback_later(15, repeat=True, file=_fh)
        except Exception:  # pragma: no cover - debug only
            pass
