"""Shared expert-mode configuration and synchronization for fused GDN.

Expert contract:
VS auto sync kept (True); AUTO_SYNC / AUTO_CV_SYNC / AUTO_CV_COMBINE /
MEMORY_PLANNING all False; cce auto-sync compiler flag off.
"""

import tilelang
from tilelang import language as T

CONFIG = {
    tilelang.PassConfigKey.TL_ASCEND_AUTO_SYNC: False,
    tilelang.PassConfigKey.TL_ASCEND_AUTO_SYNC_VS: True,
    tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_SYNC: False,
    tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_COMBINE: False,
    tilelang.PassConfigKey.TL_ASCEND_MEMORY_PLANNING: False,
}
FLAGS = ["--cce-auto-sync=off", "-O3"]


@T.macro
def event(src, dst, idx=0):
    T.set_flag(src, dst, idx)
    T.wait_flag(src, dst, idx)
