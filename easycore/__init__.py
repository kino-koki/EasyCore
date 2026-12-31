"""EasyCore — 无注意力序列 mixer 的 O(1) 状态谱卷积 + 选择性寻址实现。

基于 kino-koki/SimplCore（Apache-2.0）所述 SGC 机制的 NumPy 公式级复刻与
本会话自研的选择性寻址器组合，重新命名为 EasyCore / easycore。

本包不依赖 PyTorch、不依赖 GPU，只依赖 NumPy。
"""
import os, sys

__version__ = '0.1.0'
__brand__ = 'EasyCore'
__package_name__ = 'easycore'

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)


def doctor():
    """最小环境诊断：NumPy 可用性、包目录、核心模块可导入性。"""
    import numpy as np
    mods = ['core_forever12', 'core_sgc_lm', 'core_sgc_lm2',
            'core_sgc_lm3', 'core_sgc_lm6', 'easycore.verify']
    ok = {}
    for m in mods:
        try:
            __import__(m)
            ok[m] = True
        except Exception as e:
            ok[m] = '{}: {}'.format(type(e).__name__, str(e)[:120])
    return dict(brand=__brand__, version=__version__, package_dir=_HERE,
                numpy=np.__version__, python=sys.version.split()[0], modules=ok)


def __getattr__(name):
    """``from easycore import Easy``：免预训练强能力入口（惰性导入）。"""
    if name == 'Easy':
        import easy_adapt
        return easy_adapt.Easy
    raise AttributeError("module 'easycore' has no attribute {!r}".format(name))
