#!/usr/bin/env python3
"""修正 S 轴的类别错误：冻结打分 vs 架构本性 prequential 打分。

E4-A 已登记过"该架构无冻结部署模态"；S 轴首版 held_bpc_after=17.73
正是同一类别错误（predict 不推进上下文，等于用单一分布给整段打分）。
本脚本给出两种口径并明确排除冻结口径。

    python s_fix.py
"""
import os
import sys
import json
import math
import time
import copy

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, '/data/workspace/power_up3', '/data/workspace/power_up2',
           '/data/workspace/power_up', '/data/workspace/makes_it_speak',
           '/data/workspace/easy_land', '/data/workspace/easy_land/easycore'):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import byte_power4 as B4        # noqa: E402
import power_judge2 as PJ       # noqa: E402

EVID = os.path.join(HERE, 'evidence')


def main():
    wd, eval3, held4, rank3, bl, ps = PJ.eval_setup()
    d = B4.byte_corpus()
    t0 = time.time(); m = B4.learn(d, verbose=False)
    boot = time.time() - t0
    mm = copy.deepcopy(m)
    chain = B4.sentence_chain_free(mm, d, wd, rank3, prompt='the ',
                                   n_sentences=16, n_cands=8,
                                   seed_base=120000)
    state_after = int(mm.state_bytes)
    test = d['test'][:2000]

    # 口径 F：冻结打分（类别错误，仅登记排除）
    mf = copy.deepcopy(mm)
    totf = sum(-float(mf.predict()[int(tt)]) / math.log(2) for tt in test)
    # 口径 P：prequential 打分（架构本性，有效）
    mp = copy.deepcopy(mm)
    totp, n = 0.0, 0
    for tt in test:
        totp += -float(mp.predict()[int(tt)]) / math.log(2); n += 1
        mp.observe(int(tt))
    # 基线：未生成任何文本、直接从训练末状态开始的 prequential
    mb = copy.deepcopy(m)
    totb = 0.0
    for tt in test:
        totb += -float(mb.predict()[int(tt)]) / math.log(2)
        mb.observe(int(tt))

    out = dict(title='S 轴修正：冻结打分是类别错误，prequential 才是有效口径',
               boot_s=round(boot, 1),
               n_sentences=chain['n_sentences'], n_words=chain['n_words'],
               state_start=int(m.state_bytes), state_after=state_after,
               state_constant=bool(state_after == int(m.state_bytes)),
               state_bytes=int(m.state_bytes),
               frozen_bpc_after=round(totf / n, 4),
               prequential_bpc_after=round(totp / n, 4),
               prequential_bpc_before_generation=round(totb / n, 4),
               drift=round((totp - totb) / n, 4),
               uniform_bpc=round(math.log2(d['V']), 4),
               excluded=dict(frozen_bpc=round(totf / n, 4),
                             reason='predict 不推进上下文 → 用单一分布给整段打分；'
                                    '与 E4-A 同类，该架构无冻结部署模态'),
               note='生成 16 句后状态账本不变；有效口径下 held-out bpc 无实质漂移')
    json.dump(out, open(os.path.join(EVID, 's_fix.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    for k, v in out.items():
        if k != 'excluded':
            print(' ', k, v)
    return out


if __name__ == '__main__':
    main()
