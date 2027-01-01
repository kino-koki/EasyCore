#!/usr/bin/env python3
"""第二十二轮 T1：上游完整性核对（纯读，不回改任何上轮文件）。

    python integrity22.py
"""
import os
import sys
import json
import hashlib
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
EVID = os.path.join(HERE, 'evidence')
REPO = '/data/workspace/easy_land'
ROUNDS = [16, 17, 18, 19, 20, 21]
KEYS = {
    16: ['class16.json', 'rerank16.json', 'boundary16.json'],
    17: ['bridge17.json', 'rerank17.json', 'verdict17.json'],
    18: ['select18.json', 'gate18.json', 'power18.json', 'verdict18.json'],
    19: ['gate19.json', 'power19.json', 'verdict19.json'],
    20: ['gate20.json', 'power20.json', 'verdict20.json'],
    21: ['select21.json', 'discriminate21.json', 'gate21.json',
         'power21.json', 'verdict21.json'],
}


def sha(path):
    return hashlib.sha256(open(path, 'rb').read()).hexdigest()


def main():
    rows, ok_all = [], True
    for n in ROUNDS:
        d = os.path.join(REPO, 'speak', 'power_up%d' % n)
        cfg = os.path.join(d, 'evidence', 'config_sha256.txt')
        local = os.path.join('/data/workspace', 'power_up%d' % n,
                             'evidence', 'config_sha256.txt')
        c_repo = open(cfg).read().strip() if os.path.exists(cfg) else None
        c_local = open(local).read().strip() if os.path.exists(local) else None
        match = (c_repo is not None and c_repo == c_local)
        js, parsed = [], True
        for k in KEYS[n]:
            p = os.path.join(d, 'evidence', k)
            try:
                json.load(open(p, encoding='utf-8'))
                js.append(k)
            except Exception as e:
                parsed = False
                print('  [BAD JSON]', p, e, flush=True)
        good = match and parsed
        ok_all &= good
        rows.append(dict(round=n, config_sha_repo=c_repo,
                         config_sha_local=c_local, sha_match=match,
                         evidence_parsed=parsed, evidence_files=js))
        print('  r{} sha_match={} parsed={} ({} evidence files)'.format(
            n, match, parsed, len(js)), flush=True)

    # 判据字段自洽（各轮 t1_pass / passing 存在且为 bool/list）
    # 各轮主证据文件名不同，按实际存在的文件逐一读判据字段
    MAIN = {16: 'class16.json', 17: 'bridge17.json',
            18: 'power18.json', 19: 'power19.json',
            20: 'power20.json', 21: 'power21.json'}
    verdicts = []
    for n, fn in MAIN.items():
        p = os.path.join(REPO, 'speak', 'power_up%d' % n,
                         'evidence', fn)
        d = json.load(open(p, encoding='utf-8'))
        key = next((k for k in ('t1_pass', 't2_pass') if k in d), None)
        v = dict(round=n, file=fn, field=key,
                 value=(d.get(key) if key else None),
                 passing=d.get('passing'))
        verdicts.append(v)
        print('  r{} {} {}={} passing={}'.format(
            n, fn, key, v['value'], v['passing']), flush=True)

    st = subprocess.run(['git', 'status', '--porcelain'], cwd=REPO,
                        capture_output=True, text=True).stdout.strip()
    mb = subprocess.run(['git', 'merge-base', 'main', 'feat/easy-speaks'],
                        cwd=REPO, capture_output=True, text=True).stdout.strip()
    main_sha = subprocess.run(['git', 'rev-parse', 'main'], cwd=REPO,
                              capture_output=True, text=True).stdout.strip()
    feat_sha = subprocess.run(['git', 'rev-parse', 'feat/easy-speaks'],
                              cwd=REPO, capture_output=True,
                              text=True).stdout.strip()
    ahead = subprocess.run(['git', 'rev-list', '--count',
                            'main..feat/easy-speaks'], cwd=REPO,
                           capture_output=True, text=True).stdout.strip()
    behind = subprocess.run(['git', 'rev-list', '--count',
                             'feat/easy-speaks..main'], cwd=REPO,
                            capture_output=True, text=True).stdout.strip()
    clean = (st == '')
    ff_possible = (behind == '0')
    print('\n[repo] clean={} main={} feat={} main..feat={} '
          'feat..main={} merge-base={}'.format(
              clean, main_sha[:7], feat_sha[:7], ahead, behind, mb[:7]),
          flush=True)

    out = dict(mode='integrity22', rounds=rows, verdicts=verdicts,
               repo=dict(clean=clean, main=main_sha, feat=feat_sha,
                         commits_ahead=int(ahead), commits_behind=int(behind),
                         merge_base=mb, fast_forward_possible=ff_possible),
               t1_pass=bool(ok_all and clean and ff_possible),
               note='纯读核对：不回改任何上轮文件；U 权重与归一化见 ledger22.py')
    json.dump(out, open(os.path.join(EVID, 'integrity22.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    print('\n[T1 PASS]', out['t1_pass'], flush=True)
    print('[saved] integrity22.json')
    return out


if __name__ == '__main__':
    main()
