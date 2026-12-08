#!/usr/bin/env python
# 在 Anaconda Prompt (CMD) 里运行：python check_conda_pytorch.py
# 不需要安装软件，不修改任何 conda 环境，不访问网络。
import json
import os
import subprocess
import sys
from pathlib import Path

CHECK = r'''
import importlib.util
import json
r = {}
for name in ('torch', 'torchvision', 'transformers', 'huggingface_hub'):
    try:
        r[name] = importlib.util.find_spec(name) is not None
    except Exception:
        r[name] = False
if r['torch']:
    try:
        import torch
        r['torch_version'] = torch.__version__
        r['cuda'] = bool(torch.cuda.is_available())
        r['gpu'] = torch.cuda.get_device_name(0) if r['cuda'] else '-'
    except Exception as e:
        r['torch_error'] = type(e).__name__ + ': ' + str(e)[:120]
print('CONDA_SCAN_RESULT=' + json.dumps(r, ensure_ascii=False))
'''

def main():
    try:
        info = subprocess.run(['conda', 'info', '--json'], text=True, capture_output=True, timeout=30, check=True)
        data = json.loads(info.stdout)
    except Exception as e:
        print('无法读取 conda 环境清单：', e)
        print('请从 Anaconda Prompt (base) 运行，不要从普通 Python 控制台运行。')
        return 1
    roots = data.get('envs', [])
    base = os.path.normcase(os.path.normpath(data.get('root_prefix', '')))
    print(f'找到 {len(roots)} 个 Conda 环境。以下只检查，不安装/修改任何软件。', flush=True)
    print('-' * 110)
    print(f"{'环境':<23} {'torch':<8} {'torchvision':<12} {'transformers':<13} {'HF hub':<9} {'CUDA':<8} {'torch版本 / 状态'}", flush=True)
    print('-' * 110)
    results = []
    for path in roots:
        path = os.path.normpath(path)
        name = 'base' if os.path.normcase(path) == base else os.path.basename(path)
        if not (Path(path) / 'python.exe').is_file():
            print(f'{name:<23} 无 python.exe（跳过）', flush=True)
            continue
        try:
            run = subprocess.run(['conda', 'run', '-p', path, 'python', '-c', CHECK],
                                 capture_output=True, text=True, errors='replace', timeout=65)
            line = next((s.split('CONDA_SCAN_RESULT=', 1)[1] for s in run.stdout.splitlines()
                         if 'CONDA_SCAN_RESULT=' in s), None)
            if line is None:
                error = (run.stderr or run.stdout).strip().replace('\n', ' ')[:90]
                print(f'{name:<23} 检测失败：{error}', flush=True)
                continue
            r = json.loads(line)
            yn = lambda v: 'YES' if r.get(v, False) else 'no'
            status = r.get('torch_error', r.get('torch_version', '-'))
            print(f"{name:<23} {yn('torch'):<8} {yn('torchvision'):<12} {yn('transformers'):<13} {yn('huggingface_hub'):<9} {yn('cuda'):<8} {status}", flush=True)
            r['env'] = name
            r['path'] = path
            results.append(r)
        except subprocess.TimeoutExpired:
            print(f'{name:<23} 检测超时（跳过）', flush=True)
        except Exception as e:
            print(f'{name:<23} 检测失败：{e}', flush=True)
    print('-' * 110)
    good = [x for x in results if x.get('torch') and not x.get('torch_error')]
    if good:
        print('已发现能导入 PyTorch 的环境：' + '、'.join(x['env'] for x in good))
        ready = [x['env'] for x in good if all(x.get(k) for k in ('torchvision', 'transformers', 'huggingface_hub'))]
        if ready:
            print('四个依赖均存在的环境：' + '、'.join(ready))
        else:
            print('未找到四个依赖全部存在的环境，后续只需在选定环境补装缺少的依赖。')
    else:
        print('尚未发现可成功导入的 PyTorch。请把上面的完整输出发给我。')
    print('检查完毕。请把控制台结果发给我。')
    return 0

if __name__ == '__main__':
    sys.exit(main())
