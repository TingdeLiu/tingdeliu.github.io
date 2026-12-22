#!/usr/bin/env python3
"""推送前一键检查：在干净副本里按 CI 的步骤完整跑一遍，全部通过时退出码为 0。

    python scripts/check_all.py

检查命令直接从 .github/workflows/deploy.yml 读取，CI 增减检查时这里自动跟上。
只复制受 git 跟踪的文件（含未提交的修改），所以本地杂项文件不会干扰结果，
忘记 git add 的文件也会像在 CI 里一样报缺失。不会改动仓库里的任何文件。
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / '.github/workflows/deploy.yml'
# 生成 _data/translation_status.json，构建和其他检查都依赖它，必须最先跑
FIRST = 'scripts/check_translations.py'
BUILD = ['ruby', '-S', 'bundle', 'exec', 'jekyll', 'build']
ENV = dict(os.environ, JEKYLL_ENV='production', PYTHONUTF8='1', PYTHONDONTWRITEBYTECODE='1')


def workflow_checks(text):
    """返回 (构建前, 构建后) 的 Python 检查参数列表。"""
    before, build, after = text.partition('jekyll build')
    parse = lambda part: [line.split() for line in re.findall(r'^\s*run: python3 (.+?)\s*$', part, re.M)]
    checks = parse(before), parse(after)
    if not build or not all(checks) or [FIRST] not in checks[0]:
        raise SystemExit(f'无法从 {WORKFLOW} 识别检查步骤，请同步更新 scripts/check_all.py')
    return checks


def git_files(*options):
    output = subprocess.run(['git', 'ls-files', '-z', *options], cwd=ROOT, check=True, capture_output=True).stdout
    return [name for name in output.decode('utf-8').split('\0') if name]


def copy_tracked(target):
    for name in git_files():
        source = ROOT / name
        if source.is_file():  # 工作区里已删除的文件跳过
            destination = target / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)


def run(command, cwd):
    """运行一条检查，打印结果；失败时附上关键输出，通过时只附上 WARNING 行。"""
    label = ' '.join(command)
    if command[0] != 'ruby':
        command = [sys.executable, *command]
    start = time.monotonic()
    try:
        result = subprocess.run(command, cwd=cwd, env=ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        code, output = result.returncode, result.stdout.decode('utf-8', 'replace')
    except OSError as error:
        code, output = 1, str(error)
    message = f'{"通过" if code == 0 else "失败"}  {label}  ({time.monotonic() - start:.0f}s)'
    if code:
        # lint 的 warning 有上百行，不影响结果，略去以免淹没真正的错误
        lines = [line for line in output.splitlines() if ': warning [' not in line][-40:]
    elif command[0] == 'ruby':
        lines = []  # Sass 的弃用警告与内容无关
    else:
        lines = [line for line in output.splitlines() if line.startswith('WARNING:')]
    message += ''.join(f'\n      {line}' for line in lines)
    print(message, flush=True)
    return code == 0


def run_parallel(commands, cwd):
    with ThreadPoolExecutor(max_workers=len(commands)) as pool:
        return all(list(pool.map(lambda command: run(command, cwd), commands)))


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    before, after = workflow_checks(WORKFLOW.read_text(encoding='utf-8'))
    untracked = git_files('--others', '--exclude-standard')
    if untracked:
        print('注意：以下文件还没有 git add，CI 看不到，本次检查也不包含：')
        print(''.join(f'      {name}\n' for name in untracked[:20]), end='')
    with tempfile.TemporaryDirectory(prefix='site-check-', ignore_cleanup_errors=True) as folder:
        copy = Path(folder)
        copy_tracked(copy)
        passed = run([FIRST], copy)
        if passed:
            passed = run_parallel([BUILD] + [command for command in before if command != [FIRST]], copy)
            if (copy / '_site/index.html').exists():
                passed = run_parallel(after, copy) and passed
            else:
                print('跳过  构建后的检查（没有构建产物）')
    print('\n全部通过，可以推送。' if passed else '\n有检查未通过，推送后部署会失败。')
    return int(not passed)


if __name__ == '__main__':
    raise SystemExit(main())
