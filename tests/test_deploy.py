"""Exercise the two real cloud entrypoints offline with a tiny local checkpoint."""
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

from tests.test_prepare_model import fixture

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(sys.platform.startswith("linux"), "Uses Linux /proc and flock")
class CloudWorkflowTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.repo = self.root / 'server'
        self.bin = self.root / 'bin'
        self.data = self.root / 'server-data'
        self.cache = self.data / '.install-cache'
        self.model = self.root / "local model 旧版"
        self.trace = self.root / 'trace'
        self.trace.touch()
        self.bin.mkdir()
        self.model.mkdir()
        for name, data in fixture().items():
            (self.model / name).write_bytes(data)
        for name in ['deploy.sh', 'run.sh', 'start-auto.sh', 'start-cloud.sh', 'start.sh',
                     'tools/cloud-paths.sh', 'pyproject.toml', 'sash/assets/default_prompt.txt',
                     'README.md', 'LICENSE', 'tools/deploy-env.sh', 'tools/prepare_model.py', 'docs/Server环境工具与安装命令.txt']:
            (self.repo / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, self.repo / name)
        (self.repo / 'sash/server.py').touch()
        self.env = dict(PATH=f'{self.bin}:/usr/bin:/bin', HOME=str(self.root), LANG='C.UTF-8',
                        TRACE=str(self.trace), STUB=str(self.bin), REAL_PYTHON=sys.executable,
                        GIT_ALLOW_PROTOCOL='file', GIT_CONFIG_GLOBAL='/dev/null', GIT_CONFIG_NOSYSTEM='1')
        self.script(self.bin / 'python3.13', 'test "$1" = -c')
        for name in ['git', 'curl', 'apt-get', 'pip', 'uv']:
            self.script(self.bin / name, 'echo "unexpected $0 $*" >> "$TRACE"\nexit 99')
        self.script(self.bin / 'nvidia-smi', r'''
case "${1:-}" in
    --query-gpu=compute_cap) echo "${CAP:-8.9}" ;;
    --query-gpu=driver_version) echo "${DRIVER:-580.65.06}" ;;
    *) echo 'Mock GPU 24 GB' ;;
esac''')
        self.script(self.bin / 'nvcc', "echo 'release 13.0, V13.0'")
        self.script(self.repo / 'install.sh', r'''
echo "INSTALL $*" >> "$TRACE"
[[ "$*" == --prepare-env ]]
mkdir -p .venv/bin
cp "$STUB/py" .venv/bin/python
printf 'LUMINE_CUDA_HOME=%q\n' "$HOME" > .install-cache/cuda.env''')
        self.script(self.bin / 'py', r'''
echo "PY $*" >> "$TRACE"
case "$*" in
    *tools/prepare_model.py*) exec "$REAL_PYTHON" "$@" ;;
    '-m pip check'|'-m pip list --format=freeze'|-V|'-c '*) exit 0 ;;
    '-') cat >/dev/null ;;
    '- '*) cat >/dev/null; test "${FAIL_TOKENS:-0}" != 1 ;;
    '-m sash.check_install --smoke'|'-m sash.check_install') exit 0 ;;
    '-m sash.auto_tune') echo '89 131072 7 2' ;;
    '-m sash.server '*)
        [[ "$HF_HUB_OFFLINE" == 1 && -z "${MODEL_REPO:-}" && -f "$MODEL_PATH/config.json" ]]
        [[ "$PWD" == "$LUMINE_DATA_DIR/logs" ]]
        echo test > server.jsonl
        echo "SERVE $SERVER_HOST:$PORT" >> "$TRACE" ;;
    *) echo "unexpected python $*" >> "$TRACE"; exit 98 ;;
esac''')

    def script(self, path, body):
        path.write_text('#!/bin/bash\nset -eu\n' + body + '\n')
        path.chmod(0o755)

    def invoke(self, *args, ok=True):
        result = subprocess.run(['bash', *map(str, args)], cwd=self.repo, env=self.env, timeout=15,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self.assertEqual(result.returncode == 0, ok, result.stdout)
        self.assertNotIn("unexpected", self.trace.read_text(), result.stdout)
        return result.stdout

    def deploy(self):
        self.invoke('deploy.sh', '--source', 'local', '--model-dir', self.model)

    def test_separate_deploy_repeat_run_and_repair(self):
        self.deploy()
        self.invoke('deploy.sh')
        trace = self.trace.read_text()
        self.assertEqual(trace.count('INSTALL --prepare-env'), 1)
        self.assertIn('sash.check_install --smoke', trace)
        self.assertNotIn('sash.server', trace)
        self.assertNotIn('sash.auto_tune', trace)
        record = (self.cache / 'deployment.txt').read_text()
        self.assertIn('Environment: reused', record)
        self.assertIn('Mock GPU', record)
        self.assertIn('apt-get install', record)
        self.assertFalse((self.cache / 'bootstrap').exists())
        self.invoke('deploy.sh', '--repair')
        self.assertEqual(self.trace.read_text().count('INSTALL --prepare-env'), 2)
        self.trace.write_text('')
        self.env.update(MODEL_REPO='ignore/this', SERVER_HOST='0.0.0.0', PORT='8080',
                        PYTHON_BIN='/missing', CUDA_HOME='/missing', MODEL_PATH='/missing')
        self.invoke('run.sh')
        trace = self.trace.read_text()
        self.assertIn('SERVE 127.0.0.1:8000', trace)
        self.assertIn('cloud-auto-quest', trace)
        self.assertNotIn('INSTALL', trace)
        self.assertNotIn('pip', trace)
        self.assertTrue((self.data / 'logs/server.jsonl').exists())
        self.assertFalse((self.repo / '.install-cache').exists())
        self.assertFalse((self.repo / '.venv').exists())

    def test_launch_requires_installation_and_complete_local_weights(self):
        self.invoke('run.sh', ok=False)
        self.assertFalse(self.cache.exists())
        self.deploy()
        (self.model / 'part-0.safetensors').unlink()
        self.invoke('run.sh', ok=False)
        self.assertNotIn('sash.server', self.trace.read_text())
        self.assertFalse((self.model / '.lumine-download').exists())

    def test_failure_does_not_publish_launch_settings(self):
        self.deploy()
        previous = (self.cache / 'launch.env').read_bytes()
        self.env['FAIL_TOKENS'] = '1'
        copy = self.root / 'new-model'
        shutil.copytree(self.model, copy)
        self.invoke('deploy.sh', '--source', 'local', '--model-dir', copy, ok=False)
        self.assertEqual((self.cache / 'launch.env').read_bytes(), previous)

    def test_check_only_and_incompatible_instance(self):
        self.invoke('deploy.sh', '--check')
        self.env['CAP'] = '8.0'
        self.assertIn('capability', self.invoke('deploy.sh', ok=False))
        self.env.update(CAP='8.9', DRIVER='570.1')
        self.assertIn('driver', self.invoke('deploy.sh', ok=False))
        self.assertFalse(self.cache.exists())

    def test_read_only_checkout_with_real_installer_and_external_runtime(self):
        # Exercise the real installer, replacing the CUDA/Python package executables.
        shutil.copyfile(ROOT / 'install.sh', self.repo / 'install.sh')
        self.script(self.bin / 'python3.13', r'''
if [[ "$1" == -c ]]; then exit 0; fi
[[ "$1 $2" == '-m venv' && "$3" == "$LUMINE_DATA_DIR/.venv" ]]
mkdir -p "$3/bin"
cp "$STUB/py" "$3/bin/python"''')
        stub = self.bin / 'py'
        stub.write_text(stub.read_text().replace('case "$*" in', r'''case "$*" in
    '-m pip install '*) exit 0 ;;
    '-m sash.auto_tune --build-jobs') echo 2 ;;
    *get_device_capability*) echo 89 ;;'''))
        # Include even hidden and Git-ignored files in the before/after comparison.
        def tree():
            return {p: p.read_bytes() if p.is_file() else None for p in self.repo.rglob('*')}
        before = tree()
        for path in [self.repo, *self.repo.rglob('*')]:
            path.chmod(0o555 if path.is_dir() else 0o444)
            self.addCleanup(path.chmod, 0o755 if path.is_dir() else 0o644)
        if os.geteuid() != 0:
            self.assertFalse(os.access(self.repo, os.W_OK))
        model = self.data / 'models/Lumine2'
        shutil.copytree(self.model, model)
        self.invoke('deploy.sh')
        self.invoke('run.sh', 'compact')
        self.assertEqual(tree(), before)
        self.assertTrue((self.cache / 'pycache').is_dir())
        self.assertTrue((self.data / '.venv/bin/python').exists())
        self.assertTrue((self.data / 'logs/server.jsonl').exists())
        self.assertTrue((self.cache / 'deployment.txt').exists())
        self.assertIn(f'-e {self.cache}/package', self.trace.read_text())
        self.assertEqual((self.cache / 'package/sash').resolve(), self.repo / 'sash')

    def test_data_and_model_paths_must_be_external(self):
        alias = self.root / 'alias'
        alias.symlink_to(self.repo)
        for bad in [self.repo, self.repo / 'cache', alias / 'files']:
            self.env['LUMINE_DATA_DIR'] = str(bad)
            self.assertIn('outside', self.invoke('deploy.sh', ok=False))
            self.assertIn('outside', self.invoke('run.sh', ok=False))
        self.env.pop('LUMINE_DATA_DIR')
        self.assertIn('outside', self.invoke('deploy.sh', '--model-dir', alias / 'model', ok=False))
        self.assertFalse(self.data.exists())

    def test_custom_data_directory_and_redirected_log(self):
        other = self.root / 'custom data'
        self.env['LUMINE_DATA_DIR'] = str(other)
        self.deploy()
        self.assertTrue((other / '.install-cache/launch.env').exists())
        self.assertFalse(self.data.exists())
        (other / 'logs').symlink_to(self.repo)
        self.assertIn('outside', self.invoke('run.sh', ok=False))
        self.assertFalse((self.repo / 'server.jsonl').exists())

    def test_directory_lock_is_shared(self):
        import fcntl
        fd = os.open(self.repo, os.O_RDONLY)
        self.addCleanup(os.close, fd)
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for script in ['deploy.sh', 'run.sh']:
            self.assertIn('active', self.invoke(script, ok=False))
        self.assertFalse(self.cache.exists())


if __name__ == '__main__':
    unittest.main()
