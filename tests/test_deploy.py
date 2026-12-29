"""Exercise the two real cloud entrypoints offline with a tiny local checkpoint."""
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

from tests.test_prepare_model import fixture
from sash.model_version import checkpoint_version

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
                     'model-release.sh', 'tools/model_release.py', 'tools/train_after_case.py', 'sash/model_version.py',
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
        if not shutil.which('tmux', path=self.env['PATH']):
            self.script(self.bin / 'tmux', 'echo "unexpected tmux" >> "$TRACE"\nexit 99')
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
    *tools/prepare_model.py*|*tools/model_release.py*) exec "$REAL_PYTHON" "$@" ;;
    '-B -m pip check'|'-m pip check'|'-m pip list --format=freeze'|-V|'-c '*) exit 0 ;;
    '-') cat >/dev/null ;;
    '- '*) cat >/dev/null; test "${FAIL_TOKENS:-0}" != 1 ;;
    '-m sash.check_install --smoke'|'-m sash.check_install') exit 0 ;;
    '-m sash.auto_tune') echo '89 131072 7 2' ;;
    '-m sash.server '*)
        [[ "$HF_HUB_OFFLINE" == 1 && -z "${MODEL_REPO:-}" && -f "$MODEL_PATH/config.json" ]]
        [[ "$PWD" == "$LUMINE_DATA_DIR/logs" ]]
        echo test > server.jsonl
        echo "MODEL $MODEL_PATH scope=${MODEL_VERSION_MODE:-default}" >> "$TRACE"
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

    def candidate(self):
        self.deploy()
        self.run_dir = self.root / "候选 '$(false)"
        self.new = self.run_dir / "candidate"
        shutil.copytree(self.model, self.new)
        shard = self.new / "part-0.safetensors"
        shard.write_bytes(shard.read_bytes()[:-1] + b"\1")
        base = checkpoint_version(self.model, "full")["model_version"]
        self.version = checkpoint_version(self.new, "full")["model_version"]
        pair = dict(base_version=base, model_version=self.version)
        dataset = 'a' * 64
        (self.new / "merge.json").write_text(json.dumps(dict(schema="lumine2.merge.v1", **pair)))
        (self.run_dir / "complete.json").write_text(json.dumps(dict(
            schema="lumine2.training_result.v1", compared=True, auto_deployed=False, dataset_id=dataset, **pair)))
        (self.run_dir / "plan.json").write_text(json.dumps(dict(
            schema="lumine2.tuning.v1", base_version=base, settings={},
            dataset=dict(dataset_id=dataset, counts=dict(validation=1)))))
        (self.run_dir / "comparison.json").write_text(json.dumps(dict(
            schema="lumine2.offline_comparison.v1", dataset_id=dataset, pairs=[{}], **pair,
            overall=dict(baseline=dict(samples=1), candidate=dict(samples=1)))))
        self.launch = self.cache / "launch.env"
        self.saved = self.launch.read_bytes()

    def test_trial_is_ephemeral_and_cannot_implicitly_deploy(self):
        self.candidate()
        self.invoke('deploy.sh', '--source', 'local', '--model-dir', self.new, ok=False)
        self.invoke('run.sh', '--candidate', self.run_dir, 'balanced')
        self.assertEqual(self.launch.read_bytes(), self.saved)
        self.assertIn(f'MODEL {self.new} scope=full', self.trace.read_text())
        self.assertIn('cloud-auto-balanced', self.trace.read_text())
        self.invoke('run.sh')
        self.assertIn(f'MODEL {self.model} scope=default', self.trace.read_text())
        self.assertFalse(list(self.cache.glob('restore-*')))

    def test_promotion_and_redeploy_preserve_full_restore_point(self):
        self.candidate()
        self.invoke('model-release.sh', 'promote', self.run_dir, self.version)
        self.assertNotIn('SERVE ', self.trace.read_text())
        (self.data / '.venv/bin/python').unlink()
        (self.data / '.venv/pyvenv.cfg').touch()
        self.invoke('deploy.sh', '--repair')
        self.invoke('deploy.sh')
        self.invoke('deploy.sh', '--check')
        self.invoke('run.sh')
        self.assertIn(f'MODEL {self.new} scope=default', self.trace.read_text())
        changed = self.new / "part-0.safetensors"
        changed.write_bytes(changed.read_bytes()[:-1] + b"\2")
        self.invoke('run.sh', ok=False)
        self.assertIn('Approved model changed', self.invoke('deploy.sh', '--check', ok=False))
        self.invoke('deploy.sh', ok=False)
        self.invoke('model-release.sh', 'rollback')
        self.assertEqual(self.launch.read_bytes(), self.saved)
        self.invoke('run.sh')
        self.assertIn(f'MODEL {self.model} scope=default', self.trace.read_text())
        self.invoke('model-release.sh', 'rollback', ok=False)

    def test_failed_checks_do_not_publish_or_run_candidate(self):
        self.candidate()
        self.invoke('model-release.sh', 'promote', self.run_dir, 'full-sha256-v1:' + 'a'*64, ok=False)
        for path in [self.run_dir / 'complete.json', self.new / 'merge.json', self.run_dir / 'comparison.json',
                     self.model / 'part-0.safetensors', self.new / 'part-0.safetensors']:
            with self.subTest(path=path):
                snapshot = path.read_bytes()
                path.write_bytes(snapshot[:-1] + b"\3")
                self.invoke('run.sh', '--candidate', self.run_dir, ok=False)
                self.invoke('model-release.sh', 'promote', self.run_dir, self.version, ok=False)
                self.assertEqual(self.launch.read_bytes(), self.saved)
                path.write_bytes(snapshot)
        self.assertNotIn('SERVE ', self.trace.read_text())

    def test_rollback_rejects_changed_backup_or_old_weights(self):
        self.candidate()
        self.invoke('model-release.sh', 'promote', self.run_dir, self.version)
        current = self.launch.read_bytes()
        backup, = self.cache.glob('restore-*.env')
        for path in [backup, self.model / "part-0.safetensors"]:
            saved = path.read_bytes()
            path.write_bytes(saved[:-1] + b"\4")
            self.invoke('model-release.sh', 'rollback', ok=False)
            self.assertEqual(self.launch.read_bytes(), current)
            path.write_bytes(saved)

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

    def test_managed_training_handoff_restores_same_model_after_worker_failure(self):
        stub = self.bin / 'py'
        serve = 'echo "SERVE $SERVER_HOST:$PORT" >> "$TRACE"'
        stub.write_text(stub.read_text().replace(serve, serve + r'''
        if [[ ! -f "$HOME/asked" ]]; then
            touch "$HOME/asked"
            printf '{}' > "$LUMINE_TRAIN_REQUEST"
            exit 85
        fi''').replace('case "$*" in', '''case "$*" in
    *tools/train_after_case.py*)
        [[ -s "$LUMINE_TRAIN_REQUEST" ]]
        if flock -n "$APP_DIR" true; then exit 96; fi
        echo 'TRAIN' >> "$TRACE"
        exit 1 ;;'''))
        self.deploy()
        launch = (self.cache / 'launch.env').read_bytes()
        self.invoke('run.sh', '--foreground', 'balanced')
        text = self.trace.read_text()
        self.assertEqual(text.count('cloud-auto-balanced'), 2)
        self.assertEqual(text.count(f'MODEL {self.model} scope=default'), 2)
        self.assertLess(text.index('SERVE '), text.index('TRAIN\n'))
        self.assertLess(text.index('TRAIN\n'), text.rindex('SERVE '))
        self.assertEqual(launch, (self.cache / 'launch.env').read_bytes())

    def exercise_cycle(self, behavior):
        from tests.test_auto_release import prepare
        for name in ("tools/auto_release.py", "tools/trial_metrics.py", "tools/action_metrics.py",
                     "sash/protocol/action_validation.py", "sash/protocol/reasoning_history.py",
                     "sash/special_tokens.py"):
            (self.repo / name).parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(ROOT / name, self.repo / name)
        self.env.update(RESULT=behavior, LUMINE_AUTO_TRIAL="/unexpected")
        # Isolate only the expensive GPU computation and game I/O. run.sh,
        # version checks, scoring, trial, switching and rollback run for real.
        prepared = self.root / "prepared"
        request = prepare(self.model, prepared)
        (self.root / "request.json").write_text(json.dumps(request))
        self.env["SELF_MARKER"] = str(self.root / "request.json")
        (self.repo / "tools/self_training.py").write_text(
            "import os, shutil, sys\n"
            "shutil.copytree(os.path.join(os.environ['HOME'], 'prepared'), sys.argv[-1])\n")
        trial = self.root / "finish.py"
        trial.write_text(
            "import json, os\nfrom pathlib import Path\n"
            "info=json.loads(Path(os.environ['LUMINE_AUTO_TRIAL']).read_bytes())\n"
            "result={k:info[k] for k in ('cycle_id','job','dataset_id','candidate_version')}\n"
            "info['baseline']['phases']['quest']['bad']=1\n"
            "result.update(promote=True,reason='progress',metrics=info['baseline'])\n"
            "Path(os.environ['LUMINE_TRAIN_REQUEST']).write_text(json.dumps(result))\n")
        stub = self.bin / "py"
        serve = 'echo "SERVE $SERVER_HOST:$PORT" >> "$TRACE"'
        stub.write_text(stub.read_text().replace(serve, serve + r'''
        if [[ ! -f "$HOME/asked" ]]; then
            [[ -z "${LUMINE_AUTO_TRIAL:-}" ]]
            touch "$HOME/asked"
            mkdir -p "$LUMINE_DATA_DIR/self-training"
            cp "$SELF_MARKER" "$LUMINE_TRAIN_REQUEST"
            exit 85
        elif [[ -n "${LUMINE_AUTO_TRIAL:-}" ]]; then
            [[ -e /proc/$$/fd/9 && "${LUMINE_TRIAL:-}" == 1 && "$MODEL_VERSION_MODE" == full ]]
            if flock -n "$APP_DIR" true; then exit 96; fi
            [[ "$RESULT" != trial_crash ]] || exit 9
            "$REAL_PYTHON" "$HOME/finish.py"
            exit 86
        elif [[ "$RESULT" == launch_crash && "$MODEL_PATH" == */candidate ]]; then
            exit 7
        fi''').replace('*tools/prepare_model.py*|', '*tools/train_after_case.py*|*tools/prepare_model.py*|'))
        self.deploy()
        launch = self.cache / "launch.env"
        original = launch.read_bytes()
        self.invoke("run.sh", "--foreground", "balanced")
        record = json.loads((self.data / "self-training/last-training.json").read_bytes())
        self.assertFalse(list(self.cache.glob("trial-*.json")))
        self.assertFalse(list(self.cache.glob("train-*.json")))
        text = self.trace.read_text()
        self.assertEqual(text.count("cloud-auto-balanced"), 4 if behavior == "launch_crash" else 3)
        if behavior == "pass":
            self.assertEqual(record["status"], "promoted")
            self.assertEqual(text.count("/candidate scope=full"), 2)
            self.invoke("model-release.sh", "rollback")
        else:
            self.assertEqual(record["status"], "reverted")
            self.assertEqual(text.count(f"MODEL {self.model} scope=default") +
                             text.count(f"MODEL {self.model} scope=sampled"), 2)
        self.assertEqual(launch.read_bytes(), original)

    def test_cycle_switch_and_manual_restore(self):
        self.exercise_cycle("pass")

    def test_cycle_model_load_failure_restores_original(self):
        self.exercise_cycle("trial_crash")

    def test_cycle_first_restart_failure_rolls_back(self):
        self.exercise_cycle("launch_crash")

    def test_directory_lock_is_shared(self):
        import fcntl
        fd = os.open(self.repo, os.O_RDONLY)
        self.addCleanup(os.close, fd)
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for script in ['deploy.sh', 'run.sh']:
            self.assertIn('active', self.invoke(script, ok=False))
        self.assertIn('active', self.invoke('model-release.sh', 'rollback', ok=False))
        self.assertFalse(self.cache.exists())

    def setup_console(self):
        if not all(shutil.which(cmd, path='/usr/bin:/bin') for cmd in ('tmux', 'script')):
            self.skipTest('Requires tmux and util-linux script')
        # A private socket directory and HOME isolate every test from real sessions.
        self.env.update(TERM='xterm-256color', TMUX_TMPDIR=str(self.root), HISTFILE='/dev/null')
        self.addCleanup(self.tmux, 'kill-server')
        stub = self.bin / 'py'
        serve = 'echo "SERVE $SERVER_HOST:$PORT" >> "$TRACE"'
        stub.write_text(stub.read_text().replace(serve, serve + '''
        echo "GPU=$CUDA_VISIBLE_DEVICES PID=$$" >> "$TRACE"
        exec "$REAL_PYTHON" -c 'import time; time.sleep(60)' "$@"'''))
        self.env.update(CUDA_VISIBLE_DEVICES='0')
        self.deploy()
        self.trace.write_text('')

    def tmux(self, *args):
        result = subprocess.run(['tmux', *args], cwd=self.repo, env=self.env, timeout=5,
                                capture_output=True, text=True)
        return result.stdout.strip()

    def terminal(self, command='bash run.sh'):
        proc = subprocess.Popen(['script', '-qec', command, '/dev/null'], cwd=self.repo,
                                env=self.env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT)

        def close():
            if proc.poll() is None:
                proc.kill()
            proc.communicate(timeout=5)
        self.addCleanup(close)
        return proc

    def wait_console(self, condition):
        deadline = time.monotonic() + 6
        while not condition():
            if time.monotonic() > deadline:
                self.fail(f"tmux timeout: {self.tmux('ls')}\n{self.tmux('capture-pane', '-p')}\n"
                          f"{self.trace.read_text()}")
            time.sleep(0.05)

    def test_concurrent_consoles_and_reconnect_keep_one_server(self):
        self.setup_console()
        clients = [self.terminal('bash run.sh compact') for _ in range(2)]
        self.wait_console(lambda: self.tmux('list-clients', '-F', '#S').splitlines() ==
                          ['lumine-server'] * 2 and 'PID=' in self.trace.read_text())
        before = self.trace.read_text()
        self.assertEqual(before.count('SERVE '), 1)
        self.assertIn('cloud-auto-compact', before)
        for client in clients:
            client.communicate(b'\x02d', timeout=5)
            self.assertEqual(client.returncode, 0)
        self.assertIn('active', self.invoke('deploy.sh', ok=False))
        self.assertIn('active', self.invoke('run.sh', '--foreground', ok=False))
        client = self.terminal('bash run.sh instant')
        self.wait_console(lambda: self.tmux('list-clients', '-F', '#S') == 'lumine-server')
        self.assertEqual(self.trace.read_text(), before)
        self.tmux('send-keys', '-t', 'lumine-server', 'C-c')
        self.wait_console(lambda: not self.tmux('ls'))
        client.communicate(timeout=5)
        self.assertFalse((self.repo / 'logs').exists())

    def test_analysis_preset_is_explicit_and_preserves_saved_launch_settings(self):
        self.deploy()
        saved = (self.cache / 'launch.env').read_bytes()
        self.env['FORCE_THINKING_STEPS'] = '90'
        self.invoke('run.sh', 'analysis')
        trace = self.trace.read_text()
        self.assertIn('cloud-auto-analysis', trace)
        self.assertIn('--force-thinking-steps 1\n', trace)
        self.assertEqual((self.cache / 'launch.env').read_bytes(), saved)
        self.trace.write_text('')
        self.invoke('run.sh')
        self.assertIn('--force-thinking-steps 25', self.trace.read_text())

    def test_analysis_request_cannot_silently_attach_to_quest(self):
        self.setup_console()
        self.tmux('new-session', '-ds', 'lumine-server', 'bash', 'run.sh', '--foreground')
        self.wait_console(lambda: 'PID=' in self.trace.read_text())
        before = self.trace.read_text()
        client = self.terminal('bash run.sh analysis')
        output, _ = client.communicate(timeout=5)
        self.assertNotEqual(client.returncode, 0)
        self.assertIn('未切换到 analysis', output.decode())
        self.assertEqual(self.trace.read_text(), before)

    def test_analysis_reconnect_keeps_active_server(self):
        self.setup_console()
        self.tmux('new-session', '-ds', 'lumine-server', 'bash', 'run.sh', '--foreground', 'analysis')
        self.wait_console(lambda: 'PID=' in self.trace.read_text())
        before = self.trace.read_text()
        self.assertIn('cloud-auto-analysis', before)
        self.terminal('bash run.sh analysis')
        self.wait_console(lambda: self.tmux('list-clients', '-F', '#S') == 'lumine-server')
        self.assertEqual(self.trace.read_text(), before)

    def test_reconnect_to_legacy_server_instead_of_empty_session(self):
        self.setup_console()
        self.tmux('new-session', '-ds', 'lumine-deploy', 'bash', 'run.sh', '--foreground')
        self.wait_console(lambda: 'PID=' in self.trace.read_text())
        self.tmux('new-session', '-ds', 'lumine-server')
        self.terminal()
        self.wait_console(lambda: self.tmux('list-clients', '-F', '#S') == 'lumine-deploy')
        self.assertEqual(self.trace.read_text().count('SERVE '), 1)

    def test_existing_session_is_only_attached(self):
        self.setup_console()
        self.tmux('new-session', '-ds', 'lumine-server')
        self.terminal()
        self.wait_console(lambda: self.tmux('list-clients', '-F', '#S') == 'lumine-server')
        self.assertEqual(self.trace.read_text(), '')
        # The user explicitly starts the server from the existing empty shell.
        self.tmux('send-keys', '-t', 'lumine-server', 'bash run.sh', 'Enter')
        self.wait_console(lambda: 'PID=' in self.trace.read_text())
        self.assertEqual(self.trace.read_text().count('SERVE '), 1)

    def test_startup_failure_is_visible_and_retryable(self):
        self.setup_console()
        shard = self.model / 'part-0.safetensors'
        original = shard.read_bytes()
        shard.unlink()
        self.terminal()
        self.wait_console(lambda: 'Press Enter' in self.tmux('capture-pane', '-p'))
        self.assertIn('Incomplete model', self.tmux('capture-pane', '-p'))
        self.assertNotIn('SERVE ', self.trace.read_text())
        self.tmux('send-keys', '-t', 'lumine-server', 'Enter')
        self.wait_console(lambda: not self.tmux('ls'))
        shard.write_bytes(original)
        self.terminal()
        self.wait_console(lambda: 'PID=' in self.trace.read_text())
        self.assertEqual(self.trace.read_text().count('SERVE '), 1)

    def test_switch_from_inside_tmux_and_forward_current_environment(self):
        self.setup_console()
        self.tmux('new-session', '-ds', 'other')
        other = self.root / "data directory's 目录"
        self.data.rename(other)
        self.terminal('tmux attach -t other')
        self.wait_console(lambda: self.tmux('list-clients', '-F', '#S') == 'other')
        self.tmux('send-keys', '-t', 'other', 'LUMINE_DATA_DIR="' + str(other) +
                  '" CUDA_VISIBLE_DEVICES=2 bash run.sh', 'Enter')
        self.wait_console(lambda: self.tmux('list-clients', '-F', '#S') == 'lumine-server'
                          and 'GPU=2 PID=' in self.trace.read_text())
        self.assertTrue((other / 'logs/server.jsonl').exists())
        self.assertFalse(self.data.exists())


if __name__ == '__main__':
    unittest.main()
