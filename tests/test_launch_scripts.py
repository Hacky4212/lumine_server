"""Exercise installation failure handling and saved settings without a GPU/downloads."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

SERVER = Path(__file__).resolve().parents[1]


class LaunchScriptTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.server = self.root / "server space's 中文"
        self.server.mkdir()
        for name in ('start.sh', 'start-auto.sh', 'start-4090.sh', 'start-cloud.sh', 'install.sh', 'install_rocm.sh'):
            shutil.copy2(SERVER / name, self.server / name)
        (self.server / 'sash').mkdir()
        (self.server / 'sash/server.py').touch()
        for name in ('auto_tune.py', 'host_resources.py'):
            shutil.copy2(SERVER / 'sash' / name, self.server / 'sash' / name)
        (self.server / 'sash/__init__.py').touch()
        self.model = self.root / "model ' 中文 $(touch SHOULD_NOT_EXIST)"
        self.model.mkdir()
        (self.model / 'config.json').write_text('{}')
        self.bin = self.root / 'bin'
        self.bin.mkdir()
        self.executable(self.bin / 'uname', '#!/bin/sh\ncase "$1" in -s) echo Linux;; -m) echo x86_64;; esac\n')
        self.executable(self.bin / 'nvidia-smi', '''#!/bin/sh
if [ "$1" = "--query-gpu=compute_cap" ]; then echo "$EARLY_CAP"; fi
exit "${FAIL_GPU:-0}"
''')
        self.executable(self.bin / 'apt-get', '#!/bin/sh\necho "$@" >> "$APT_LOG"\n')
        self.executable(self.bin / 'python3.13', '#!/bin/sh\nexit 1\n')
        for name in ('dpkg', 'c++', 'git', 'gcc', 'g++', 'make', 'pkg-config'):
            self.executable(self.bin / name, '#!/bin/sh\nexit 0\n')
        self.executable(self.bin / 'sudo', '#!/bin/sh\nexec "$@"\n')
        self.executable(self.bin / 'curl', '#!/bin/sh\necho "Unexpected network access" >&2\nexit 99\n')
        self.cuda = self.root / 'cuda space'
        (self.cuda / 'bin').mkdir(parents=True)
        self.executable(self.cuda / 'bin/nvcc', '#!/bin/sh\necho "Cuda compilation tools, release 13.0, V13.0"\n')
        python = self.server / '.venv/bin/python'
        python.parent.mkdir(parents=True)
        self.executable(python, f'#!{sys.executable}\n' + '''import json, os, sys
with open(os.environ['CALL_LOG'], 'a') as f:
    f.write(json.dumps({'args': sys.argv[1:], 'model': os.getenv('MODEL_PATH'),
                        'cuda': os.getenv('CUDA_HOME'), 'rocm': os.getenv('ROCM_PATH'),
                        'backend': os.getenv('ATTENTION_BACKEND'),
                        'venv': os.getenv('VIRTUAL_ENV'), 'pip_target': os.getenv('PIP_TARGET'),
                        'source_build': [os.getenv(k) for k in ('FLASH_ATTENTION_FORCE_BUILD','CAUSAL_CONV1D_FORCE_BUILD')],
                        'jobs': os.getenv('MAX_JOBS'),
                        'threads': [os.getenv(k) for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS')],
                        'capacity': os.getenv('MAX_LEN'),
                        'graph': os.getenv('UNIFIED_DECODE_GRAPH'),
                        'gpu_mask': os.getenv('CUDA_VISIBLE_DEVICES'),
                        'aotriton': os.getenv('TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL'),
                        'hsa_override': os.getenv('HSA_OVERRIDE_GFX_VERSION'),
                        'cwd': os.getcwd(),
                        'storage': {key: os.getenv(key) for key in ('UV_PYTHON_INSTALL_DIR',
                            'UV_CACHE_DIR', 'PIP_CACHE_DIR', 'TMPDIR', 'HF_HOME',
                            'TRITON_CACHE_DIR', 'TORCH_EXTENSIONS_DIR', 'CUDA_CACHE_PATH')}}) + '\\n')
if sys.argv[1:3] == ['-m', 'sash.auto_tune']:
    os.execv(sys.executable, [sys.executable, *sys.argv[1:]])
if 'get_device_capability' in ' '.join(sys.argv):
    print(os.getenv('GPU_ARCH', '120'))
if sys.argv[1:] == ['-']:
    print(os.environ['DOWNLOADED_MODEL'])
if os.getenv('FAIL_PIP') and sys.argv[1:3] == ['-m', 'pip']:
    sys.exit(17)
if os.getenv('FAIL_PREBUILT') and '-e' in sys.argv and '--no-binary=flash-attn,causal-conv1d' not in sys.argv:
    sys.exit(19)
if os.getenv('FAIL_SMOKE') and sys.argv[1:] == ['-m', 'sash.check_install', '--smoke']:
    sys.exit(18)
''')
        self.log = self.root / 'calls.jsonl'
        self.apt_log = self.root / 'apt.log'
        self.env = {**os.environ, 'PATH': f'{self.bin}:{os.environ["PATH"]}',
                    'APT_LOG': str(self.apt_log), 'CUDA_HOME': str(self.cuda), 'CALL_LOG': str(self.log)}
        for key in ('MODEL_PATH', 'MODEL_REPO', 'PYTHON_BIN', 'VENV_DIR', 'APP_DIR', 'MAX_JOBS',
                    'TMPDIR', 'HF_HOME', 'TRITON_CACHE_DIR', 'TORCH_EXTENSIONS_DIR',
                    'CUDA_CACHE_PATH', 'XDG_CACHE_HOME', 'ROCM_PATH',
                    'TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL', 'HSA_ENABLE_DXG_DETECTION',
                    'HSA_OVERRIDE_GFX_VERSION', 'ROCPROFILER_REGISTER_ENABLED'):
            self.env.pop(key, None)

    @staticmethod
    def executable(path, text):
        path.write_text(text)
        path.chmod(0o755)

    def run_script(self, name, *args, **env):
        return subprocess.run(['bash', str(self.server / name), *args],
                              env={**self.env, **env}, cwd=self.root,
                              stdin=subprocess.DEVNULL,
                              text=True, capture_output=True)

    def install(self, *args, **env):
        return self.run_script('install.sh', '--model-path', str(self.model), *args, **env)

    def calls(self):
        return [json.loads(line) for line in self.log.read_text().splitlines()]

    def simulate_ubuntu(self):
        # Use a synthetic release file, even when running on a newer WSL image.
        os_release = self.root / 'os-release'
        os_release.write_text('ID=ubuntu\nVERSION_ID="24.04"\n')
        self.env['TEST_OS_RELEASE'] = str(os_release)
        installer = self.server / 'install.sh'
        installer.write_text(installer.read_text().replace('/etc/os-release', '"$TEST_OS_RELEASE"'))

    def test_complete_ubuntu_image_needs_no_sudo_or_apt(self):
        self.simulate_ubuntu()
        self.executable(self.bin / 'sudo', '#!/bin/sh\nexit 85\n')
        result = self.install(PIP_TARGET='/bad', VIRTUAL_ENV='/other')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(self.apt_log.exists())
        self.assertEqual(self.calls()[-1]['venv'], str(self.server / '.venv'))
        self.assertIsNone(self.calls()[-1]['pip_target'])

    def test_only_missing_ubuntu_packages_are_requested(self):
        self.simulate_ubuntu()
        # Restrict PATH so even an installed system Git is invisible.
        for tool in ('bash', 'env', 'dirname', 'mkdir', 'grep', 'mv', 'readlink', 'mktemp', 'rm'):
            (self.bin / tool).symlink_to(shutil.which(tool))
        (self.bin / 'git').unlink()
        result = self.install(PATH=str(self.bin))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.apt_log.read_text().splitlines(), ['update', 'install -y git'])

    def test_unsupported_single_gpu_stops_before_system_install_or_pip(self):
        self.simulate_ubuntu()
        result = self.install(EARLY_CAP='8.6')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('detected SM86', result.stderr)
        self.assertFalse(self.log.exists())
        self.assertFalse(self.apt_log.exists())

    def test_mixed_gpu_hardware_defers_to_cuda_selected_arch(self):
        result = self.install(EARLY_CAP='8.0\n8.9', GPU_ARCH='89', CUDA_VISIBLE_DEVICES='1')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.calls()[-1]['gpu_mask'], '1')

    def test_stale_cuda_home_uses_saved_supported_toolkit(self):
        self.assertEqual(self.install().returncode, 0)
        other = self.root / 'cuda-13.2'
        (other / 'bin').mkdir(parents=True)
        self.executable(other / 'bin/nvcc', '#!/bin/sh\necho "release 13.2, V13.2"\n')
        result = self.run_script('install.sh', CUDA_HOME=str(other))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('Ignoring stale', result.stderr)
        self.assertEqual(self.calls()[-1]['cuda'], str(self.cuda))

    def test_stale_cuda_path_uses_compatible_nvcc_later_in_path(self):
        first = self.root / 'cuda-13.2'
        (first / 'bin').mkdir(parents=True)
        self.executable(first / 'bin/nvcc', '#!/bin/sh\necho "release 13.2, V13.2"\n')
        result = self.install(CUDA_HOME='/no-longer-mounted',
                              PATH=f"{first}/bin:{self.cuda}/bin:{self.env['PATH']}")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.calls()[-1]['cuda'], str(self.cuda))

    def test_failed_smoke_keeps_last_good_model_and_toolkit(self):
        self.assertEqual(self.install().returncode, 0)
        settings = self.server / '.install-cache/launch.env'
        before = settings.read_bytes()
        new_model = self.root / 'new_model'
        new_model.mkdir()
        (new_model / 'config.json').touch()
        result = self.run_script('install.sh', '--model-path', str(new_model), FAIL_SMOKE='1')
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(settings.read_bytes(), before)

    def test_prepare_env_ignores_missing_checkpoint_and_writes_only_cuda(self):
        result = self.run_script('install.sh', '--prepare-env', MODEL_PATH='/missing')
        self.assertEqual(result.returncode, 0, result.stderr)
        cache = self.server / '.install-cache'
        saved = cache / 'cuda.env'
        self.assertFalse((cache / 'launch.env').exists())
        self.assertNotIn('LUMINE_MODEL_PATH', saved.read_text())
        self.assertEqual(saved.stat().st_mode & 0o777, 0o600)
        parsed = subprocess.check_output(['bash', '-c', 'source "$1"; echo "$LUMINE_CUDA_HOME"',
                                          'bash', str(saved)], text=True)
        self.assertEqual(parsed.rstrip(), str(self.cuda))
        self.assertEqual(self.calls()[-1]['args'], ['-m', 'sash.check_install', '--smoke'])
        self.assertFalse(any(c['args'][:2] == ['-m', 'sash.server'] for c in self.calls()))

    def test_prepare_env_does_not_replace_saved_deployment_on_success_or_failure(self):
        self.assertEqual(self.install().returncode, 0)
        cache = self.server / '.install-cache'
        original = (cache / 'launch.env').read_bytes()
        self.assertEqual(self.run_script('install.sh', '--prepare-env').returncode, 0)
        prepared = (cache / 'cuda.env').read_bytes()
        self.assertEqual((cache / 'launch.env').read_bytes(), original)
        result = self.run_script('install.sh', '--prepare-env', FAIL_SMOKE='1')
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual((cache / 'launch.env').read_bytes(), original)
        self.assertEqual((cache / 'cuda.env').read_bytes(), prepared)

    def test_prepare_env_rejects_explicit_model_path(self):
        result = self.install('--prepare-env')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('mutually exclusive', result.stderr)
        self.assertFalse(self.log.exists())

    def test_repair_explicitly_requests_cuda_wheels(self):
        result = self.run_script('install.sh', '--prepare-env')
        self.assertEqual(result.returncode, 0, result.stderr)
        wheels = next(c['args'] for c in self.calls() if '--index-url' in c['args'])
        self.assertIn('torch==2.12.0+cu130', wheels)
        self.assertIn('torchvision==0.27.0+cu130', wheels)

    def test_project_install_retries_only_extensions_from_source(self):
        result = self.install(FAIL_PREBUILT='1', FLASH_ATTENTION_FORCE_BUILD='', CAUSAL_CONV1D_FORCE_BUILD='')
        self.assertEqual(result.returncode, 0, result.stderr)
        installs = [c for c in self.calls() if '-e' in c['args']]
        self.assertEqual(len(installs), 2)
        self.assertEqual(installs[1]['source_build'], ['TRUE', 'TRUE'])
        self.assertIn('--no-binary=flash-attn,causal-conv1d', installs[1]['args'])
        self.assertEqual(self.calls()[-1]['source_build'], ['', ''])

    def test_install_and_restart_preserve_literal_model_path(self):
        result = self.install()
        self.assertEqual(result.returncode, 0, result.stderr)
        result = self.run_script('start.sh', '--port', '8001')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.calls()[-1]['model'], str(self.model))
        self.assertEqual(self.calls()[-1]['cuda'], str(self.cuda))
        self.assertIn('8001', self.calls()[-1]['args'])
        self.assertFalse((self.root / 'SHOULD_NOT_EXIST').exists())

    def test_explicit_model_overrides_saved_path(self):
        self.assertEqual(self.install().returncode, 0)
        other = self.root / 'other model'
        other.mkdir()
        (other / 'config.json').touch()
        result = self.run_script('start.sh', MODEL_PATH=str(other))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.calls()[-1]['model'], str(other))

    def test_model_repo_download_is_not_masked_by_saved_path(self):
        self.assertEqual(self.install().returncode, 0)
        other = self.root / 'downloaded model'
        other.mkdir()
        (other / 'config.json').touch()
        result = self.run_script('start.sh', MODEL_REPO='owner/repo', DOWNLOADED_MODEL=str(other))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.calls()[-1]['model'], str(other))

    def test_failed_dependency_install_does_not_replace_saved_settings(self):
        self.assertEqual(self.install().returncode, 0)
        settings = self.server / '.install-cache/launch.env'
        before = settings.read_bytes()
        result = self.install(FAIL_PIP='1')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Installation failed', result.stderr)
        self.assertEqual(settings.read_bytes(), before)
        self.assertNotIn('Server installation complete', result.stdout)

    def test_gpu_failure_stops_before_installing_packages(self):
        result = self.install(FAIL_GPU='1')
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.log.exists())

    def test_missing_model_fails_before_installing_packages(self):
        result = self.run_script('install.sh', '--model-path', str(self.root / 'missing'))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('No config.json', result.stderr)
        self.assertFalse(self.log.exists())

    def test_hopper_installs_fa3(self):
        result = self.install(GPU_ARCH='90')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(any('subdirectory=hopper' in ' '.join(c['args']) for c in self.calls()))

    def test_ada_runs_gpu_checks_without_hopper_packages(self):
        result = self.install(GPU_ARCH='89', ATTENTION_BACKEND='fa3')
        self.assertEqual(result.returncode, 0, result.stderr)
        calls = self.calls()
        self.assertFalse(any('subdirectory=hopper' in ' '.join(c['args']) for c in calls))
        self.assertEqual(calls[-1]['args'], ['-m', 'sash.check_install', '--smoke'])
        self.assertIsNone(calls[-1]['backend'])
        self.assertTrue((self.server / '.install-cache/launch.env').is_file())
        self.assertIn('bash start-auto.sh quest', result.stdout)
        self.assertIn(calls[-1]['jobs'], ('1', '2', '3', '4'))

    def test_explicit_build_limit_is_preserved(self):
        result = self.install(MAX_JOBS='2')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.calls()[-1]['jobs'], '2')
        self.assertFalse(any('sash.auto_tune' in c['args'] for c in self.calls()))

    def mock_cuda(self):
        # Run the real auto_tune probe in the launcher subprocess, replacing only CUDA.
        (self.server / 'torch.py').write_text("""import os
from types import SimpleNamespace
version = SimpleNamespace(hip=None)
cuda = SimpleNamespace(
    is_available=lambda: True, current_device=lambda: 0,
    get_device_name=lambda i: 'Fake NVIDIA GPU',
    get_device_capability=lambda i: divmod(int(os.getenv('GPU_ARCH', '89')), 10),
    mem_get_info=lambda i: (int(os.getenv('FREE_MIB', '22200')) << 20, 48 << 30),
)
""")

    def test_auto_preset_keeps_device_mask_and_uses_effective_budget(self):
        self.mock_cuda()
        for arch, free, preset, length, frames, history, interval in (
                ('89', '20000', 'quest', 131072, 120, 15, 25),
                ('120', '20000', 'analysis', 131072, 120, 15, 1),
                ('89', '17400', 'analysis', 65536, 48, 8, 1),
                ('90', '17400', 'balanced', 65536, 48, 8, 120),
                ('120', '14500', 'compact', 32768, 22, 6, 25),
                ('89', '19999', 'compact', 65536, 48, 8, 25),
                ('89', '14800', 'instant', 32768, 22, None, None)):
            with self.subTest(arch=arch, preset=preset):
                result = self.run_script('start-auto.sh', preset, GPU_ARCH=arch, FREE_MIB=free,
                                         MODEL_PATH=str(self.model), CUDA_VISIBLE_DEVICES='GPU-test',
                                         OMP_NUM_THREADS='100', UNIFIED_DECODE_GRAPH='1', MAX_LEN='400000')
                self.assertEqual(result.returncode, 0, result.stderr)
                call = self.calls()[-1]
                args = call['args']
                self.assertEqual(args[:2], ['-m', 'sash.server'])
                self.assertIn(f'cloud-auto-{preset}', args)
                self.assertEqual(call['gpu_mask'], 'GPU-test')
                self.assertEqual(call['capacity'], str(length))
                self.assertEqual(call['graph'], '0' if arch == '89' else None)
                self.assertEqual(len(set(call['threads'])), 1)
                self.assertTrue(1 <= int(call['threads'][0]) <= 8)
                self.assertEqual(args[args.index('--action-window-frames') + 1], str(frames))
                if history is None:
                    self.assertIn('--no-reasoning', args)
                else:
                    self.assertEqual(args[args.index('--reasoning-history-rounds') + 1], str(history))
                    self.assertEqual(args[args.index('--force-thinking-steps') + 1], str(interval))

    def test_auto_preview_and_low_vram_do_not_load_weights(self):
        self.mock_cuda()
        preview = self.run_script('start-auto.sh', '--dry-run')
        self.assertEqual(preview.returncode, 0, preview.stderr)
        self.assertIn('MAX_LEN=131072', preview.stdout)
        for extra, message in ((dict(FREE_MIB='9999'), '<14 GiB'), (dict(GPU_ARCH='86'), 'SM86')):
            result = self.run_script('start-auto.sh', **extra)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(message, result.stderr)
        self.assertTrue(all(c['args'] == ['-m', 'sash.auto_tune'] for c in self.calls()))
        smoke = self.run_script('start-auto.sh', '--smoke', FREE_MIB='9999')
        self.assertEqual(smoke.returncode, 0, smoke.stderr)
        self.assertEqual(self.calls()[-1]['args'], ['-m', 'sash.check_install', '--smoke'])

    def test_ada_smoke_does_not_require_checkpoint_or_start_http(self):
        result = self.run_script('start-4090.sh', '--smoke')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual([c['args'] for c in self.calls()], [['-m', 'sash.check_install', '--smoke']])

    def test_ada_bench_reuses_checkpoint_and_never_starts_http(self):
        self.assertEqual(self.install(GPU_ARCH='89').returncode, 0)
        result = self.run_script('start-4090.sh', '--bench')
        self.assertEqual(result.returncode, 0, result.stderr)
        calls = self.calls()
        self.assertEqual(calls[-1]['args'], ['tests/bench_context.py', '--summary'])
        self.assertEqual(calls[-1]['model'], str(self.model))
        self.assertFalse(any(c['args'][:2] == ['-m', 'sash.server'] for c in calls))

    def test_unsupported_arch_stops_before_compiling_extensions(self):
        result = self.install(GPU_ARCH='86')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('detected SM86', result.stderr)
        self.assertFalse(any('--no-build-isolation' in c['args'] for c in self.calls()))
        self.assertFalse((self.server / '.install-cache/launch.env').exists())

    def test_install_does_not_start_server_and_repeat_reuses_settings(self):
        result = self.install(MODEL_PATH='/old/environment/model')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(any(c['args'][:2] == ['-m', 'sash.server'] for c in self.calls()))
        result = self.run_script('install.sh')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(any(c['args'][:2] == ['-m', 'sash.server'] for c in self.calls()))
        result = self.run_script('start.sh')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.calls()[-1]['model'], str(self.model))

    def test_first_install_creates_python_environment_with_uv(self):
        template = self.root / 'python-template'
        shutil.copy2(self.server / '.venv/bin/python', template)
        shutil.rmtree(self.server / '.venv')
        self.executable(self.bin / 'uv', f'#!{sys.executable}\n' + '''import os, sys
from pathlib import Path
assert sys.argv[1:5] == ['venv', '--python', '3.13', '--seed'], sys.argv
target = Path(sys.argv[5]) / 'bin/python'
target.parent.mkdir(parents=True)
target.write_text(Path(os.environ['PYTHON_TEMPLATE']).read_text())
target.chmod(0o755)
''')
        result = self.install(PYTHON_TEMPLATE=str(template))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue((self.server / '.install-cache/launch.env').is_file())

    def test_local_python313_bootstraps_without_downloading_uv(self):
        template = self.root / 'python-template'
        shutil.copy2(self.server / '.venv/bin/python', template)
        shutil.rmtree(self.server / '.venv')
        self.executable(self.bin / 'python3.13', '''#!/bin/sh
if [ "$1" = "-c" ]; then exit 0; fi
[ "$1 $2" = "-m venv" ] || exit 89
mkdir -p "$3/bin"
cp "$PYTHON_TEMPLATE" "$3/bin/python"
''')
        self.executable(self.bin / 'uv', '#!/bin/sh\nexit 89\n')
        result = self.install(PYTHON_TEMPLATE=str(template))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue((self.server / '.venv/bin/python').is_file())

    def test_install_and_runtime_caches_follow_project_directory(self):
        result = self.install()
        self.assertEqual(result.returncode, 0, result.stderr)
        cache = self.server / '.install-cache'
        for key in ('UV_PYTHON_INSTALL_DIR', 'UV_CACHE_DIR', 'PIP_CACHE_DIR', 'TMPDIR',
                    'TRITON_CACHE_DIR', 'TORCH_EXTENSIONS_DIR', 'CUDA_CACHE_PATH'):
            self.assertTrue(Path(self.calls()[-1]['storage'][key]).is_relative_to(cache), key)
        result = self.run_script('start.sh')
        self.assertEqual(result.returncode, 0, result.stderr)
        for key in ('TMPDIR', 'HF_HOME', 'TRITON_CACHE_DIR', 'TORCH_EXTENSIONS_DIR', 'CUDA_CACHE_PATH'):
            self.assertTrue(Path(self.calls()[-1]['storage'][key]).is_relative_to(cache), key)

    def test_install_rocm_and_start_preserve_settings_and_caches(self):
        rocm = self.root / 'rocm space'
        (rocm / 'bin').mkdir(parents=True)
        (rocm / 'lib').mkdir(parents=True)
        # Missing --model-path in non-interactive mode must fail rather than guessing $HOME/models.
        missing = self.run_script('install_rocm.sh', ROCM_PATH=str(rocm))
        self.assertNotEqual(missing.returncode, 0)
        self.assertIn('--model-path', missing.stderr)

        result = self.run_script(
            'install_rocm.sh', '--model-path', str(self.model),
            ROCM_PATH=str(rocm), HSA_OVERRIDE_GFX_VERSION='11.0.0',
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        cache = self.server / '.install-cache'
        for key in ('TMPDIR', 'HF_HOME', 'TRITON_CACHE_DIR', 'TORCH_EXTENSIONS_DIR', 'CUDA_CACHE_PATH'):
            self.assertTrue(Path(self.calls()[-1]['storage'][key]).is_relative_to(cache), key)
        self.assertEqual(self.calls()[-1]['args'], ['-m', 'sash.check_install', '--smoke'])
        self.assertEqual(self.calls()[-1]['hsa_override'], '11.0.0')
        self.assertEqual((cache / 'launch.env').stat().st_mode & 0o777, 0o600)

        # Re-running install_rocm.sh without arguments reuses saved model, ROCm, and override settings.
        repeat = self.run_script('install_rocm.sh')
        self.assertEqual(repeat.returncode, 0, repeat.stderr)
        self.assertEqual(self.calls()[-1]['rocm'], str(rocm))
        self.assertEqual(self.calls()[-1]['hsa_override'], '11.0.0')

        result = self.run_script('start.sh', '--port', '8002')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.calls()[-1]['model'], str(self.model))
        self.assertEqual(self.calls()[-1]['rocm'], str(rocm))
        self.assertEqual(self.calls()[-1]['aotriton'], '1')
        self.assertEqual(self.calls()[-1]['hsa_override'], '11.0.0')
        self.assertIn('8002', self.calls()[-1]['args'])
        self.assertFalse((self.root / 'SHOULD_NOT_EXIST').exists())

    def test_install_rocm_creates_cache_dir_when_all_caches_overridden(self):
        rocm = self.root / 'rocm-ext'
        (rocm / 'bin').mkdir(parents=True)
        (rocm / 'lib').mkdir(parents=True)
        ext = self.root / 'ext-cache'
        result = self.run_script(
            'install_rocm.sh', '--model-path', str(self.model),
            ROCM_PATH=str(rocm),
            XDG_CACHE_HOME=str(ext / 'xdg'),
            HF_HOME=str(ext / 'hf'),
            TMPDIR=str(ext / 'tmp'),
            TORCH_EXTENSIONS_DIR=str(ext / 'ext'),
            TRITON_CACHE_DIR=str(ext / 'triton'),
            CUDA_CACHE_PATH=str(ext / 'cuda'),
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue((self.server / '.install-cache/launch.env').is_file())


if __name__ == '__main__':
    unittest.main()
