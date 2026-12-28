"""Check the real startup parser up to engine initialization, without GPU imports."""
import argparse
import ast
import contextlib
import io
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sash import config


class EngineReady(Exception):
    pass


class SamplingCliTests(unittest.TestCase):
    def run_startup(self, flags, env=None):
        source = ast.parse((ROOT / 'sash/server.py').read_text(encoding='utf-8'))
        main = next(node for node in source.body
                    if isinstance(node, ast.FunctionDef) and node.name == 'main')

        def init_engine():
            # Capture the settings at the exact point the executor will read them.
            self.settings = config.snapshot()
            raise EngineReady

        ns = dict(argparse=argparse, config=config, math=math, os=os,
                  _install_log_handlers=lambda _: None, init_engine=init_engine)
        self.startup = ns
        exec(compile(ast.Module(body=[main], type_ignores=[]), 'server.py', 'exec'), ns)
        with patch.dict(os.environ, env or {}, clear=True), patch.object(sys, 'argv', ['server', *flags]):
            ns['main']()

    def test_cloud_presets_reach_real_startup_parser(self):
        bash = os.getenv('GIT_BASH') if os.name == 'nt' else shutil.which('bash')
        if not bash:
            self.skipTest('Requires Bash (set GIT_BASH on Windows)')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ('start-32g.sh', 'start-4090.sh', 'start-cloud.sh'):
                shutil.copyfile(ROOT / name, root / name)
            gpu_probe = root / 'nvidia-smi'
            gpu_probe.write_text('#!/bin/sh\necho "mock GPU probe"\nexit 1\n', encoding='utf-8', newline='\n')
            gpu_probe.chmod(0o755)
            # Stand in only for the heavyweight installer / model loader.
            (root / 'start.sh').write_text(
                'printf "ENV %s %s %s %s %s\\n" "$SERVER_HOST" "$PORT" "$MAX_LEN" "$KV_CACHE_DTYPE" "$TP_SIZE"\n'
                'printf "ADA %s %s %s %s %s %s\\n" "$FUSED_DECODE_NSPLIT" "$UNIFIED_DECODE_GRAPH" '
                '"$FUSED_FP8_DECODE" "$VIT_FP8_OPT" "$VISION_FEATURE_CACHE" "${ATTENTION_BACKEND:-auto}"\n'
                'printf "ARG %s\\n" "$@"\n', encoding='utf-8', newline='\n')

            def launch(*args, gpu='4090', **settings):
                env = {**os.environ, 'MAX_LEN': '8192', 'KV_CACHE_DTYPE': 'bf16', 'PORT': '8123',
                       'ATTENTION_BACKEND': 'fa3', 'FUSED_DECODE_NSPLIT': '66',
                       'UNIFIED_DECODE_GRAPH': '1', 'FUSED_FP8_DECODE': '1',
                       'VIT_FP8_OPT': '1', 'VISION_FEATURE_CACHE': '1', **settings}
                env['PATH'] = str(root) + os.pathsep + env['PATH']
                env.pop('SERVER_HOST', None)
                return subprocess.run([bash, f'start-{gpu}.sh', *args], cwd=root, env=env,
                                      capture_output=True, text=True, timeout=15)

            for preset, capacity, reasoning, frames, interval, history in (
                ('quest', 131072, True, 120, 25, 15),
                ('analysis', 131072, True, 120, 1, 15),
                ('balanced', 131072, True, 120, 120, 15),
                ('instant', 131072, False, 64, -1, None),
                ('compact', 65536, True, 48, 25, 8),
            ):
                with self.subTest(preset=preset):
                    result = launch(preset)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn(f'ENV 127.0.0.1 8123 {capacity} fp8 1', result.stdout)
                    self.assertIn('ADA 32 0 0 0 0 auto', result.stdout)
                    args = [s[4:] for s in result.stdout.splitlines() if s.startswith('ARG ')]
                    self.assertIn('cloud-4090-' + preset, args)
                    with self.assertRaises(EngineReady):
                        self.run_startup(args, {'MAX_LEN': str(capacity), 'FORCE_THINKING_STEPS': '77'})
                    self.assertEqual(self.startup['_reasoning'], reasoning)
                    self.assertEqual(self.startup['_action_window_frames'], frames)
                    self.assertEqual(self.startup['_force_thinking_steps'], interval)
                    self.assertEqual(self.startup['_kv_window'], capacity)
                    if reasoning:
                        self.assertEqual(self.startup['_reasoning_history_rounds'], history)
            legacy = launch(gpu='32g')
            self.assertEqual(legacy.returncode, 0, legacy.stderr)
            self.assertIn('ARG cloud-32g-quest', legacy.stdout)
            self.assertIn('ADA 66 1 1 1 1 fa3', legacy.stdout)
            self.assertIn('ADA 32 0 0 0 0 portable', launch(ATTENTION_BACKEND='portable').stdout)
            preview = launch('--dry-run')
            self.assertEqual(preview.returncode, 0)
            self.assertIn('preset=quest', preview.stdout)
            self.assertNotIn('ENV ', preview.stdout)
            self.assertNotIn('mock GPU probe', preview.stdout)
            for args in [('unknown',), ('quest', 'instant'), ('--bench', '--smoke'), ('--dry-run', '--bench')]:
                self.assertEqual(launch(*args).returncode, 2)
            self.assertEqual(launch(PORT='65536').returncode, 2)

    def test_flags_override_environment_before_engine_initialization(self):
        with self.assertRaises(EngineReady):
            self.run_startup([
                '--reasoning-temperature', '0.7', '--reasoning-top-p', '0.8',
                '--action-temperature', '0.9', '--action-top-p', '1.0',
            ], dict(REASONING_TEMPERATURE='1.2', REASONING_TOP_P='0.5',
                    ACTION_TEMPERATURE='1.3', ACTION_TOP_P='0.6'))
        for name, value in [('REASONING_TEMPERATURE', '0.7'), ('REASONING_TOP_P', '0.8'),
                            ('ACTION_TEMPERATURE', '0.9'), ('ACTION_TOP_P', '1.0')]:
            self.assertEqual(self.settings[name], value)

    def test_omitted_flags_preserve_environment_and_defaults(self):
        with self.assertRaises(EngineReady):
            self.run_startup(['--no-reasoning'], {'ACTION_TOP_P': '0.85'})
        self.assertEqual(self.settings['ACTION_TOP_P'], '0.85')
        self.assertEqual(self.settings['REASONING_TOP_P'], '0.95')
        self.assertEqual(self.settings['ACTION_TEMPERATURE'], '1.0')

    def test_invalid_values_fail_before_engine_initialization(self):
        for flag in ('--reasoning-temperature', '--action-temperature',
                     '--reasoning-top-p', '--action-top-p'):
            values = ['0', '-1', 'nan', 'inf', 'oops']
            if flag.endswith('top-p'):
                values.append('1.1')
            for value in values:
                with self.subTest(flag=flag, value=value), contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as result:
                        self.run_startup([flag, value])
                    self.assertEqual(result.exception.code, 2)

    def test_reasoning_sampling_flags_rejected_with_no_reasoning(self):
        for flag, value in (('--reasoning-temperature', '0.8'), ('--reasoning-top-p', '0.9')):
            with self.subTest(flag=flag), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as result:
                    self.run_startup(['--no-reasoning', flag, value])
                self.assertEqual(result.exception.code, 2)


if __name__ == '__main__':
    unittest.main()
