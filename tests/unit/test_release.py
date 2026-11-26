import ast
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile
import unittest

from humble.envs.paths import WorkspacePaths
from humble.tools.setup import extract_assets

ROOT = Path(__file__).resolve().parents[2]


class ReleaseTest(unittest.TestCase):
    def test_frozen_controller_source_is_identical_to_the_resource_manifest(self):
        from humble.envs.robots.g1 import realmimic
        p = WorkspacePaths.discover()
        manifest = json.loads(p.robot_resources('g1').read_text())
        self.assertEqual(hashlib.sha256(Path(realmimic.__file__).read_bytes()).hexdigest(),
                         manifest['frozen_controller_sha256'])
        controller=next(n for n in ast.parse(Path(realmimic.__file__).read_text()).body if isinstance(n,ast.ClassDef))
        self.assertEqual(hashlib.sha256(ast.dump(controller,include_attributes=False).encode()).hexdigest(),manifest['controller_implementation_sha256'])

    def test_default_download_does_not_include_training_data_or_pytorch_weights(self):
        manifest = json.loads(WorkspacePaths.discover().robot_resources('g1').read_text())
        self.assertTrue(manifest['prepared_files'])
        self.assertTrue(any(e['path'].endswith('policy.onnx') for e in manifest['resources']))
        self.assertTrue(all(e['root'] == 'ckpt' and not e['path'].endswith('.pt') for e in manifest['resources']))

    def test_asset_extraction_rejects_traversal_and_links(self):
        for name, kind in [('../outside', tarfile.REGTYPE), ('/absolute', tarfile.REGTYPE), ('link', tarfile.SYMTYPE)]:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                archive = Path(directory) / 'bad.tar.gz'
                with tarfile.open(archive, 'w:gz') as out:
                    info = tarfile.TarInfo(name);info.type = kind
                    if kind == tarfile.REGTYPE:
                        info.size = 1;out.addfile(info, io.BytesIO(b'x'))
                    else:
                        info.linkname = '/outside';out.addfile(info)
                with self.assertRaises(ValueError):extract_assets(archive, Path(directory) / 'assets')

    def test_readme_contains_only_the_agreed_logo_title_and_introduction(self):
        readme = (ROOT / 'README.md').read_text()
        self.assertIn('media/humble.svg', readme)
        self.assertEqual(readme.count('# '), 1)
        self.assertIn('# Humanoid Manipulation Benchmark for Learning and Evaluation', readme)
        self.assertIn('HUMBLE is a benchmark for learning and evaluating generalist humanoid manipulation across diverse whole-body interaction tasks.', readme)

    def test_publishable_files_exclude_agents_docs_and_large_artifacts(self):
        paths = subprocess.check_output(['git', 'ls-files', '--cached', '--others', '--exclude-standard'], cwd=ROOT, text=True).splitlines()
        paths=[p for p in paths if (ROOT/p).is_file()]
        forbidden = {'agents.md', 'agent.md', 'claude.md', 'gemini.md', 'notice', 'citation.cff', 'changelog.md', 'contributing.md'}
        excluded_parts = {'.agents', '.codex', '.claude', 'docs', 'node_modules', '__pycache__'}
        binary = {'.pt', '.pth', '.onnx', '.npz', '.npy', '.mjb', '.glb', '.stl', '.obj', '.bin', '.mp4'}
        for name in paths:
            path = Path(name)
            self.assertNotIn(path.name.lower(), forbidden, name)
            self.assertFalse(set(path.parts) & excluded_parts, name)
            self.assertNotIn(path.suffix.lower(), binary, name)
            self.assertLess((ROOT / path).stat().st_size, 1_000_000, name)
        self.assertIn('src/humble/tools/teleop/viewer.py', paths)
        self.assertIn('src/humble/envs/robots/g1/resources.json', paths)
        self.assertEqual([p for p in paths if Path(p).parts[0]=='assets'],['assets/.gitkeep'])
        self.assertFalse((ROOT/'src/agentic_humanoid').exists())
        self.assertFalse((ROOT/'src/humble/envs/controllers').exists())


if __name__ == '__main__':
    unittest.main()
