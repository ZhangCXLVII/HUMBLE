import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from humble.envs.contracts import MotionReference
from humble.envs.paths import WorkspacePaths


class ContractsTest(unittest.TestCase):
    def test_reference_rejects_wrong_schema_and_nonfinite_values(self):
        with self.assertRaises(ValueError):MotionReference(np.zeros((10,70)))
        invalid=np.zeros((10,71));invalid[2,3]=np.nan
        with self.assertRaises(ValueError):MotionReference(invalid)
        self.assertEqual(MotionReference(np.zeros((10,71))).dt,.02)

    def test_only_the_dedicated_assets_directory_can_live_in_repo(self):
        with tempfile.TemporaryDirectory() as temp:
            repo=Path(temp)/"repo";repo.mkdir()
            for variable in ["HUMBLE_ASSETS_ROOT","HUMBLE_DATASET_ROOT","HUMBLE_CKPT_ROOT","HUMBLE_RUNTIME_ROOT"]:
                with self.subTest(variable=variable):
                    with patch.dict(os.environ,{"HUMBLE_REPO_ROOT":str(repo),variable:str(repo/"large-files")}):
                        with self.assertRaises(ValueError):WorkspacePaths.discover()

    def test_default_assets_are_lowercase_and_inside_the_checkout(self):
        with tempfile.TemporaryDirectory() as temp:
            repo=(Path(temp)/'HUMBLE').resolve();repo.mkdir()
            with patch.dict(os.environ,{'HUMBLE_REPO_ROOT':str(repo)},clear=True):
                paths=WorkspacePaths.discover()
                self.assertEqual(paths.assets,repo/'assets')
                self.assertEqual(paths.runtime,repo.parent/'runtime')
                self.assertEqual(paths.ckpt,repo.parent/'CKPT')
                self.assertEqual(paths.dataset,repo.parent/'Dataset')

    def test_future_logs_stay_near_their_checkpoint_without_creating_directories(self):
        paths=WorkspacePaths(Path('/workspace/repo'),Path('/workspace/Assets'),Path('/workspace/Dataset'),Path('/workspace/CKPT'),Path('/workspace/runtime'))
        p=paths.run_paths("diffusion-baseline-001")
        self.assertEqual(p['checkpoints'],Path('/workspace/CKPT/sys2/diffusion-baseline-001'))
        self.assertEqual(p['logs'],p['checkpoints']/'logs')
        with self.assertRaises(ValueError):paths.run_paths("../../repo")

    def test_resource_roots_and_all_weight_locations(self):
        paths=WorkspacePaths(Path('/workspace/repo'),Path('/workspace/Assets'),Path('/workspace/Dataset'),Path('/workspace/CKPT'),Path('/workspace/runtime'))
        self.assertEqual(paths.weights,paths.ckpt/'realmimic/g1_86k')
        self.assertEqual(paths.resource_root('dataset'),paths.dataset)
        self.assertEqual(paths.scenes,paths.assets/'scenes')
        with self.assertRaises(ValueError):paths.resource_root('legacy-root')


if __name__=="__main__":unittest.main()
