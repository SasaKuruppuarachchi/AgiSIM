from pathlib import Path
import tempfile
import unittest

from agipix_asset_paths import local_asset_path


class AssetPathTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / "Assets/Isaac/6.3"
        self.asset = self.root / "Isaac/Environments/Office/desk.usd"
        self.asset.parent.mkdir(parents=True)
        self.asset.touch()

    def test_missing_pack_path_moves_to_the_local_root(self):
        for old in ("/home/other/isaac_sim_assets/Assets/Isaac/6.0/Isaac/Environments/Office/desk.usd",
                    "omniverse://localhost/NVIDIA/Assets/Isaac/2023.1.1/Isaac/Environments/Office/desk.usd"):
            self.assertEqual(local_asset_path(old, self.root), str(self.asset))

    def test_existing_unknown_and_relative_paths_stay(self):
        for path in (str(self.asset), "./textures/sky.hdr", "OmniPBR.mdl", "",
                     "/home/other/isaac_sim_assets/Assets/Isaac/6.0/Isaac/not_in_the_pack.usd"):
            self.assertEqual(local_asset_path(path, self.root), path)

    def test_remote_root_is_used_without_a_file_check(self):
        self.assertEqual(local_asset_path("/home/other/Assets/Isaac/6.0/NVIDIA/Assets/sky.hdr", "https://host/Assets/Isaac/6.3"),
                         "https://host/Assets/Isaac/6.3/NVIDIA/Assets/sky.hdr")


if __name__ == "__main__":
    unittest.main()
