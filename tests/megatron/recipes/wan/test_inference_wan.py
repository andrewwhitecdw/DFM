import unittest
from unittest import mock

from examples.megatron.recipes.wan.inference_wan import _get_dist_rank


class TestGetDistRank(unittest.TestCase):
    def test_returns_default_when_dist_not_initialized(self):
        with mock.patch("examples.megatron.recipes.wan.inference_wan.dist") as mock_dist:
            mock_dist.is_initialized.return_value = False
            mock_dist.get_rank.side_effect = RuntimeError(
                "Default process group has not been initialized"
            )
            self.assertEqual(_get_dist_rank(0), 0)
            mock_dist.is_initialized.assert_called_once()
            mock_dist.get_rank.assert_not_called()

    def test_returns_dist_rank_when_initialized(self):
        with mock.patch("examples.megatron.recipes.wan.inference_wan.dist") as mock_dist:
            mock_dist.is_initialized.return_value = True
            mock_dist.get_rank.return_value = 2
            self.assertEqual(_get_dist_rank(0), 2)
            mock_dist.is_initialized.assert_called_once()
            mock_dist.get_rank.assert_called_once()


if __name__ == "__main__":
