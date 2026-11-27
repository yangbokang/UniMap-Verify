import unittest

import torch

from evaluate import select_youden_threshold
from model import ProtoDiscNet, PrototypeBank, fuse_patch_scores


class PaperProtocolTest(unittest.TestCase):
    def test_youden_tie_selects_a_finite_threshold(self):
        threshold = select_youden_threshold([0, 0, 1, 1], [0.8, 0.7, 0.2, 0.1])
        self.assertNotEqual(threshold, float("inf"))

    def test_validation_stats_keep_pair_scores_comparable(self):
        disc = torch.tensor([[0.2, 0.4], [0.6, 0.8]])
        proto = torch.tensor([[0.1, 0.3], [0.5, 0.7]])
        stats = {"disc_min": 0.0, "disc_max": 1.0, "prototype_min": 0.0, "prototype_max": 1.0}
        fused = fuse_patch_scores(disc, proto, stats)
        self.assertGreater(fused[1].max().item(), fused[0].max().item())
        self.assertAlmostEqual(fused[0, 0].item(), 0.17, places=5)

    def test_curriculum_reaches_final_epoch_probability(self):
        net = ProtoDiscNet.__new__(ProtoDiscNet)
        torch.nn.Module.__init__(net)
        net.device = torch.device("cpu")
        net.epochs = 50
        net.use_curriculum = True
        net.curriculum_start = 0.2
        net.curriculum_end = 0.9
        self.assertAlmostEqual(net._hard_mining_probability(0), 0.2)
        self.assertAlmostEqual(net._hard_mining_probability(49), 0.9)

    def test_hard_negatives_share_group_and_never_self_pair(self):
        net = ProtoDiscNet.__new__(ProtoDiscNet)
        torch.nn.Module.__init__(net)
        net.device = torch.device("cpu")
        labels = torch.tensor([1, 1, 2, 2, 3])
        for _ in range(30):
            indices = net._negative_indices(labels, len(labels), 1.0)
            self.assertTrue(torch.all(indices != torch.arange(len(labels))))
            self.assertEqual(labels[indices[0]].item(), 1)
            self.assertEqual(labels[indices[1]].item(), 1)
            self.assertEqual(labels[indices[2]].item(), 2)
            self.assertEqual(labels[indices[3]].item(), 2)
            self.assertNotEqual(indices[4].item(), 4)

    def test_empty_prototype_slots_are_not_retrieved(self):
        bank = PrototypeBank(embed_dim=2, num_prototypes=2)
        with torch.no_grad():
            bank.key_prototypes.copy_(torch.tensor([[1.0, 0.0], [0.0, 1.0]]))
            bank.value_prototypes.copy_(torch.tensor([[1.0, 0.0], [0.0, 1.0]]))
            bank.active.copy_(torch.tensor([True, False]))
            bank.initialized.fill_(True)
        indices, _ = bank.assign_keys(torch.tensor([[0.0, 1.0]]))
        self.assertEqual(indices.item(), 0)


if __name__ == "__main__":
    unittest.main()
