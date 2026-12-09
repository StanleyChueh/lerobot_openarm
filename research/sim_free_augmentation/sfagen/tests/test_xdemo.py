"""R37: transfer_masks must keep its object ids (the HF processor empties the obj_ids list it is given)."""
import unittest
from unittest import mock
import numpy as np, torch
from sfagen import segment


class _Proc:
    def init_video_session(self, **k):
        return mock.Mock(obj_ids=[])

    def add_inputs_to_inference_session(self, sess, frame_idx, obj_ids, input_masks):
        sess.obj_ids += list(obj_ids); self.masks = input_masks; obj_ids.clear()   # mimic the HF side effect

    def post_process_masks(self, pm, original_sizes, binarize):
        return [torch.tensor(np.stack(self.masks))[:, None]]


class _Model:
    def __call__(self, **k):
        return None

    def propagate_in_video_iterator(self, sess, start_frame_idx):
        return [mock.Mock(frame_idx=0, pred_masks=None), mock.Mock(frame_idx=1, pred_masks=None)]


class TransferIds(unittest.TestCase):
    def test_ids_survive(self):
        m = [np.zeros((4, 5), bool) for _ in range(3)]; m[1][1, 1] = True
        with mock.patch.dict(segment._VIDEO_MODELS, {(segment.MODEL, "cpu"): (_Model(), _Proc())}):
            out = segment.transfer_masks(np.zeros((4, 5, 3), np.uint8), m, np.zeros((4, 5, 3), np.uint8), "cpu")
        self.assertEqual(len(out), 3); self.assertTrue(out[1][1, 1]); self.assertFalse(out[0].any())


if __name__ == "__main__":
    unittest.main()
