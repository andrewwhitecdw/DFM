import numpy as np
import torch
from unittest.mock import patch

from dfm.src.megatron.data.dit.dit_taskencoder import DiTTaskEncoder


class _TestDiTTaskEncoder(DiTTaskEncoder):
    def __init__(self, text_embedding_max_length=4):
        # Avoid heavy base-class init; set only attributes required by encode_sample.
        self.patch_spatial = 2
        self.patch_temporal = 1
        self.seq_length = 1024
        self.text_embedding_max_length = text_embedding_max_length
        self.max_frames = None
        self.packing_buffer_size = None


def _encode(text_len, max_len):
    encoder = _TestDiTTaskEncoder(text_embedding_max_length=max_len)
    # C=1, T=2, H=2, W=2 with patch_spatial=2, patch_temporal=1 -> seq_len=2
    video = torch.randn(1, 1, 2, 2, 2).to(torch.bfloat16)
    text = np.zeros((text_len, 8), dtype=np.float32)
    sample = {
        "pth": video,
        "json": {},
        "pickle": text,
        "__key__": "test_key",
        "__restore_key__": "test_key",
        "__subflavors__": [],
    }

    with patch("dfm.src.megatron.data.dit.dit_taskencoder.parallel_state") as mock_ps:
        mock_ps.get_tensor_model_parallel_world_size.return_value = 1
        mock_ps.get_context_parallel_world_size.return_value = 1
        return encoder.encode_sample(sample)


def test_truncated_text_embedding_updates_mask_length():
    result = _encode(text_len=10, max_len=4)
    assert result.context_embeddings.shape == (64, 8)
    assert result.context_mask.shape == (64,)
    assert result.context_mask.sum().item() == 4.0
    assert result.seq_len_kv.item() == 4
    assert result.seq_len_kv_padded.item() == 64


def test_untruncated_text_embedding_mask_length():
    result = _encode(text_len=4, max_len=8)
    assert result.context_embeddings.shape == (64, 8)
    assert result.context_mask.shape == (64,)
    assert result.context_mask.sum().item() == 4.0
