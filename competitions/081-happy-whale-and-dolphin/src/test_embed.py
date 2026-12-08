import numpy as np
import torch
from embed import EMBEDDING_DIM, IMAGE_SIZE, encode_batch, preprocess, resnet18_encoder
from torchvision.models import resnet18


def test_frozen_resnet18_is_l2_normalized() -> None:
    torch.manual_seed(42)
    model = resnet18_encoder(resnet18(weights=None).state_dict())
    image = np.zeros((30, 40, 3), dtype=np.uint8)
    image[..., 0] = 255
    batch = preprocess(image)[None, :]
    assert batch.shape == (1, 3, IMAGE_SIZE, IMAGE_SIZE)
    encoded = encode_batch(model, batch)
    assert encoded.shape == (1, EMBEDDING_DIM)
    assert np.allclose(np.linalg.norm(encoded, axis=1), 1.0, atol=1e-5)
    assert all(not parameter.requires_grad for parameter in model.parameters())
