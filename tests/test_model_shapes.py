"""
    Purpose:
        Forward-pass tensor-shape tests for the model_zoo networks. These
        don't need CARLA, training data, or a GPU -- just confirm each
        model's forward pass produces the expected output shape given the
        input shape it's actually built for.

        Shared building blocks (BaseModel and friends) are tested
        separately in test_custom_layers.py.
"""
import pytest
import torch

from model_zoo.models import CNN_LIN, CNN_RNN, CNNgroup_LIN, CNNgroup_RNN, VitNetwork

DEVICE = torch.device('cpu')
BATCH_SIZE = 4
SEQUENCE_LENGTH = 5


@pytest.mark.parametrize("model_cls", [CNN_LIN, CNNgroup_LIN])
class TestSingleFrameModels:
    """CNN_LIN / CNNgroup_LIN: single-image input, no temporal memory."""

    def test_forward_output_shape(self, model_cls):
        model = model_cls(DEVICE, 'single')
        model.backbone()
        x = torch.rand(BATCH_SIZE, *model.image_shape)
        out = model.forward(x)
        assert out.shape == (BATCH_SIZE, 2)


@pytest.mark.parametrize("model_cls", [CNN_RNN, CNNgroup_RNN])
class TestSequenceModels:
    """CNN_RNN / CNNgroup_RNN: (batch, sequence, channels, height, width)
    input, since these models fold a frame sequence through an LSTM."""

    def test_forward_output_shape(self, model_cls):
        model = model_cls(DEVICE, 'single')
        model.backbone()
        x = torch.rand(BATCH_SIZE, SEQUENCE_LENGTH, *model.image_shape)
        out = model.forward(x)
        assert out.shape == (BATCH_SIZE, 2)


class TestVitNetwork:
    """VitNetwork builds its encoder in __init__, no separate backbone()
    call needed, and uses a larger 160x120 image than the CNN family."""

    def test_forward_output_shape(self):
        model = VitNetwork(DEVICE)
        x = torch.rand(BATCH_SIZE, *model.image_shape)
        out = model.forward(x)
        assert out.shape == (BATCH_SIZE, 2)
