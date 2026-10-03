"""
    Purpose:
        Shape tests for the shared building blocks in
        model_zoo/models/custom_layers/derived_layers.py -- the pieces
        every CNN-family model is actually built from. No CARLA, training
        data, or GPU needed.
"""
import torch

from model_zoo.models.custom_layers import BaseModel


def _run_block(block, x):
    for layer in block:
        x = layer(x)
    return x


class TestConvolutionBlocks:
    def test_standard_convolution_block_shape(self):
        block = BaseModel.standard_convolution_block(
            in_channels=3, filters=16, kernel_size=(7, 7))
        x = torch.rand(1, 3, 60, 80)
        out = _run_block(block, x)
        # "same" padding keeps spatial dims through the conv; MaxPool2d((2,2))
        # halves them afterward.
        assert out.shape == (1, 16, 30, 40)

    def test_grouped_convolution_block_shape(self):
        block = BaseModel.grouped_convolution_block(
            in_channels=16, cardinality=4, kernel_size=(5, 5))
        x = torch.rand(1, 16, 30, 40)
        out = _run_block(block, x)
        assert out.shape == (1, 16, 15, 20)


class TestInputImageDim:
    """BaseModel.input_image_dim is a (width, height) setter that computes
    the (channels, height, width) image_shape every model actually uses."""

    def test_setter_computes_image_shape(self):
        model = BaseModel()
        model.input_image_dim = (80, 60)
        assert model.model_image_width == 80
        assert model.model_image_height == 60
        assert model.image_shape == (3, 60, 80)

    def test_getter_returns_image_shape(self):
        model = BaseModel()
        model.input_image_dim = (160, 120)
        assert model.input_image_dim == (3, 120, 160)
