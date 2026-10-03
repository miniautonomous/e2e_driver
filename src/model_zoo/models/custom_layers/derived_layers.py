# MiniAutonomous (2024)

# Torch imports
import torch as th
import torch.nn as nn
from torch.nn.modules.batchnorm import BatchNorm2d

# Standard imports
from typing import Tuple

class BaseModel(nn.Module):
    def __init__(self, precision: str = 'single'):
        """
            This the base class that all defined models inherit from; at the
            moment it's pretty light on content, but as further applications
            are explored, it could be helpful to have other base methods
            implemented under-the-hood.

        Parameters
        ----------
        precision: (str) options are 'half' or not half, (;D), which would single
        """
        super().__init__()

        # Model precision
        self.precision = precision
        if self.precision == 'half':
            self._dtype = th.float16
        else:
            self._dtype = th.float32

        # Input tensor dimension
        self.model_image_height = None
        self.model_image_width = None
        self.image_shape = None

        # Model metadata
        self.metadata = {}

    def read_metadata(self, metadata: dict):
        """
            Read a metadata dictionary that defines various training aspects
            of the model.

        Parameters
        ----------
        metadata (dict): dictionary with the metadataa of the model
        """
        self.metadata = metadata


    @staticmethod
    def standard_convolution_block(in_channels: int,
                                   filters: int,
                                   kernel_size: Tuple[int, int],
                                   batch_norm: bool = True,
                                   dtype: th.dtype = th.float32) \
            -> th.nn.ModuleList:
        """
            This is a standard sequence of deep learning components that
            normally accompany a convolution application. Note that under
            certain circumstances, it may be beneficial not to use batch
            normalization since the model may have some response latency
            when performing an actual drive test.

        Parameters
        ----------
        in_channels: (int) number of input channels
        filters: (int) number of channels out
        kernel_size: (int, int) dimension of the applied kernel
        batch_norm: (bool) are we applying batch normalization?
        dtype: (dtype) half of single precision

        Returns
        -------
        x: (Tensor) output tensor
        """
        # Reset the torch layers objects
        cnn_layers = th.nn.ModuleList()
        cnn_layers.append(nn.Conv2d(in_channels,
                                   out_channels=filters,
                                   kernel_size=kernel_size,
                                   stride=1,
                                   padding="same",
                                   bias=True,
                                   dtype=dtype))
                      
        cnn_layers.append(nn.ReLU())
        cnn_layers.append(nn.MaxPool2d((2, 2), padding=0))

        if batch_norm:
            cnn_layers.append(BatchNorm2d(filters))
        return cnn_layers

    @staticmethod
    def grouped_convolution_block(in_channels: int,
                                  cardinality: int,
                                  kernel_size: Tuple[int, int],
                                  batch_norm: bool = True,
                                  dtype: th.dtype = th.float32)\
            -> th.nn.ModuleList:
        """
            This is a grouped convolution implementation where input channels
            are segregated into smaller subgroups, (i.e. the grouped channels),
            to which a separate bank of filters is applied. The implementation
            here does not allow for expanded output channels, (more channels
            out than in), since the authors have found that variety difficult
            to train, but would require a small alteration to the current
            method to implement.

        Parameters
        ----------
        in_channels: (int) number of channels of the input tensor
        cardinality: (int) number of distinct groups to split the input channels
                           into
        kernel_size: (int, int) dimension of applied kernel
        batch_norm: (bool) are we applying batch normalization?
        dtype: (tf.dtypes) half or single precision

        Returns
        -------
        x: (tf.Tensor) output tensor
        """
        grouped_convs = th.nn.ModuleList()
        grouped_channels = in_channels // cardinality
        grouped_convs.append(nn.Conv2d(in_channels,
                                       out_channels=in_channels,
                                       kernel_size=kernel_size,
                                       stride=1,
                                       padding="same",
                                       groups=grouped_channels,
                                       bias=True,
                                       dtype=dtype))
        if batch_norm:
            grouped_convs.append(BatchNorm2d(in_channels))
        grouped_convs.append(nn.ReLU())
        return grouped_convs.append(nn.MaxPool2d((2, 2)))

    @property
    def input_image_dim(self):
        return self.image_shape

    @input_image_dim.setter
    def input_image_dim(self, image_shape:Tuple[(int, int)]):
        self.model_image_width = image_shape[0]
        self.model_image_height = image_shape[1]
        # Create the image tensor shape
        self.image_shape = (3,
                           self.model_image_height,
                           self.model_image_width)
