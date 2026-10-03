"""
    Purpose:
        Class for a network architecture having grouped CNN layers stack on top
        of LIN or dense layers.

    Authors:
        Francois Charette, Ph.D. & Jose Solomon, Ph.D.

    MiniAutonomous®
"""
import torch
from torch import nn
from torch.functional import Tensor
from torch.nn.modules.batchnorm import BatchNorm2d

# Local imports
from model_zoo.models.custom_layers  import BaseModel


class CNNgroup_LIN(BaseModel):
    def __init__(self, torch_device: torch.device,
                 precision: str):
        """
            The basic regression model used as a test bed for model construction.

        Parameters
        ----------
            torch_device: (torch.device) torch device used for computation
            precision: (str) precision
        """
        super(CNNgroup_LIN, self).__init__(precision)

        # Set the device
        self._device = torch_device

        # Set the mode of the model: classifier or regression
        self.mode = 'regression'

        # Set the input image tensor dimension
        self.model_image_width: int = 80
        self.model_image_height: int = 60

        # Set the input image tensor dimension
        self.image_shape = (3,
                            self.model_image_height,
                            self.model_image_width)

        """
            Create all the layers required for Torch "forward" method.
        """
        # Batch norm for the input tensor
        self.input_image_norm = BatchNorm2d(3).to(torch_device)

        # Entry convolutional block
        self.convBlock01 = self.standard_convolution_block(3,
                                                           filters=16,
                                                           kernel_size=(7, 7),
                                                           dtype=self._dtype).\
                                                           to(self._device)

        # 2nd convolution block
        self.convBlock02 = self.standard_convolution_block(16,
                                                           filters=16,
                                                           kernel_size=(7, 7),
                                                           dtype=self._dtype).\
                                                           to(self._device)

        # 3rd convolution block
        self.convBlock03 = self.standard_convolution_block(16,
                                                           filters=48,
                                                           kernel_size=(5, 5),
                                                           dtype=self._dtype).\
                                                           to(self._device)


        # Grouped convolution block
        self.convBlock04 = self.grouped_convolution_block(48,
                                                          cardinality=4,
                                                          kernel_size=(3, 3),
                                                          batch_norm=True,
                                                          dtype=self._dtype).\
                                                          to(self._device)

        # Add a flatten layer
        self.convFlatten = nn.Flatten().to(torch_device)

        # Backbone layers of the network
        self.dense01 = None
        self.dense01Act = None
        self.outLayer = None

        self.backbone()

    def backbone(self):
        """
            Do a dummy run using random number (using the size of the input) to
            get the output size, i.e., flatten size.
        """
        # Compute the flatten size
        x = torch.rand((1,) + self.image_shape).to( self._device)
        x = self.input_image_norm(x)
        for layer in self.convBlock01:
            x = layer(x)
        for layer in self.convBlock02:
            x = layer(x)
        for layer in self.convBlock03:
            x = layer(x)
        for layer in self.convBlock04:
            x = layer(x)
        x = self.convFlatten(x)
        flat_size = int(x.shape[-1])

        # Fully-connected layer
        self.dense01 = nn.Linear(flat_size, 60).to(self._device)
        self.dense01Act = nn.ReLU().to(self._device)


        # Output
        self.outLayer = nn.Linear(60, 2).to(self._device)

    def forward(self, x: Tensor) -> Tensor:
        """
            Model forward pass, simply loop over ALL the layers
        """
        x = self.input_image_norm(x)
        for layer in self.convBlock01:
            x = layer(x)
        for layer in self.convBlock02:
            x = layer(x)
        for layer in self.convBlock03:
            x = layer(x)
        for layer in self.convBlock04:
            x = layer(x)
        x = self.convFlatten(x)
        x = self.dense01(x)
        x = self.dense01Act(x)
        x = self.outLayer(x)
        return x
