"""
    Purpose:
        Class for a network architecture having CNN layers stack on top of RNN
        layers.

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


class CNN_RNN(BaseModel):
    def __init__(self, torch_device: torch.device,
                 precision: str) -> None:
        """
            The basic recurrent regression model used as a test bed for model construction.

        Parameters
        ----------
            torch_device: (torch.device) torch device used for computation
            precision: (str) precision
        """
        super(CNN_RNN, self).__init__(precision)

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

        # Batch norm for the input tensor
        self.input_image_norm = BatchNorm2d(3).to(self._device)

        # Entry convolutional block
        self.convBlock01 = self.standard_convolution_block(3,
                                                           filters=20,
                                                           kernel_size=(7, 7),
                                                           dtype=self._dtype).\
                                                           to(self._device)

        # 2nd convolution block
        self.convBlock02 = self.standard_convolution_block(20,
                                                           filters=20,
                                                           kernel_size=(7, 7),
                                                           dtype=self._dtype).\
                                                           to(self._device)

        # 3rd convolution block
        self.convBlock03 = self.standard_convolution_block(20,
                                                           filters=40,
                                                           kernel_size=(5, 5),
                                                           dtype=self._dtype).\
                                                           to(self._device)

        # 4th convolution block
        self.convBlock04 = self.standard_convolution_block(40,
                                                           filters=40,
                                                           kernel_size=(3, 3),
                                                           dtype=self._dtype).\
                                                           to(self._device)
        # Need to include a flatten layer
        self.flat = nn.Flatten()

        # Backbone layers
        self.rnnLayers = None
        self.rnnAct = None
        self.outLayer = None

        self.backbone()

    def backbone(self):
        """
            Do a dummy run using random number (using the size of the input) to
            get the output size, i.e., flatten size.
        """
        # Compute the flatten size
        x = torch.rand((1,) + self.image_shape).to(self._device)
        x = self.input_image_norm(x)
        for layer in self.convBlock01:
            x = layer(x)
        for layer in self.convBlock02:
            x = layer(x)
        for layer in self.convBlock03:
            x = layer(x)
        for layer in self.convBlock04:
            x = layer(x)
        # Flatten the CNN ouput
        x = self.flat(x)
        # Get the flatten size
        flatten_size = int(x.shape[-1])
        print(flatten_size)

        # Feed it to an LSTM
        self.rnnLayers = nn.LSTM(input_size=flatten_size,
                                 hidden_size=20,
                                 num_layers=1,
                                 bias=True,
                                 batch_first=True).to(self._device)
        self.rnnAct = nn.ReLU().to(self._device)

        # Output
        out_dim = 2
        self.outLayer = nn.Linear(20, out_dim).to(self._device)

    def forward(self, x: Tensor) -> Tensor:
        """
            Model forward pass, simply loop over ALL the layers

            x MUST have shape (batchSize, seqLength, imgCh, imgHeigth, imgWidth)
        """
        # First reshape X to combine the sequences in all the batches as a
        # single "batch" to perform the convolution on ALL images
        shp = x.shape
        x = x.view(-1, shp[2], shp[3], shp[4])
        x = self.input_image_norm(x)
        for layer in self.convBlock01:
            x = layer(x)
        for layer in self.convBlock02:
            x = layer(x)
        for layer in self.convBlock03:
            x = layer(x)
        for layer in self.convBlock04:
            x = layer(x)
        # Flatten the CNN ouput
        x = self.flat(x)
        # Reshape the x to split back the batch and sequences for the LSTM
        x = x.view(shp[0], shp[1], -1)
        # Now pass it to the Recurrent layers
        x, _ = self.rnnLayers(x)
        x = self.rnnAct(x)
        # By default, keep ONLY the last time step output
        x = x[:, -1, :]
        x = self.outLayer(x)
        return x
