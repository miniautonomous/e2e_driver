"""
    Purpose:
        Artificial Intelligence (i.e., DNN inference) controller class.

    Author:
        Francois Charette, Ph.D. & Jose Solomon, Ph.D.

    MiniAutonomous®
"""

# Carla imports
import carla
from sim_ui.vehicle_controller import BaseVehicleController

# Standard imports
import os
import cv2
from typing import Union
from PyQt6.QtWidgets import QFileDialog

# Models imports
import torch as th
from sim_ui.data_utils.data_functions import DataUtils
from model_zoo.models import (CNN_LIN, CNNgroup_LIN,
                              CNN_RNN, CNNgroup_RNN, VitNetwork)


class AIController(BaseVehicleController):
    def __init__(self, uiRef):
        super().__init__()
        # Vehicle controller
        self._control = carla.VehicleControl()

        # Reference to the default object
        self.uiRef = uiRef

        # Normalization defaults parameters
        self.steering_norm: float = 0.26
        self.throttle_norm: float = 0.60

        # Image tensor dimension placeholders
        self.image_width = None
        self.image_height = None

        # Network definition parameters
        self.precision: str = 'single'
        self.throttle: bool = True
        self.sequence: bool = False
        self.seqBuffer: object = DataUtils()
        self.sequence_length: int = 5
        self.sequence_overlap: int = 4
        self.model_path = None
        self.model_filename = None

        # Device
        self.device = th.device('cuda:0' if th.cuda.is_available() else 'cpu')

        # Placeholder for the torch DNN model
        self.torch_model = None

    def select_model_file(self):
        diag_title = 'Select a PyTorch dictionary model file'
        dnn_type = '(*.pth)'
        default_path = self.uiRef.ui_settings.value("dnnPath") \
                    or f'{os.path.dirname(__file__)}//..//model_zoo'
        dnn_path = QFileDialog.getOpenFileName(self.uiRef, diag_title,
                                               default_path, filter=dnn_type)
        # User cancelled
        if not dnn_path[0]:
            self.uiRef.statusbar.showMessage('Model selection cancelled!')
            return -1

        # Save to registry the folder where the selected file is located
        self.uiRef.ui_settings.setValue("dnnPath",
                                        os.path.split(dnn_path[0])[0])
        self.uiRef.statusbar.showMessage('Selected dnn model => ' +\
                                         f'{dnn_path[0]}')
        # Get the file path
        self.model_path = dnn_path[0]
        self.model_filename = dnn_path[0].split("/")[-1]

    def load_model(self) -> int:
        # Load the checkpoint file and the metadata of the model
        checkpoint = th.load(self.model_path)
        metadata = checkpoint["metadata"]

        # Prefer the model type recorded in the checkpoint's own metadata;
        # fall back to the filename for checkpoints trained before this
        # field existed.
        model_name = metadata.get('model_name')
        if model_name is None:
            for candidate in ('CNN_LIN', 'CNNgroup_LIN', 'CNN_RNN',
                              'CNNgroup_RNN', 'ViTdev'):
                if candidate in self.model_path:
                    model_name = candidate
                    break

        # Define the model constructor
        if model_name == 'CNN_LIN':
            self.sequence = False
            self.torch_model = CNN_LIN(self.device,
                                       self.precision)
            self.torch_model.input_image_dim = ([metadata["image_width"],
                                                 metadata["image_height"]])
            # Define the backbone based on the input image tensor dimension
            self.torch_model.backbone()
        elif model_name == 'CNNgroup_LIN':
            self.sequence = False
            self.torch_model = CNNgroup_LIN(self.device,
                                            self.precision)
            self.torch_model.input_image_dim = ([metadata["image_width"],
                                                 metadata["image_height"]])
            self.torch_model.backbone()
        elif model_name == 'CNN_RNN':
            self.sequence = True
            self.torch_model = CNN_RNN(self.device,
                                       self.precision)
            self.torch_model.input_image_dim = ([metadata["image_width"],
                                                 metadata["image_height"]])
            self.torch_model.backbone()
        elif model_name == 'CNNgroup_RNN':
            self.sequence = True
            self.torch_model = CNNgroup_RNN(self.device,
                                            self.precision)
            self.torch_model.input_image_dim = ([metadata["image_width"],
                                                 metadata["image_height"]])
            self.torch_model.backbone()
        elif model_name == 'ViTdev':
            self.sequence = False
            self.torch_model = VitNetwork(self.device)
            # Read the pertinent date for the ViT encoder
            self.torch_model.vit_parameters = metadata
            self.torch_model.set_encoder()

        else:
            raise ValueError(f'invalid model? => {self.model_path}\n' +\
                             'method: initTraining\nclass: trainAPI')

        # Load the trained model
        checkpoint = th.load(self.model_path)
        self.torch_model.load_state_dict(checkpoint["model_state_dict"])
        self.torch_model.read_metadata(checkpoint["metadata"])

        # Define the input image tensor from the network definition
        self.image_width = self.torch_model.model_image_width
        self.image_height = self.torch_model.model_image_height

        # Define the steering and throttle norm from the model metadata
        self.steering_norm = self.torch_model.metadata['normalized_steering']
        self.throttle_norm = self.torch_model.metadata['normalized_throttle']
        print(f"Steering Norm = {self.steering_norm}, " +
              f"Throttle Norm = {self.throttle_norm}")

        # Determine the model's desired spawn point
        spawn_point = self.torch_model.metadata['spawn_point']

        # When needed, create a sequence buffer
        if self.sequence:
            self.seqBuffer.create_circular_buffer(self.sequence_length,
                                                  (3,self.image_height,
                                                   self.image_width))
        # Put the DNN in evaluation/predict mode
        self.torch_model.eval()

        # Return the spawn point to the GUI
        return spawn_point

    def parse_events(self, client, world, clock) -> \
                              Union[carla.VehicleControl, carla.WalkerControl]:
        """
            General event parser for the steering wheel controller

        Parameters
        ----------
        client
        world
        clock

        """
        # self.uiRef.imageData original size => 480x640x3
        dnn_img = cv2.resize(self.uiRef.imageData, (self.image_width,
                                                   self.image_height))
        # dnn_img after resize => 60x80x3
        dnn_img = dnn_img.transpose(2, 0, 1)
        # dnn_img after transpose => 3x60x80

        # Save it to a buffer if needed
        if self.sequence:
            dnn_img = self.seqBuffer.get_buffer(dnn_img)

        # Set the image/s as tensor
        dnn_img = th.tensor(dnn_img).unsqueeze(0).to(self.device,
                                                     dtype=th.float32)
        inference = self.torch_model.forward(dnn_img).cpu()
        self._control.steer = float(inference[:, 0]) * self.steering_norm
        self._control.throttle = float(inference[:, 1]) * self.throttle_norm
        self._control.brake = 0
        return self._control
