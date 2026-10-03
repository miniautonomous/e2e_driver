"""
    Purpose:
        Manages the training of a network.

    Author:
        Francois Charette, Ph.D. & Jose Solomon, Ph.D.

    MiniAutonomous®
"""
import torch
from torch.functional import Tensor

# Standard imports
import numpy as np
from typing import List

# Local imports
from model_zoo.models import (CNN_LIN, CNN_RNN, CNNgroup_LIN, CNNgroup_RNN,
                              VitNetwork)
from ai_trainer.utils.training_results import training_results


class Trainer(object):
    def __init__(self) -> None:
        # Training parameters
        self.optimizer_type: str = 'rmsprop'
        self.loss_type: str = 'MSE'
        self.epochs: int = 10
        self.batch_size: int = 16
        self.plot_network: bool = True
        self.save_curve: bool = False
        self.save_model: bool = True
        self.decay_type: str = 'static'
        self.starting_learning_rate: float = 0.0001
        self.decay_steps: int = 10000

        # Image tensor dimension placeholders
        self.image_width: None
        self.image_height = None

        # RNN related parameters
        self.sequence_length: int = 5
        self.sequence_overlap: int = 4

        # Network definition parameters
        self.model_name: str = 'CNN_LIN'
        self.precision: str = 'single'
        self.save_to_trt: bool = True
        # Are we including throttle training/inference?
        self.throttle: bool = True

        # Flag set automatically based on the model name ("initTraining" method)
        self.sequence: bool = False

        # DNN I/O buffers
        self.x_tensors: Tensor = torch.empty((0,))
        self.y_tensors: Tensor = torch.empty((0,))

        # Device identifier, if multiple CUDA compatible devices are available
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else
                                   'cpu')

        # Network to be trained
        self.torch_model = None
        # Loss
        self.loss = None
        # Optimizer
        self.optim = None

        # Data parameters
        self.shuffle: bool = True
        self.large_data: bool = False
        self.train_to_valid: float = 0.8

        # Data normalization
        self.normalize: bool = True
        self.normSteering: float = 1.0
        self.normThrottle: float = 1.0
        # Specified by the user in the notebook
        self.data_directory: str = ''

        # Misc properties
        self.training_data: Tensor = torch.empty((0,))
        self.validation_data: Tensor = torch.empty((0,))
        self.training_images: Tensor = torch.empty((0,))
        self.validation_images: Tensor = torch.empty((0,))
        self.training_labels: Tensor = torch.empty((0,))
        self.validation_labels: Tensor = torch.empty((0,))
        self.n_training_samples: int = 0
        self.n_validation_samples: int = 0
        self.n_training_batches: int = 0
        self.n_validation_batches: int = 0
        self.n_training_files: int = 0
        self.metric: List = []
        self.modelZooPath: str = 'model_zoo/'
        self.time_stamp: str = ''
        self.sp_pt: int = 0

    def init_training(self) -> None:
        # Define the model constructor
        if self.model_name == 'CNN_LIN':
            self.torch_model = CNN_LIN(self.device,
                                       self.precision)
        elif self.model_name == 'CNNgroup_LIN':
            self.torch_model = CNNgroup_LIN(self.device,
                                            self.precision)
        elif self.model_name == 'CNN_RNN':
            self.torch_model = CNN_RNN(self.device,
                                       self.precision)
        elif self.model_name == 'CNNgroup_RNN':
            self.torch_model = CNNgroup_RNN(self.device,
                                            self.precision)
        elif self.model_name == 'ViTdev':
            self.torch_model = VitNetwork(self.device)
        else:
            raise ValueError(f'invalid model_name? => {self.model_name}\n' + \
                             'method: initTraining\nclass: trainAPI')

        # Define the input image tensor from the network definition
        self.image_width = self.torch_model.model_image_width
        self.image_height = self.torch_model.model_image_height

        if "_RNN" in self.model_name:
            self.sequence = True
            self.x_tensors = (
                torch.empty((self.batch_size, self.sequence_length) +
                            self.torch_model.image_shape).to(self.device))
            self.y_tensors = torch.empty((self.batch_size, 2)).to(self.device)

        else:
            self.sequence = False
            self.x_tensors = (
                torch.empty((self.batch_size,) +
                            self.torch_model.image_shape).to(self.device))
            self.y_tensors = torch.empty((self.batch_size, 2)).to(self.device)

        # Initiate tensors for training images and training labels
        if self.sequence: # RNN type network
            self.training_images = torch.zeros((0, self.sequence_length,
                                               3, self.image_height,
                                               self.image_width),
                                               device=self.device,
                                               dtype=torch.float32)
            self.validation_images = torch.zeros((0, self.sequence_length,
                                                 3, self.image_height,
                                                 self.image_width),
                                                 device=self.device,
                                                 dtype=torch.float32)
            self.training_labels = torch.zeros((0, 2),
                                                device=self.device,
                                                dtype=torch.float32)
            self.validation_labels = torch.zeros((0, 2),
                                                 device=self.device,
                                                 dtype=torch.float32)
        else: # linear or dense type of network
            self.training_images = torch.zeros((0, 3, self.image_height,
                                                self.image_width),
                                                dtype=torch.float32)
            self.validation_images = torch.zeros((0, 3, self.image_height,
                                                 self.image_width),
                                                 dtype=torch.float32)
            self.training_labels = torch.zeros((0, 2), dtype=torch.float32)
            self.validation_labels = torch.zeros((0, 2), dtype=torch.float32)

    def define_loss_and_metric(self) -> None:
        """
            Defines the loss (and metric) according to the configuration scripts

        Set object properties
        -------
        loss: type of loss desired
        metric: list of (string) type of metric to use when monitoring
            performance
        optim: type of optimizer desired
        """
        if self.loss_type == 'MSE':
            self.loss = torch.nn.MSELoss()
            self.metric = ['mae']
        elif self.loss_type == 'MAE':
            self.loss = torch.nn.L1Loss()
            self.metric = ['mae']
        elif self.loss_type == 'ENTROPY':
            self.loss = torch.nn.CrossEntropyLoss()
            self.metric = ['accuracy']
        else:
            print('Unrecognized loss function: select from MSE, MAE,'
                  ' or ENTROPY.')
            self.loss = {}
            self.metric = []
            exit(-1)

        # Also instantiate a torch optimizer
        lr = self.starting_learning_rate
        decay = self.decay_steps

        if self.optimizer_type == 'rmsprop':
            self.optim = torch.optim.RMSprop(self.torch_model.parameters(),
                                             lr=lr,
                                             momentum=0,
                                             alpha=0.99,
                                             eps=1e-8,
                                             weight_decay=0)
        elif self.optimizer_type == 'sgd':
            self.optim = torch.optim.SGD(self.torch_model.parameters(),
                                         lr=lr,
                                         momentum=0,
                                         weight_decay=decay,
                                         nestorov=False)
        elif self.optimizer_type == 'adam':
            self.optim = torch.optim.Adam(self.torch_model.parameters(),
                                          lr=lr,
                                          betas=(0.9, 0.999),
                                          eps=1e-8,
                                          weight_decay=0,
                                          amsgrad=False)
        else:
            raise ValueError(f'Unsupported optimizer => {self.optimizer_type}\n')

    def train_model(self) -> None:
        """
            Perform actual training of the model.
        """
        # Initialize training loop parameters
        i_epoch = 0
        loss_train = []
        accuracy_train = []
        loss_validation = []
        accuracy_validation = []

        # Run the training loop
        while i_epoch < self.epochs:
            batch_loss = []
            b_accuracy = []
            # Process ALL the available TRAINING batches
            for i_batch in range(self.n_training_batches):
                # First index of the current batch
                b_start = i_batch * self.batch_size
                # Last index of the current batch
                b_end = b_start + self.batch_size
                # Construct input data
                if self.sequence:
                    self.x_tensors = (
                            self.training_data)[0][b_start:b_end, :, :, :, :]
                else:
                    self.x_tensors = (
                            self.training_data)[0][b_start:b_end, :, :, :]

                # Construct ground-truth data
                self.y_tensors = self.training_data[1][b_start:b_end]

                # Training call
                ls, acc = self.train_on_batch(self.x_tensors, self.y_tensors)

                # Append loss & accuracy for the batch
                batch_loss.append(ls)
                b_accuracy.append(acc)

                # Print out results
                if i_batch % 10 == 0 and i_batch != 0:
                    print(f'\033[KEpoch => {i_epoch + 1} of {self.epochs},' + \
                          f' TRAINING: batch => {i_batch} of ' + \
                          f'{self.n_training_batches}, loss => ' + \
                          f'{np.mean(batch_loss):0.4f}, accuracy => ' + \
                          f'{np.mean(b_accuracy):0.4f}', end='\r')

            # Append loss & accuracy for the epoch
            loss_train.append(np.mean(batch_loss))
            accuracy_train.append(np.mean(b_accuracy))

            # Validation inference run
            batch_loss = []
            b_accuracy = []
            # Process ALL the available VALIDATION batches
            for i_batch in range(self.n_validation_batches):
                b_start = i_batch * self.batch_size
                b_end = b_start + self.batch_size
                if self.sequence:
                    x = self.validation_data[0][b_start:b_end, :, :, :, :]
                    y = self.validation_data[1][b_start:b_end, :]
                else:
                    x = self.validation_data[0][b_start:b_end, :, :, :]
                    y = self.validation_data[1][b_start:b_end, :]

                # Actual inference run
                ls, acc = self.test_on_batch(x, y)
                batch_loss.append(ls)
                b_accuracy.append(acc)
                if i_batch % 10 == 0 and i_batch != 0:
                    print(f'\033[KEpoch => {i_epoch + 1} of {self.epochs},' + \
                          f' TESTING: batch => {i_batch} of ' + \
                          f'{self.n_validation_batches}, loss => ' + \
                          f'{np.mean(batch_loss):0.4f}, accuracy => ' + \
                          f'{np.mean(b_accuracy):0.4f}', end='\r')
            loss_validation.append(np.mean(batch_loss))
            accuracy_validation.append(np.mean(b_accuracy))
            i_epoch += 1

            # Plot the results
            y_labels = [self.loss_type, self.metric[0]]
            if i_epoch == self.epochs:
                training_results(
                    f'{self.modelZooPath}{self.model_name}',
                                 [loss_train, accuracy_train,
                              loss_validation, accuracy_validation],
                                 y_labels, self.save_curve)

            # Record model metadata
            metadata ={
                'model_name': self.model_name,
                'image_width': self.image_width,
                'image_height': self.image_height,
                'spawn_point': self.sp_pt,
                'normalized_steering': self.normSteering,
                'normalized_throttle': self.normThrottle,
                'number_training_files': self.n_training_files,
                'epochs': self.epochs,
                'batch_size': self.batch_size,
                'learning_rate': self.starting_learning_rate,
                'optimizer': self.optimizer_type,
                'loss_type': self.loss_type
            }

            # If you have a ViT, add encoder parameters to the dictionary
            if self.model_name == 'ViTdev':
                encoder_parameters = \
                    {"patch_width": self.torch_model.patch_width,
                    "patch_height": self.torch_model.patch_height,
                    "embedding_output_size": self.torch_model.
                        embedding_output_size,
                    "heads": self.torch_model.heads,
                    "dim_head": self.torch_model.dim_head,
                    "dim_mlp": self.torch_model.dim_mlp}
                metadata.update(encoder_parameters)

            # Save the model w. metadata
            torch.save({
                "model_state_dict": self.torch_model.state_dict(),
                "metadata": metadata
            },  f'{self.modelZooPath}' +
                f'{self.time_stamp}' +
                f'_{self.model_name}.pth')

    def train_on_batch(self, x: Tensor, y: Tensor) -> List:
        """
            Perform training on a SINGLE batch

        Parameters
        ----------
            x: (Tensor) input torch Tensor
            y: (Tensor) reference torch Tensor

        Returns
        -------
            [loss, acc]: ([List, List]) loss and accuracy of training batch
        """
        # Zero the parameter gradients
        self.optim.zero_grad()

        # Forward + backward + optimize
        outputs = self.torch_model.forward(x)
        loss = self.loss(outputs, y)
        loss.backward()
        self.optim.step()

        # The accuracy values is computed for FIRST target only
        acc = self.get_accuracy(outputs[:, 0], y[:, 0])
        return [loss.to(torch.device('cpu')).detach().numpy(),
                acc.to(torch.device('cpu')).detach().numpy()]

    def test_on_batch(self, x: Tensor, y: Tensor) -> List:
        """
            Perform an inference run on a SINGLE batch

        Parameters
        ----------
        x: (Tensor) input torch Tensor
        y: (Tensor) reference torch Tensor

        Returns
        -------
        [loss, acc]: ([List, List]) loss and accuracy of training batch
        """
        # Put the DNN in evaluation/predict mode
        self.torch_model.eval()
        with torch.no_grad():  # Ensure no "extra" gradients are computed
            outputs = self.torch_model.forward(x)
            loss = self.loss(outputs, y)
        self.torch_model.train()  # return the model to training mode metrics
        acc = self.get_accuracy(outputs[:, 0], y[:, 0])
        return [loss.to(torch.device('cpu')).detach().numpy(),
                acc.to(torch.device('cpu')).detach().numpy()]

    def model_info(self) -> None:
        print(f'Torch Device -> {self.device}')
        print(self.torch_model)

    @staticmethod
    def get_accuracy(y_predict: Tensor, y_true: Tensor) -> np.array:
        """
            Calculate the model accuracy using torch tensors
        """
        # Regression
        mae = (y_true - y_predict).abs().mean()
        return mae
