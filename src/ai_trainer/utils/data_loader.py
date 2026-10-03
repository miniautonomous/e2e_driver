"""
    Purpose:
        DataLoader class for data management during training. It includes batch
        processing utility that reads HDF5 data files and creates training and
        validation data sets that can be accessed at specified batch sizes.

    Authors:
        Francois Charette, Ph.D. & Jose Solomon, Ph.D.

    MiniAutonomous®
"""
# Standard imports
import cv2
import glob
import h5py
import time
import numpy as np
from typing import Tuple
from sklearn.utils import shuffle
import string
import matplotlib.pyplot as plt
# AI training frameworks imports
import torch
from torch.functional import Tensor
# Local imports
from ai_trainer.trainer import Trainer


class DataLoader(Trainer):
    def __init__(self) -> None:
        """
            Class initialisation
        """
        super().__init__()
        # Zero out important indices
        self.samples_for_training = 0
        self.samples_for_validation = 0
        self.train_index = 0
        self.val_index = 0
        self._files = []
        self.fileNormSteering = []
        self.fileNormThrottle = []

    def get_file_list(self) -> int:
        """
            Create a list of all the HDF5 files in the data directory

        Returns
        -------
        (int) spawn point index that was used to record the data file.

        Note: For this return (int) to work, the directory name must have the
              following format:
                    ...SpawnXX_C...
              where 'XX' is the spawn point that was used.
        """
        self._files = glob.glob(self.data_directory)
        self.n_training_files = len(self._files)
        # Get and return the spawn point index from the data_directory name
        tmp = self.data_directory[self.data_directory.find('Spawn') + 5:
                                  self.data_directory.find('_C')]
        return int(tmp) if tmp.isdigit() else 0

    def read_hdf5_file(self, file: string) -> Tuple[Tensor, Tensor]:
        """
            Read data from a specified HDF5 file

        Parameters
        ----------
            file: (string) HDF5 input data file

        Returns
        -------
            temp_image, temp_label: ([np.ndarray, np.ndarray]) image and
                                    corresponding labels for training
        """
        # File specific parameters
        file_attributes = {}
        group_list = []
        group_dataset = []

        # Process current file
        with h5py.File(file, 'r') as hf:
            # 1. Screen the file attributes
            for item in hf.attrs.keys():
                if str(type(hf.attrs[item])) == "<class 'str'>" or \
                    str(type(hf.attrs[item])) == "<class 'numpy.ndarray'>" or \
                    str(type(hf.attrs[item])) == "class 'numpy.float64'>":
                    file_attributes[item] = hf.attrs[item]
                else:
                    file_attributes[item] = hf.attrs[item].decode()

            # 2. Screen through the groups of the file
            for item in hf:
                if isinstance(hf[item], h5py.Group):
                    group_list.append(item)

            # 3. Specify what data exists within a group
            for item in hf[group_list[0]].items():
                group_dataset.append(item[0])

            # Create an image tensor
            temp_image = torch.empty(len(group_list), 3,
                                     int(self.image_height),
                                     int(self.image_width),
                                     dtype = torch.uint8)

            # Define what type of label is appropriate
            temp_label = torch.empty((len(group_list), 2),
                                     dtype = torch.float32)

            # Go through the group list and do the actual reading
            for index, item in enumerate(group_list):
                # Read image
                tmp = np.array(hf[item]['image'])
                # Save it to the tensor
                temp_image[index, :, :, :] = torch.tensor(tmp).permute(2, 0, 1)
                # Read label
                temp_label[index, 0] = float(np.array(hf[item]['steering']))
                temp_label[index, 1] = float(np.array(hf[item]['throttle']))
        return temp_image, temp_label

    def load_data(self, device: torch.device) -> Tuple[Tensor, Tensor]:
        """
            Read individual data frames from all the HDF5 files
            found in a directory.

        Parameters
        ----------
            device: (torch.device) Device to run on

        Returns
        -------
            training dataset: ([np.ndarray, np.ndarray]) training and
                              validation data
        """
        for count, file in enumerate(self._files):
            print(f'Reading file {file}: {count+1}/{len(self._files)}')

            # Read the data from the file
            temp_image, temp_label = self.read_hdf5_file(file)
            if self.normalize:
                self.fileNormSteering.append(max(abs(temp_label[:, 0])))
                self.fileNormThrottle.append(max(abs(temp_label[:, 1])))
                print(f'File Steering Norm => {self.fileNormSteering[-1]}, ',
                      f'File Throttle Norm => {self.fileNormThrottle[-1]}')

            # Finished reading the current file, so collate with general data
            self.training_images = torch.concat((self.training_images,
                                                 temp_image), axis=0)
            self.training_labels = torch.concat((self.training_labels,
                                                 temp_label), axis=0)
        # Since ALL the files are loaded, normalize the labels
        if self.normalize:
            self.normSteering = np.mean(self.fileNormSteering)
            self.normThrottle = np.mean(self.fileNormThrottle)
            print(f'\nMean Steering Norm => {self.normSteering}, ' +
                  f'Mean Throttle Norm => {self.normThrottle}\n')
            self.training_labels[:,0] = self.training_labels[:,0]/ \
                                        self.normSteering
            self.training_labels[:,1] = self.training_labels[:,1]/ \
                                        self.normThrottle
            self.validation_labels[:,0] = self.validation_labels[:,0]/ \
                                          self.normSteering
            self.validation_labels[:,1] = self.validation_labels[:,1]/ \
                                          self.normThrottle
        else:
            self.normSteering = 1.0
            self.normThrottle = 1.0

        # Done reading files; shuffle if required
        #
        # Here each data frame is an independent entity, so treat it as a
        # jumbled data blob and shuffle individual frames indiscriminately
        # across files
        if self.shuffle:
            self.training_images, self.training_labels = \
                             shuffle(self.training_images, self.training_labels)

        # Do the training and validation split
        total_number_frames = len(self.training_labels)
        samples_for_training = int(self.train_to_valid * total_number_frames)
        training_data = (
                    self.training_images[0:samples_for_training].to(device),
                    self.training_labels[0:samples_for_training].to(device))
        validation_data = (
                    self.training_images[samples_for_training:].to(device),
                    self.training_labels[samples_for_training:].to(device))
        return training_data, validation_data

    def load_data_sequence(self, device: torch.device) -> Tuple[Tensor, Tensor]:
        """
            Load a sequence of frames from HDF5 files.

        Parameters
        ----------
            device: (torch.device) Device to run on
        Returns
        -------
            training dataset: ([Tensor, Tensor]) training and validation data
        """
        for count, file in enumerate(self._files):
            print(f'Reading file {file}: {count+1}/{len(self._files)}')

            # Read the data from the HDF5 file
            temp_image, temp_label = self.read_hdf5_file(file)
            if self.normalize:
                self.fileNormSteering.append(max(abs(temp_label[:, 0])))
                self.fileNormThrottle.append(max(abs(temp_label[:, 1])))
                print(f'File Steering Norm => {self.fileNormSteering[-1]}, ',
                      f'File Throttle Norm => {self.fileNormThrottle[-1]}')

            # Determine the number of frames in the given file
            number_of_frames = len(temp_image)

            # Create a valid index list for sequences
            valid_starting_indices = list(range(number_of_frames - \
                                                self.sequence_length))
            # Since we are allowing sequences to have overlaps, we need to 
            # make an adjustment to how the file data frames are indexed. 
            # Let's say we are considering the following two sequences of five
            # data frames, where the number are the data frame index:
            #                 Sequence A: [30 31 32 33 34]
            #                 Sequence B: [35 36 37 38 39]
            # In the above, we are not allowing for an overlap, which would 
            # not only waste valid sequences but also produce a training set 
            # correlated to a single timeline across the data file. It would 
            # be better to allow for individual frame reuse, as in:
            #                 Sequence A: [30 31 32 33 34]
            #                 Sequence B: [32 33 34 35 36]
            # Now we have reused three frames, (32, 33 and 34). We add the 
            # parameter, 'sequence_overlap', to define how many frames of 
            # overlap are permitted between distinct sequences.
            sequence_offset = self.sequence_length - self.sequence_overlap
            # Create a vector of valid indices
            valid_starting_indices = valid_starting_indices[::sequence_offset]
            # The above does this:
            # list_example = [1, 2, 3, 4, 5, 6]
            # list_example = [::2]
            # list_example = [1, 3, 5]

            # Now, proceed to extract sequences, but shuffle if necessary
            if self.shuffle:
                valid_starting_indices = shuffle(valid_starting_indices)

            # Determine the training and validation split
            total_number_sequences = len(valid_starting_indices)
            samples_for_training = int(self.train_to_valid *
                                       total_number_sequences)
            training_indices = valid_starting_indices[0:samples_for_training]
            validation_indices = valid_starting_indices[samples_for_training:]

            # Do actual data set creation
            training_frames = []
            training_labels = []
            validation_frames = []
            validation_labels = []
            # Training data
            for starting_index in training_indices:
                training_frames.append(temp_image[starting_index:
                                                  starting_index +
                                                  self.sequence_length])
                # For the labels, ONLY the last value of the sequence is needed
                training_labels.append(temp_label[starting_index +
                                                  self.sequence_length])

            # Validation data
            for starting_index in validation_indices:
                validation_frames.append(temp_image[starting_index:
                                                    starting_index +
                                                   self.sequence_length])
                validation_labels.append(temp_label[starting_index +
                                                    self.sequence_length])

            # Finished processing the given file, so concatenate with overall
            # data sets
            self.training_images = (
                torch.concat((self.training_images,
                              torch.stack(training_frames).to(device)),
                             axis=0))
            self.training_labels = (
                torch.concat((self.training_labels,
                              torch.stack(training_labels).to(device)),
                             axis=0))
            self.validation_images = (
                torch.concat((self.validation_images,
                              torch.stack(validation_frames).to(device)),
                             axis=0))
            self.validation_labels = (
                torch.concat((self.validation_labels,
                              torch.stack(validation_labels).to(device)),
                             axis=0))

        # Package the data and since ALL the files are loaded,
        # normalize the labels
        if self.normalize:
            self.normSteering = np.mean(self.fileNormSteering)
            self.normThrottle = np.mean(self.fileNormThrottle)
            print(f'\nMean Steering Norm => {self.normSteering}, ' +
                  f'Mean Throttle Norm => {self.normThrottle}\n')
            self.training_labels[:,0] = self.training_labels[:,0]/ \
                                        self.normSteering
            self.training_labels[:,1] = self.training_labels[:,1]/ \
                                        self.normThrottle
            self.validation_labels[:,0] = self.validation_labels[:,0]/ \
                                          self.normSteering
            self.validation_labels[:,1] = self.validation_labels[:,1]/ \
                                          self.normThrottle
        else:
            self.normSteering = 1.0
            self.normThrottle = 1.0

        training_data = [self.training_images, self.training_labels]
        validation_data = [self.validation_images, self.validation_labels]
        return training_data, validation_data

    def load_dataset(self) -> None:
        """
            load the dataset required for training and compute the dataset
            basic statistics.
        """
        self.sp_pt = self.get_file_list() # also get the spawn point index

        # Read the data into the tensors.
        if self.sequence:
            self.training_data, self.validation_data = \
                self.load_data_sequence(self.device)
        else:
            self.training_data, self.validation_data = \
                self.load_data(self.device)

        # Define the number of samples for training
        self.n_training_samples = len(self.training_data[0])
        self.n_validation_samples = len(self.validation_data[0])
        # Compute the number of batches
        self.n_training_batches = self.n_training_samples // self.batch_size
        self.n_validation_batches = self.n_validation_samples // self.batch_size
        # Save the time stamp
        self.time_stamp = time.strftime("%y%m%d_%Hh%Mm", time.localtime())

    def inference_test_files(self, include_train_files: bool=False) -> None:
        """
          Unseen test files are by default located in a sub-folder called
          "testFiles" of the data directory.

        Parameters
        ----------
            include_train_files: (bool) include training files just to review
                                        training performance
        """
        self.data_directory = self.data_directory \
            if "testFiles" in self.data_directory \
            else \
            self.data_directory.replace("*.hdf5", "testFiles/*.hdf5")
        self.get_file_list()
        n_test_files = len(self._files)
        if include_train_files:
            trainFiles = (self.data_directory).replace("testFiles/*.hdf5",
                                                       "*.hdf5")
            trainFiles = glob.glob(trainFiles)
            self._files = self._files + trainFiles
        # Put the DNN in evaluation/predict mode
        self.torch_model.eval()
        # Ensure no "extra" gradients are computed
        with (torch.no_grad()):
            # Read the TEST data from the available HDF5 files
            for count, file in enumerate(self._files):
                titleTmp = f'Reading TEST file {file}:' if count < n_test_files\
                else f'Reading TRAINING file {file}:'
                print(f'{titleTmp} {count + 1}/{len(self._files)}')

                # Predicted label array
                predicted_steering = np.empty([0])
                predicted_throttle = np.empty([0])

                # Read the data from the HDF5 file
                tests_image, ref_label = self.read_hdf5_file(file)
                if self.normalize:
                    ref_label[:,0] = ref_label[:,0] / self.normSteering
                    ref_label[:,1] = ref_label[:,1] / self.normThrottle
                print(f'Total number of images in the file: {len(tests_image)}')

                for image_index in range(0, len(tests_image)):
                    if self.sequence:
                        inferImg = tests_image[image_index: image_index +
                                               self.sequence_length, :, :, :] \
                            .unsqueeze(0).to(self.device, dtype=torch.float32)
                    else:
                        inferImg = tests_image[image_index, :, :, :] \
                            .unsqueeze(0).to(self.device, dtype=torch.float32)

                    # Perform inference
                    inference = self.torch_model.forward(inferImg).cpu()
                    if self.sequence:
                        predicted_steering = np.append(predicted_steering,
                                                       inference[:, 0])
                        predicted_throttle = np.append(predicted_throttle,
                                                       inference[:, 1])
                    else:
                        predicted_steering = np.append(predicted_steering,
                                                       inference[:, 0])
                        predicted_throttle = np.append(predicted_throttle,
                                                       inference[:, 1])

                # Compute RMSE and save the results

                # Steering
                ground_truth_steering = np.array(ref_label[:,0])
                residual_difference_steering = \
                                ground_truth_steering - predicted_steering[0]
                rmse_steering = np.sqrt(
                                np.mean(residual_difference_steering ** 2))
                amplitude_range_steering = 2

                # Throttle
                ground_truth_throttle = np.array(ref_label[:,1])
                residual_difference_throttle = \
                    ground_truth_throttle - predicted_throttle[1]
                rmse_throttle = np.sqrt(
                                    np.mean(residual_difference_throttle ** 2))
                amplitude_range_throttle = 1

                # Build the plot title
                titleTmp = f'TEST File Name {file}' if count < n_test_files\
                                            else f'TRAINING File Name {file}'
                text_title = f'{titleTmp}\n RMSE Steering (%) => ' \
                   f'{100 * rmse_steering / amplitude_range_steering:2.1f}  ' \
                             'RMSE Throttle (%) =>' \
                   f'{100 * rmse_throttle / amplitude_range_throttle:2.1f}'

                # Create a plot
                plt.figure(figsize=(12, 8))
                plt.plot(ground_truth_steering, 'g', linewidth=4.0)
                plt.plot(predicted_steering, 'r-')
                plt.plot(ground_truth_throttle, 'k', linewidth=4.0)
                plt.plot(predicted_throttle, 'b--')
                plt.ylabel('Normalized Steering Angle and Throttle',
                           fontsize=16)
                plt.xlabel('Frame Index', fontsize=16)
                plt.grid(True)
                plt.xticks(fontsize=14)
                plt.yticks(fontsize=14)
                plt.legend(['Ground Truth - Steering',
                            'Inference - Steering',
                            'Ground Truth - Throttle',
                            'Inference - Throttle'], loc='best', fontsize=14)
                plt.ylim(-1, 1)
                plt.title(text_title, fontsize=18)
                plt.show()
