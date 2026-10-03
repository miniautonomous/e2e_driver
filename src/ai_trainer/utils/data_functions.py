"""
    Purpose:
        GUI used to control the various options of CARLA simulator.

    Author:
        Francois Charette, Ph.D. & Jose Solomon, Ph.D.

    MiniAutonomous®
"""
import numpy as np
import time


class DataUtils:
    def __init__(self):
        """
            Miscellaneous numeric and data utilities used in various parts of
            the code.

        """
        self.timer_start = 0
        self.circular_index = 0
        self.circular_buffer = None
        self.circular_buffer_length = 0

    def initiate_time(self):
        self.timer_start = time.time()

    def get_timer(self):
        return time.time() - self.timer_start

    def create_circular_buffer(self, buffer_length: int, buffer_shape: tuple):
        """
          This method creates a circular buffer for RGB images, i.e., 3D data
          (width, height, channels).  It can be used for the image sequencing
          for recurrent DNN architectures.
          It uses a "main" buffer that is 2*buffer size and a slicing to get the
          correct values.

        Parameters
        ----------
        buffer_length: (int) buffer length
        buffer_shape: (tuple) shape of buffer
        """
        self.circular_buffer_length = buffer_length
        # Create a buffer
        self.circular_buffer = np.zeros((int(2 *
                                             self.circular_buffer_length),
                                         int(buffer_shape[0]),
                                         int(buffer_shape[1]),
                                         int(buffer_shape[2])), np.uint8)
        # Make sure to reset the index
        self.circular_index = 0

    def get_buffer(self, new_data):
        """
          This method adds the new data to the main circular buffer, then does
          the slicing to return the desired sequence.  This acts as a
          RIGHT-to-LEFT FIFO buffer.

        Parameters
        ----------
        new_data: new data to be added to the circular buffer

        Returns
        -------
        self.circular_buffer: current state of the circular buffer
        """
        tmp_idx = (self.circular_index % self.circular_buffer_length)
        self.circular_buffer[tmp_idx, :, :, :] = new_data
        self.circular_buffer[tmp_idx + self.circular_buffer_length, \
                             :, :, :] = new_data
        self.circular_index += 1
        return self.circular_buffer[tmp_idx + 1:tmp_idx + 1 + \
                                    self.circular_buffer_length, :, :, :]
