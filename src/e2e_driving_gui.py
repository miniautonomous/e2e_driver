"""
    Purpose:
        GUI used to control the various options of CARLA simulator.

    Author:
        François Charette & José Solomon

    MiniAutonomous®
"""
# CARLA/e2e_driver imports
import carla
from sim_ui.data_utils.carla_h5_fileIO import SimH5, H5FileSave
from sim_ui.carla_api import CarlaWindow, CarlaAPI
from sim_ui.vehicle_controller import (KeyboardController,
                                       SteeringWheelController,
                                       AIController)

# Standard imports
import cv2
import os
import re
import time, timeit
import pygame
import sys

# PyQT imports
from PyQt6.QtWidgets import QApplication, QFileDialog

from PyQt6.QtGui import QPixmap, QImage
from PyQt6.QtCore import QTimer

# Ignore deprecation warning
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)


class CarlaControlsViewer(CarlaAPI, CarlaWindow):
    def __init__(self) -> None:
        """
            Main APP class for the miniAutonomous GUI that handles all the
            application functionality AND the various QT "slots" methods.
        """
        super().__init__()
        # Create a HDF5 file IO object for recordings.
        self.h5rec = SimH5(self.ui_settings)

        # Create a HDF5 file IO object for edited files.
        self.h5edits = H5FileSave(self.ui_settings)

        # Currently loaded file full path string
        self.current_path: str = ''

        # Image dimensions of an existing HDF5 data file, set when a new data
        # file is loaded
        self.file_height: int = 0
        self.file_width: int = 0

        # Flag to enable image resizing or not
        self.resize_img: bool = False

        # New image height and width
        self.resize_height: int = 0
        self.resize_width: int = 0

        # Index of frames to remove
        self.del_frame_indices: list = []

        # Current frame steering value
        self.steer_value: float = 0.0

        # Create timer object for the UI main loop
        self.qt_loop_timer = QTimer(self)

        # Add a QT main loop using the timer method
        self.qt_loop_timer.timeout.connect(self.carla_loop)

        # Create a timer to measure the actual FPS of the UI
        self.timer: float = 0.0

        # Keep track of the frame index for recordings
        self.rec_index: int = 0

        # Vehicle controller
        self.vehicle_controller = carla.VehicleControl()

        # Actual vehicle input
        self.event_parser = None
        self.event_parser_ON: bool = False

        # Raw image data
        self.imageData = None
        self.image_fps = 0.0

        # Property that keeps track of the CARLA server status
        self.serverStatus: bool = False

        # Property that keeps track if an HDF5 file is loaded
        self.fileLoaded: bool = False

        # Timer properties to measure FPS
        self.start_time_fps: dict = {'Default': 0.0,
                                     'Inference': 0.0,
                                     'Image': 0.0}

        # Have the pygame window share the joystick input
        os.environ["SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS"] = "1"
        # Removing PyGame window display
        os.environ["SDL_VIDEODRIVER"] = "dummy"

    def carla_loop(self) -> None:
        """
            This is the simulation MAIN QT loop that interacts with CARLA
            client to get the latest image.
        """
        if self.args.sync:
            '''
                Note: The pyGame internal loop must be slightly faster than the
                      QT loop to minimize racing conditions that leads to
                      crashes!
            '''
            self.sim_world.tick()

        # This method displays the FPS in the pygame win
        self.clock.tick_busy_loop()

        # Display the image in the QT ui
        self.live_image()

        if self.event_parser_ON:
            # Control the vehicle
            self.apply_control()

        # Update the simulation world
        self.world.tick(self.clock)
        self.world.render(self.display)

        # Update pyGame window
        pygame.display.flip()

    def init_loop(self) -> None:
        """
          Method that initialize the main loop, i.e., "carlaLoop" method.
        """
        if self.clientOnOff.isChecked():
            self.init_loop_start()
            if self.serverStatus:
                self.spawnPoint.setDisabled(True)
                self.spawnPoint.hide()
                self.spawnPointLabel.hide()
        else:
            self.init_loop_stop()
            self.spawnPoint.setDisabled(False)
            self.spawnPoint.show()
            self.spawnPointLabel.show()

    def init_loop_start(self) -> None:
        """
          This method initialize the "client" connection and starts the QT
          timer with the method "self.carlaLoop".
        """
        # Calls the method defined in CarlaAPI (environment initialization)
        self.serverStatus = True
        self.statusbar.showMessage(
                           'Please wait, connecting to CARLA server ...', 2500)
        self.statusbar.repaint()
        msg = self.connect_client()
        if msg:
            print(msg)
            self.serverStatus = False
            self.clientOnOff.setChecked(False) # Reset the button
            pygame.quit() # make sure nothing is running in the background
            self.statusbar.showMessage(msg)
            return

        # Default parser starts as a keyboard (can be switched later)
        if self.event_parser is None:
            self.event_parser = KeyboardController(self.world, self)
        self.event_parser_ON = True

        # Start the "carlaLoop" timer in msec
        self.qt_loop_timer.start(30)

        # Determines which vehicle is currently active
        all_vehicles = self.world.world.get_actors().filter('vehicle.*')
        print(all_vehicles[0])

        # Start a "user" timer!
        self.timer = time.time()

    def reset_ui_default(self) -> None:
        """
            Method that reset the UI 'Live View' tab controls to all
            their default values/states
            Note: If the BUTTONS DO NOT change state, i.e., set'...', then
                  there is NO QT signal emitted!!!
        """
        if not self.serverStatus:
            self.statusbar.showMessage(\
                    'Please make sure the CARLA server is running ...', 2500)
            self.statusbar.repaint()
            return
        # By default the traffic lights control is False,
        # i.e.,traffic lights ON!
        self.traffLightsOnOff.setChecked(False)
        # Default camera view
        self.camViewSelect.setCurrentIndex(0)
        # Turn OFF the recorder, if needed! (Reset the button)
        self.recOnOff.setChecked(False)

    def init_loop_stop(self) -> None:
        """
          This method STOPS the QT loop and pause the client connection
        """
        self.qt_loop_timer.stop()
        if self.original_settings:
            self.sim_world.apply_settings(self.original_settings)
        if self.world is not None:
            self.world.destroy()  # noqa
        pygame.quit()

    def live_image(self) -> None:
        """
            Method that displays the current image to the QT UI and if needed
            streams it to disk using the self.liveImageToDisk method.
        """
        self.fps_mesurements(timeit.default_timer(), 'Image')

        # Camera sensor may not have produced a frame yet (e.g. right after
        # a restart/respawn) -- skip this tick rather than crash.
        if self.world.camera_manager.rgbImg is None:
            return

        # Note: must use the numpy "copy" method for QImage to work!
        self.imageData = self.world.camera_manager.rgbImg.copy()  # noqa

        # Save the image ONLY if recording mode is ON
        if self.recOnOff.isChecked():
            self.live_image_to_disk(self.imageData)

        # Create a QPixmap object to render to the user
        qimage = QImage(self.imageData,
                        self.imageData.shape[1],
                        self.imageData.shape[0],
                        QImage.Format.Format_RGB888)
        pix_map = QPixmap(qimage)
        self.liveImg.setPixmap(pix_map)
        self.image_fps = self.fps_mesurements(timeit.default_timer(), 'Image')

    def traffic_lights_on_off(self) -> None:
        """
            Method that allows to toggle the carla simulation traffic lights
            on/off.
            Note that "Ignore Traffic Light" is the button name!
                -> True: traffic lights OFF
                -> False: traffic lights ON
        """
        if not self.serverStatus:
            self.statusbar.showMessage(
                    'Please make sure the CARLA server is running ...', 2500)
            self.statusbar.repaint()
            self.traffLightsOnOff.setChecked(False) # Reset the button
            return
        # Traffic lights OFF
        if self.traffLightsOnOff.isChecked(): 
            self.statusbar.showMessage('Traffic lights OFF ...', 500)
            self.statusbar.repaint()
            traffic_lights = self.world.world.get_actors().\
                                                       filter("*traffic_light*")
            self.world.world.freeze_all_traffic_lights(True)
            # Need to turn traffic lights off
            for traffic_light in traffic_lights:
                traffic_light.set_state(carla.TrafficLightState.Off)
        # Traffic lights ON
        else:
            self.statusbar.showMessage('Traffic lights ON ...', 500)
            self.statusbar.repaint()
            _ = self.world.world.get_actors().filter("*traffic_light*")
            self.world.world.freeze_all_traffic_lights(False)

    def spawn_point(self) -> None:
        # Update to the latest selected spawn point
        self.spawnPointIndex = \
                            self.spawnPointList[self.spawnPoint.currentIndex()]
        self.spawnPoint.clearFocus()

    def select_camera(self) -> None:
        """
            This method can change the camera view ONLY if the synchronization
            flag is false, i.e., self.args.sync = False.

            Note: If the synchronization flag between the server and client is
                  true, then this method will crash both!!
        """
        if not self.serverStatus:
            self.statusbar.showMessage(\
                    'Please make sure the CARLA server is running ...', 2500)
            self.statusbar.repaint()
            self.camViewSelect.setCurrentIndex(0)
            self.camViewSelect.clearFocus()
            return
        self.world.camera_manager.transform_index = \
            ((self.camViewSelect.currentIndex()) % \
             len(self.world.camera_manager._camera_transforms))
        self.world.camera_manager.set_sensor(self.world.camera_manager.index,
                                             notify=False, force_respawn=True)
        '''
            Make sure that the pyGame internal loop (i.e., self.clock) can run
            a few iterations to minimize racing conditions.
        '''
        self.camViewSelect.clearFocus()
        time.sleep(0.1)

    def select_vehicle_controller(self) -> None:
        """
            This method defines the control mechanism for the vehicle.
        """
        if not self.serverStatus:
            self.statusbar.showMessage(\
                    'Please make sure the CARLA server is running ...', 2500)
            self.statusbar.repaint()
            self.controlSelection.setCurrentIndex(0)
            self.controlSelection.clearFocus()
            return
        vehicle_controller_index = self.controlSelection.currentIndex()
        if vehicle_controller_index == 0:
            self.event_parser = KeyboardController(self.world, self)
        elif vehicle_controller_index == 1:
            self.event_parser = SteeringWheelController(self.world, self,
                                                         device_profile="wheel")
        elif vehicle_controller_index == 2:
            self.event_parser = SteeringWheelController(self.world, self,
                                                         device_profile="joystick")
        elif vehicle_controller_index == 3:
            self.event_parser_ON = False
            self.event_parser = AIController(self)
            '''
                Because the AI controller depends on where the vehicle gets
                spawned, the python "client" app needs to be:
            '''
            # 1. reset GUI to its default values
            self.reset_ui_default()
            # 2. connection with server stopped
            self.clientOnOff.setChecked(False)
            # 3. User selects the model filename, then the model gets loaded
            #    and its metadata gives back the spawn point. Skip loading
            #    entirely if the file dialog was cancelled -- model_path
            #    would be unset and load_model() would crash on it.
            if self.event_parser.select_model_file() == -1:
                sPt = 0 # default to the first spawn point
            else:
                sPt = self.event_parser.load_model()
                if sPt < 0:
                    sPt = 0 # default to the first spawn point
            # 4. set the correct spawn point
            self.spawnPointIndex = sPt
            # 5. Update the GUI button by finding the closest index in the list
            self.spawnPoint.setCurrentIndex(min(range(len(self.spawnPointList)),
                            key=lambda i: abs(self.spawnPointList[i] - sPt)))
            # 6. Reconnect the python "client"
            self.clientOnOff.setChecked(True)
            # 7. set the Traffic lights OFF
            self.traffLightsOnOff.setChecked(True)
            # 8. set the correct "camera position"
            self.camViewSelect.setCurrentIndex(1)
            self.statusbar.showMessage(f'Model Name => ' +
                                       f'{self.event_parser.model_filename}')
            self.statusbar.repaint()

        self.event_parser_ON = True
        self.controlSelection.clearFocus()

    def apply_control(self) -> None:
        """
            Conduct actual vehicle control
        """
        self.fps_mesurements(timeit.default_timer(), 'Inference')
        # Get the steering and throttle input from the pertinent controller
        self.vehicle_controller = self.event_parser.parse_events(self.client,
                                                                 self.world,
                                                                 self.clock)
        self.statusbar.showMessage(
                        f'Model Name => {self.event_parser.model_filename}: '
                        f'steer => {self.vehicle_controller.steer:.3f}, '
                        f'throttle => {self.vehicle_controller.throttle:.3f}, '
                        f'Server FPS => {self.hud.server_fps:.1f}, '
                        f'Client FPS => {self.hud.clientFps:.1f}')

        # Actual application of control input to the CARLA vehicle
        self.world.player.apply_control(self.vehicle_controller)

    def new_frame(self) -> None:
        """
            Updates the slider at the bottom of the UI with a new frame.

        """
        current_frm = int(self.h5rec.grpList[self.frameSlider.value()][6:])
        self.sliderLabel.setText(f'Frame #: {current_frm:05}')
        self.show_steer_value(current_frm)
        self.show_image(current_frm)

    def show_steer_value(self, frm_idx: int) -> None:
        """
            Updates the UI with the current frame index

        Parameters
        ----------
        frm_idx: (int) index of the current frame
        """
        self.steer_value = self.h5rec.get_dataset(
            f'frame_{frm_idx:06}', 'steering')
        # Show the value in the status bar
        self.statusbar.showMessage(f'{self.current_path}, ' +
                                   f'steering => {self.steer_value:0.2f}')

    def show_image(self, frm_idx) -> None:
        # Load an image from HDF5 file
        img_data = self.h5rec.get_dataset(
            f'frame_{frm_idx:06}', 'image')
        # Check if the image needs to be resized!
        if self.resize_img:
            img_data = cv2.resize(img_data, (self.resize_width,
                                             self.resize_height))
        '''
            Note: Must use the numpy "copy" method for QImage to work!
                  Also, when needed, swap the color channel HERE.
        '''
        img_data = img_data[:, :, [2, 1, 0]].copy()
        qimage = QImage(img_data, img_data.shape[1], img_data.shape[0],
                        QImage.Format.Format_BGR888)
        self.playBackImg.setPixmap(QPixmap(qimage))

    def recorder_on_off(self) -> None:
        """
          This method starts and stops the data recordings, i.e., saving to file
          captured images and control signals (throttle and steering)
        """
        if not self.serverStatus:
            self.statusbar.showMessage(\
                    'Please make sure the CARLA server is running ...', 2500)
            self.statusbar.repaint()
            self.recOnOff.setChecked(False) # Reset the button
            return
        if self.recOnOff.isChecked():
            # Reset the recording index
            self.rec_index = 0
            self.statusbar.showMessage(f'recording ON')

            # Note that the opening of the actual file is done within the thread
            self.h5rec.init_stream_data(self.args.width, self.args.height,
                                        self.world.world.spawnPointIndex)
        else:
            self.statusbar.showMessage('recording OFF')
            self.h5rec.close_log_file()

    def select_rec_folder(self) -> None:
        """
            Handles the selection of the directory to store recordings.
        """  # noqa
        diag_title = 'Select recordings destination folder'  # noqa
        rec_path = self.ui_settings.value("lastRecPath") \
                   or os.path.expanduser('~')
        d_path = QFileDialog.getExistingDirectory(self, diag_title, rec_path)

        # User cancelled
        if not d_path[0]:
            self.statusbar.showMessage('Recording folder selection cancelled!')
            return

        # Save to registry the folder where the selected file is located.
        self.ui_settings.setValue("lastRecPath", d_path)
        self.statusbar.showMessage(f'Selected recording folder => {d_path}')

    def live_image_to_disk(self, img_data) -> None:
        """
          Stream to disk, i.e. saves the "live" image data to HDF5 files
        """
        fps = int(round(1 / (time.time() - self.timer)))
        self.h5rec.log_queue.put((self.rec_index,
                                  self.world.player.get_control().steer,
                                  self.world.player.get_control().throttle,
                                  self.world.player.get_control().brake,
                                  fps,
                                  img_data))
        self.rec_index += 1
        self.timer = time.time()

    def open_hdf5(self) -> None:
        """
            This method opens and loads data from a previously recorded
            HDF5 file.
        """
        self.fileLoaded = True
        diag_title = 'Open miniAV HDF5 file'  # noqa
        f_type = '(*.hdf5)'
        dflt_path = self.ui_settings.value("lastPath") \
                    or os.path.expanduser('~')
        f_path = QFileDialog.getOpenFileName(self, diag_title, dflt_path,
                                             filter=f_type)
        # User cancelled
        if not f_path[0]:
            self.statusbar.showMessage('File selection cancelled!')
            self.fileLoaded = False
            return

        # Save to registry the folder where the selected file is located
        self.ui_settings.setValue("lastPath", os.path.split(f_path[0])[0])

        # Get the file info
        self.current_path = f_path[0]
        self.h5rec.file_info(f_path[0], user_msg=False)
        print(f'{f_path[0]} is loaded')
        self.statusbar.showMessage(f'{f_path[0]} is loaded')

        # Get the default Height and with of the file images
        self.file_height = int(self.h5rec.attrib["imgHeight"])
        self.file_width = int(self.h5rec.attrib["imgWidth"])

        # Assign as default values these dimensions to the resize box
        self.widthSize.setText(str(self.file_width))
        self.heightSize.setText(str(self.file_height))

        # Reset the slider properties
        self.sliderLabel.setText(self.h5rec.grpList[0])
        self.frameSlider.setValue(0)
        self.frameSlider.setMaximum(len(self.h5rec.grpList) - 1)
        self.new_frame()

    def resize_image(self) -> None:
        """
            Method that sets up the image resizing parameters and
            whether resizing should be turned on/off
        """
        if not self.fileLoaded:
            self.statusbar.showMessage(
                                'Please, first load an HDF5 file ...', 2500)
            self.statusbar.repaint()
            self.widthSize.setText('')
            self.widthSize.clearFocus()
            self.heightSize.setText('')
            self.heightSize.clearFocus()
            return
        if self.widthSize.isModified():
            self.resize_img = True
            self.resize_width = int(self.widthSize.text())
            # Calculate the image height with respect to the aspect ratio
            self.resize_height = int((self.resize_width / self.file_width)
                                     * self.file_height)
        elif self.heightSize.isModified():
            self.resize_img = True
            self.resize_height = int(self.heightSize.text())
            # Calculate the image width with respect to the aspect ratio
            self.resize_width = int((self.resize_height / self.file_height)
                                    * self.file_width)
        else:
            self.resize_img = False

        # Use the "setText" method that ALSO resets the modified flags to False
        self.widthSize.setText(str(self.resize_width))
        self.heightSize.setText(str(self.resize_height))

        # Make sure the cursor focus is off
        self.widthSize.clearFocus()
        self.heightSize.clearFocus()

        # apply it to the currently displayed image
        self.show_image(self.frameSlider.value())

    def reset_image_size(self) -> None:
        """
            Method that resets the image AND disable the image resize.
        """
        if not self.fileLoaded:
            self.statusbar.showMessage(\
                                'Please, first select an HDF5 file ...', 2500)
            self.statusbar.repaint()
            return
        self.widthSize.setText(str(self.file_width))
        self.heightSize.setText(str(self.file_height))
        self.resize_img = False

        # Apply it to the currently displayed image
        self.show_image(self.frameSlider.value())

    def delete_frames(self, info_user: bool=False) -> None:
        """
            Method that builds the list of frames based on the user's input.
        """
        if not self.fileLoaded:
            self.statusbar.showMessage(
                                'Please, first select an HDF5 file ...', 2500)
            self.statusbar.repaint()
            self.deleteFrames.setText('')
            self.deleteFrames.clearFocus()
            return
        '''
            Get the user inputs and converts it into a list of indices, then calls
            the "expand_ranges" method to process the string and create a comma
            separated string list of indices
        '''
        self.del_frame_indices = self.expand_ranges(self.deleteFrames.text())

        '''
            Converts the comma separated string into a list of integers making
            sure to ignore any other chars that might have been left behind,
            e.g., spaces/blanks
        '''
        self.del_frame_indices = [int(x) for x in \
                                  self.del_frame_indices.split(',') \
                                  if x.strip().isdigit()]
        if info_user:
            print(self.del_frame_indices)
        self.deleteFrames.clearFocus()

    def save_new_file(self) -> None:
        """
            Method that saves the image resizing to a NEW HDF5 file.
        """
        if self.resize_img is False:
            msg="Nothing to save since there are NO image resizing specified"
            print(msg)
            self.statusbar.showMessage(msg, 2500)
            return

        # Specify a filename
        file_name = (os.path.splitext(os.path.basename(self.current_path))[0] +
                     f"_{self.resize_width}x{self.resize_height}.hdf5")

        # Set a path to save the file
        '''
            Finds the last path that was used for recording data or defaults to
            the user folder AND suggest the new filename!
        '''
        save_path = self.ui_settings.value("lastPath") or \
                    os.path.join(os.path.expanduser('~'),
                                 self.appInfo['appTitle'])  # noqa
        f_path = QFileDialog.getSaveFileName(self, "NEW HDF5 filename",
                                             os.path.join(save_path, file_name),
                                             filter='*.hdf5')[0]

        # User cancelled the file dialog box
        if not f_path:
            self.statusbar.showMessage('File selection cancelled!')
            return

        # Create a new HDF5 file
        self.h5edits.new_file_header(f_path, self.resize_width,
                                     self.resize_height,
                                     self.h5rec.recSpawnPointIndex)
        '''
            Loop around the groups to:
                1. Select only the desired groups
                2. Get a copy of the other data sets in the group
                3. Resize the image according to the user inputs
        '''
        for item in self.h5rec.grpList:
            # Make sure it is a frame that is NOT in the frames delete list!
            if int(item[6:]) not in self.del_frame_indices:
                self.h5edits.saveH5.create_group(item)
                self.h5edits.saveH5.create_dataset(f'{item}/steering',
                        data=self.h5rec.get_dataset(item, 'steering'))
                self.h5edits.saveH5.create_dataset(f'{item}/throttle',
                        data=self.h5rec.get_dataset(item, 'throttle'))
                self.h5edits.saveH5.create_dataset(f'{item}/frameRate',
                        data=self.h5rec.get_dataset(item, 'frameRate'))

                # Need to process the image "resizing" prior to saving
                tmp = self.h5rec.get_dataset(item, 'image')
                tmp = cv2.resize(tmp, (self.resize_width,
                                       self.resize_height))
                # Save the resized image to file
                self.h5edits.saveH5.create_dataset(f'{item}/image', data=tmp)

                # Send info to the terminal
                tmp_info = f"Saving frame # => {int(item[6:])}"
                print(tmp_info, end='\r')
        self.h5edits.saveH5.close()  # noqa
        print("\033[K" + f"Done, closing file => {f_path}!")

    def fps_mesurements(self, current_time, name: str = 'Default') -> str:
        exec_time = current_time - self.start_time_fps[name]
        self.start_time_fps[name] = current_time
        return f'{name} FPS => {1.0/exec_time:.1f}'


    @staticmethod
    def expand_ranges(s: str) -> str:
        """
            The following function can be found on the web at:
            https://codereview.stackexchange.com/questions/101497/
                    parsing-a-list-of-single-numbers-and-number-ranges

            NOTE:
                This function takes a comma-delimited string that has a
                combination of single indices or range of indices, e.g.,
                '1,2,3-9,33,46-50,78,4' and converts it to a string with only
                single indices separated by commas, e.g.,
                '1,2,3,4,5,6,7,8,9,33,46,47,48,49,50,78,4'. It just
                expands the ranges, does NOT deal with duplicates.

            In the following command, first, do the range expansion,
            then replace spaces with commas. From there, remove all
            non-digit characters and keep all commas, spaces and dashes.
        """
        return re.sub(
            r'(\d+)-(\d+)',
            lambda match: ','.join(str(i) for i in range(int(match.group(1)),
                                                         int(match.group(2))
                                                         + 1)),
            re.sub(" ", ",", re.sub("[^0-9, -]", "", s)))


# We begin at the end
if __name__ == "__main__":
    # Start the QT engine
    app = QApplication(sys.argv)

    # Configure the CARLA view window
    win = CarlaControlsViewer()
    win.show()
    try:
        sys.exit(app.exec())
    except SystemExit:
        print('Closing Window')
