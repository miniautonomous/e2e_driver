"""
    Purpose:
      Module used to manage HDF5 files methods required for the Carla
      simulation application.
      This includes the following functionality;
        1) Stream to a hdf5 file the recorded or processed simulation data
        2) Review an existing hdf5 file
        3) Save an edited file to a NEW file.

    Author:
        Francois Charette, Ph.D. & Jose Solomon, Ph.D.

    MiniAutonomous®
"""
import threading
import queue
import time
import os
import h5py
import numpy as np
from typing import Union

class H5File(object):
    """
        Description:
          Class that manages the "ATTRIBUTES" information of a SINGLE HDF5 file
          and allows to view/read the image content of an existing dataset.
    """
    def __init__(self) -> None:
        """
          Initialize object properties
        """
        #-------------------- Setup the object properties ---------------------#
        self.sfVersion = ['simCarlaDataV1.0'] # SUPPORTED FILE Version
        self.attrib = {}            # dict containing the file attributes
        self.grpList = []           # list containing the group names/labels
        self.grpDataSetList = []    # list of the data sets available in
        self.grpDataSetSize = []    # list of the data sets size (number
        self.grpDataSetDim = []     # list of the data sets dimensions
        self.grpDataSetShape = []   # list of the data sets shapes
        self.grpDataSetType = []    # list of the data sets type
        self.swapColorQT: bool=True # True if channels color need to be swap
        self.sigOn: bool=True       # process/display signals if available
        self.imgDS: str='image'     # Data Set name for the image in the file!
        self.path: str=''           # Full path of the file
        self.name: str=''           # The file name (not full path)
        self.ext: str=''            # File extension, e.g., h5 or HDF5


    def file_info(self, file_path, prop_type='all', user_msg=True) -> None:
        """
          This method reads the 3 basic HDF5 File attributes and saves/writes
          them to the object property;
            1) File attributes
            2) Group list, i.e., 'self.grpList'
            3) Data set list of the first group (assuming all the groups have
               the same data set) and saves them into this object dictionary
               attribute

        INPUTS:
          filePath => is used to initialize the object property 'self.path'.

        The optional inputs are:
            propType => Which properties of the file should be read, the
                        currently supported values are:
                          1) 'all' => All three basic property will be read
                          2) 'fileAtt' => Only the file attribute will be read
                          3) 'groupList' => Only the group list will be read
                          4) 'grpDataSetList' => Only the data set of the first
                                                 group will be read
            userMsg => Boolean to let the method print status info or not about
                       the H5 file.
        """
        if not os.path.isfile(file_path): # Make sure the filePath is VALID!
            raise ValueError(f'invalid HDF5 file name? => {file_path}\n' + \
                              'method: fileInfo\nclass: h5file')
        if user_msg: # Display to the user the current file being read
            print(f'Please wait ... reading file {file_path} info!')
        # Save the file path and name into the object properties
        self.path = file_path
        self.name = os.path.basename(file_path)
        # Read all the specific file INFO
        with h5py.File(self.path, 'r') as hf:
            self.file_info_file_attrib(hf, prop_type)
            self.file_info_file_version() # fileVersion and init properties
            self.file_info_grp_list(hf, prop_type)
            self.file_info_grp_data_set_list(hf, prop_type)

    def file_info_file_version(self) -> None:
        """
            Method that verify if the file is supported, i.e., fileVersion, and
            re-initialise ALL the properties to their default values to ensure
            the instance properties are set!
        """
        self.swapColorQT = True
        self.sigOn = True
        self.imgDS = 'image'
        # Check the file version!
        if self.attrib['fileVersion'] not in self.sfVersion:
            raise ValueError(f"invalid HDF5 file version? => \
                               {self.attrib['fileVersion']}\n")


    def file_info_file_attrib(self, hr, prop_type: str= 'all') -> None:
        """
          Method that populates the 'self.attrib' property based on the USER
          selected HDF5 file.
        """
        if prop_type not in ['all', 'fileAtt']:
            return
        '''
            Go through all the files attributes and saves them in the object 
            dict. FIRST, check if ALL the attributes are strings that need to be
            decoded OR not.
        '''
        for item in hr.attrs.keys():
            # Use a SET instead of a LIST to check/determine the variable TYPE!
            if str(type(hr.attrs[item])) in {"<class 'str'>",
                                             "<class 'numpy.float64'>",
                                             "<class 'numpy.int32'>",
                                            }:
                self.attrib[item] = hr.attrs[item]
            elif str(type(hr.attrs[item])) == "<class 'numpy.ndarray'>":
                # Make sure it is NOT an empty array
                if hr.attrs[item].size != 0:
                    if str(type(hr.attrs[item][0])) == "<class 'bytes'>":
                        # Need to decode ALL the array
                        tmp_list = [hr.attrs[item][iItem].decode()
                                   for iItem in range(len(hr.attrs[item]))]
                        self.attrib[item] = tmp_list
                    elif str(type(hr.attrs[item][0])) == \
                                                      "<class 'numpy.bytes_'>":
                        self.attrib[item] = hr.attrs[item][0].decode()
                    else:
                          # Not of string type, so simply return it
                          self.attrib[item] = hr.attrs[item]
            else:
                self.attrib[item] = hr.attrs[item].decode()


    def file_info_grp_list(self, hr, prop_type: str= 'all') -> None:
        """
          Method that populates the 'self.grpList' property based on the USER
          selected HDF5 file, i.e., hr file pointer.
        """
        if prop_type in {'all', 'grpList'}:
            # Get the list of all the "root" groups available
            self.grpList = [] # Make sure the list is empty
            for item in hr:
                # Make sure it is actually a group.
                if isinstance(hr[item], h5py.Group):
                    self.grpList.append(item)


    def file_info_grp_data_set_list(self, hr, prop_type='all') -> None:
        """
          Method that populates the 'self.grpDataSetList',
          'self.grpDataSetSize', 'self.grpDataSetDim' AND 'self.grpDataSetType'
          LISTS properties based on the USER selected HDF5 file.
        """
        if prop_type not in ['all', 'grpDataSetList']:
            return
        # data sets list of the first group (Make sure ALL the list are empty)
        self.grpDataSetList = self.grpDataSetSize = self.grpDataSetDim = \
        self.grpDataSetType = []
        for item in hr[self.grpList[0]].items():
            # Save the name, (i.e., [0])
            self.grpDataSetList.append(item[0])
            # Save the size to the list
            self.grpDataSetSize.append(item[1].size)
            # Save the dimension
            self.grpDataSetDim.append(item[1].ndim)
            # Save the shape
            self.grpDataSetShape.append(item[1].shape)
            # Save the data set type
            if isinstance(item[1][()], (str, bytes)):
                self.grpDataSetType.append('str')
            else:
                self.grpDataSetType.append(item[1][()].dtype)


    def get_dataset(self, grp_name, ds_name) -> Union[float, np.ndarray]:
        """
          This method extract a single dataset found under the specified
          grpName.
        """
        # Read the dataset
        with h5py.File(self.path, 'r') as hf:
            return hf[grp_name][ds_name][()]


class SimH5(H5File):
    def __init__(self, ui_settings_obj) -> None:
        """
          This class is used to automatically save to an H5 file a new stream of
          data 'recording' from the carla simulator.
        """
        super().__init__()
        # Reference to the default uiSettings object
        self.uiSettings = ui_settings_obj
        self.fileVersion: str = 'simCarlaDataV1.0' # current file version
        self.appInfo: dict = {'appTitle': 'simCarlaUI'}
        '''
            Current full path for of the recording HDF5 file that is automatically
            filled in the method "createNewFile".
        '''
        self.record_file_path: str = ''
        # Image dimensions for class usage, set in "initStreamData" method.
        # Dimension is set when data streaming starts
        self.recHeight: int = 0
        self.recWidth: int = 0
        # Default Spawn Point, can be replaced needed when data streaming starts
        self.recSpawnPointIndex: int = 11
        # steering/throttle default attributes
        self.steerMax: float = 1.0
        self.steerMin: float = -1.0
        self.throttleMax: float = 1.0
        self.throttleMin: float = 0.0
        self.brakeMax: float = 1.0
        self.brakeMin: float = 0.0
        #-------------------------- Local Properties --------------------------#
        # File object use to write to file
        self.log_File: object = h5py.File
        # thread attributes used to do actual writing
        self.threadIsRunning: bool = False
        # lock for control of write function
        self.lock: object = threading.Lock
        # queue for storing images and driver input
        self.log_queue: object = queue.Queue
        self.t_write: object = threading.Thread


    def create_new_file(self) -> None:
        """
          Method that creates a new HDF5 logging file to save all the stream
          data.
        """
        # Create name string for log file
        date = time.strftime('%y%m%d')
        clock = time.strftime('%H%M%S')
        record_path = self.uiSettings.value("lastRecPath") or \
                os.path.join(os.path.expanduser('~'), self.appInfo['appTitle'])
        if not record_path: # Sub-folder does not exist, so create it!
            os.mkdir(record_path)
            self.uiSettings.setValue("lastRecPath", record_path)
        self.record_file_path = os.path.join(record_path,
                             f'{date}_{clock}_{self.appInfo["appTitle"]}.hdf5')


    def open_new_file(self) -> None:
        """
          Method that opens the newly created HDF5 to save the file attributes
        """
        self.log_File = h5py.File(self.record_file_path, 'w')
        self.log_File.attrs['fileVersion'] = self.fileVersion
        self.log_File.attrs['spawnPointIndex'] = str(self.recSpawnPointIndex)
        self.log_File.attrs['imgHeight'] = str(self.recHeight)
        self.log_File.attrs['imgWidth'] = str(self.recWidth)
        self.log_File.attrs['steerMax'] = str(self.steerMax)
        self.log_File.attrs['steerMin'] = str(self.steerMin)
        self.log_File.attrs['throttleMax'] = str(self.throttleMax)
        self.log_File.attrs['throttleMin'] = str(self.throttleMin)
        self.log_File.attrs['brakeMax'] = str(self.brakeMax)
        self.log_File.attrs['brakeMin'] = str(self.brakeMin)
        for k, v in self.appInfo.items(): # Save all additional information
            self.log_File.attrs[k] = str(v)


    def init_stream_data(self, img_width: int, img_height: int,
                         spIndex: int) -> None:
        """
          Method that initiate the threading an queuing of the CARLA simulation
          data
        """
        # Set image dimensions for class usage
        self.recHeight = img_height
        self.recWidth = img_width
        self.recSpawnPointIndex = spIndex
        # Set a lock for control of write function
        self.lock = threading.Lock()
        # Frame indexing within queue
        # self.frame_index = 0
        # Create a queue for storing images and driver input
        self.log_queue = queue.Queue()
        # Create a thread to do actual writing
        self.threadIsRunning = True
        self.t_write = threading.Thread(name='writeHDF5',
                                        target=self.write_queue_threading, args=())
        self.t_write.setDaemon(True)
        self.t_write.start()
        print('Initializing threading in "initStreamData" method.')


    def write_queue_threading(self) -> None:
        """
          Threaded method that de-queue the data and saves it to disk.
        """
        # Acquire a lock
        self.lock.acquire()
        try:
            while self.threadIsRunning:
                # Get the current data frame from the queue
                logData = self.log_queue.get()
                currentFrame = str(logData[0]).zfill(6)
                # Save every 20000 frames to a separate file to limit the file
                # size
                if (logData[0]%20000) == 0:
                    self.create_new_file()
                    self.open_new_file()
                self.write_data(currentFrame,  logData)
        finally:
            # Release the lock
            self.lock.release()
            print('Threading has been stopped')

    def write_data(self, currentFrame, logData) -> None:
        """
          Method that writes the de-queued "frame" data to an HDF5 file group.
        """
        frame_name = f'frame_{currentFrame}'
        self.log_File.create_group(frame_name)
        # Within each frame/group, each entry is it's own sub-dataset
        self.log_File.create_dataset(f'{frame_name}/steering', data=logData[1])
        self.log_File.create_dataset(f'{frame_name}/throttle', data=logData[2])
        self.log_File.create_dataset(f'{frame_name}/brake', data=logData[3])
        self.log_File.create_dataset(f'{frame_name}/frameRate', data=logData[4])
        self.log_File.create_dataset(f'{frame_name}/image', data=logData[5])

    def close_log_file(self) -> None:
        """
          Method that stops the threading and close the file.
        """
        self.threadIsRunning = False
        self.log_File.close()
        print(f'\nLast recorded H5 file: {self.record_file_path}\n')


class H5FileSave(SimH5):
    def __init__(self, ui_settings_obj) -> None:
        """
          This class is used to save an edited hdf5 file to a NEW HDF5 file,
        """
        super().__init__(ui_settings_obj)
        # File object use to write to file
        self.saveH5: object = h5py.File

    def new_file_header(self, full_path:str, img_width:int, img_height:int,
                        sp_index:int) -> None:
        """
          Method to create a new H5 file and save the file info header.
        """
        self.saveH5 = h5py.File(full_path, 'w')
        self.saveH5.attrs['fileVersion'] = self.fileVersion
        self.saveH5.attrs['imgHeight'] = str(img_height)
        self.saveH5.attrs['imgWidth'] = str(img_width)
        self.saveH5.attrs['spawnPointIndex'] = str(sp_index)
        self.saveH5.attrs['steerMax'] = str(self.steerMax)
        self.saveH5.attrs['steerMin'] = str(self.steerMin)
        self.saveH5.attrs['throttleMax'] = str(self.throttleMax)
        self.saveH5.attrs['throttleMin'] = str(self.throttleMin)
        for k, v in self.appInfo.items(): # Save all additional information
            self.saveH5.attrs[k] = str(v)
