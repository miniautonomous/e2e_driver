"""
    Purpose:
        Qt UI class for CARLA client. It handles
        1) the GUI Window opening/closing
        2) all the UI related buttons/events, i.e, signals.

    Author:
        Francois Charette, Ph.D. & Jose Solomon, Ph.D.

    MiniAutonomous®
"""

# Import the PyQt6 UI code generator python module
from sim_ui.ui import Ui_MainWindow

# PyQT imports
from PyQt6.QtWidgets import QMainWindow
from PyQt6.QtCore import QSettings, Qt

# Standard imports
from dataclasses import dataclass
from typing import Optional

# pygame's key constants are reused purely as a shared vocabulary between
# this Qt window and the vehicle controllers -- pygame never sees a real
# keyboard event.
from pygame.locals import (K_ESCAPE, K_UP, K_DOWN, K_LEFT, K_RIGHT,
                            K_BACKSPACE, K_F1, K_TAB, K_LSHIFT)

# Qt keys with no printable event.text() representation that the vehicle
# controllers reference. Printable keys (letters, digits, space,
# punctuation) are translated straight from event.text() instead -- see
# _qt_key_to_pygame().
_QT_SPECIAL_KEY_TO_PYGAME = {
    Qt.Key.Key_Escape: K_ESCAPE,
    Qt.Key.Key_Up: K_UP,
    Qt.Key.Key_Down: K_DOWN,
    Qt.Key.Key_Left: K_LEFT,
    Qt.Key.Key_Right: K_RIGHT,
    Qt.Key.Key_Backspace: K_BACKSPACE,
    Qt.Key.Key_F1: K_F1,
    Qt.Key.Key_Tab: K_TAB,
    Qt.Key.Key_Shift: K_LSHIFT,
}

def _qt_key_to_pygame(event) -> Optional[int]:
    """
        Translate a Qt key event into matching pygame constant
    """
    text = event.text()
    if len(text) == 1 and text.isprintable():
        return ord(text.lower())
    return _QT_SPECIAL_KEY_TO_PYGAME.get(event.key())

@dataclass
class KeyUpEvent:
    key: int
    ctrl: bool
    shift: bool


class CarlaWindow(QMainWindow, Ui_MainWindow):
    def __init__(self) -> None:
        super().__init__()
        # 'setupUi' method is "automatically" created by designer
        self.setupUi(self)
        '''
            Call the local method to manage the various "custom" methods that
            need to be attached to the various UI buttons/events, i.e., signals.
        '''
        self.connect_signals_slots()
        '''
            Set/save the organization's name and the application name to create
            a new section in Windows registry
        '''
        self.ui_settings = QSettings('miniAutonomous', 'carlaUI')
        '''
            Initial window size/position saved in the registry from the last
            Window. If NOT found in the registry, use default values.
        '''
        window_screen_geometry = self.ui_settings.value("windowScreenGeometry")
        window_screen_state = self.ui_settings.value("windowScreenState")
        if window_screen_geometry:
            self.restoreGeometry(window_screen_geometry)
        else:
            self.resize(600, 400)
        if window_screen_state:
            self.restoreState(window_screen_state)

        # Keyboard state fed to the vehicle controllers 
        self._held_keys: set = set()
        self._key_up_queue: list = []

    def keyPressEvent(self, event) -> None: 
        if not event.isAutoRepeat():
            key = _qt_key_to_pygame(event)
            if key is not None:
                self._held_keys.add(key)
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event) -> None:
        if not event.isAutoRepeat():
            key = _qt_key_to_pygame(event)
            if key is not None:
                self._held_keys.discard(key)
                self._key_up_queue.append(KeyUpEvent(
                    key=key,
                    ctrl=bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier),
                    shift=bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
                ))
        super().keyReleaseEvent(event)

    def connect_signals_slots(self) -> None:
        """
            Handles the interface between the UI buttons/events,
            i.e., "signals", and the carlaAPI class methods, i.e., "slots".

            Many of the methods are referenced from within the Ui_MainWindow
            class. This creates a number of 'unresolved reference' warnings
            when 'noqa' is not applied.
        """
        # Slider control to select images
        self.frameSlider.valueChanged.connect(self.new_frame)

        # Menu items
        self.actionOpen_HDF5.triggered.connect(self.open_hdf5)
        self.actionSelect_Recording_Folder.triggered.\
                                                connect(self.select_rec_folder)
        self.actionDevelopment_code.triggered.connect(self.reset_ui_default)
        # Radio buttons
        self.clientOnOff.toggled.connect(self.init_loop)
        self.traffLightsOnOff.toggled.connect(self.traffic_lights_on_off)

        # Check mark boxes
        self.recOnOff.toggled.connect(self.recorder_on_off)

        # Push buttons
        self.resetDimButton.clicked.connect(self.reset_image_size)
        self.saveFileButton.clicked.connect(self.save_new_file)

        # QLineEdit
        self.widthSize.returnPressed.connect(self.resize_image)
        self.heightSize.returnPressed.connect(self.resize_image)
        self.deleteFrames.returnPressed.connect(self.delete_frames)

        # Pop-up combo boxes
        self.camViewSelect.currentIndexChanged.connect(self.select_camera)
        self.controlSelection.currentIndexChanged.connect\
                                               (self.select_vehicle_controller)
        self.spawnPoint.currentIndexChanged.connect(self.spawn_point)

    # Window closing, i.e., pressing the "X" in the top right corner
    def closeEvent(self, e) -> None:
        # Write window size and position to the registry for next "window"
        self.ui_settings.setValue("windowScreenGeometry", self.saveGeometry())
        self.ui_settings.setValue("windowScreenState", self.saveState())
        e.accept()
