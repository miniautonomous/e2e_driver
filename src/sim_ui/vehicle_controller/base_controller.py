"""
    Purpose:
        Base class of all the vehicle controller classes.

    Author:
        Francois Charette, Ph.D. & Jose Solomon, Ph.D.

    MiniAutonomous®
"""

# Carla imports
import carla
import pygame
from pygame.locals import *

# Standard imports
from typing import Union


class BaseVehicleController(object):
    def __init__(self):
        """
            Parent class for the keyboard, steering wheel and AI controllers.

        """
        # Define the control dictionary
        self._control = None

    def parse_events(self, client, world, clock) -> \
                        Union[carla.VehicleControl, carla.WalkerControl, bool]:
        raise NotImplementedError('This method should be implemented in ' +
                                   'derived class')

    @staticmethod
    def _is_quit_shortcut(key, ctrl_held: bool = False) -> bool:
        """
            Quit shortcut key
        """
        return (key == K_ESCAPE) or (key == K_q and ctrl_held)
