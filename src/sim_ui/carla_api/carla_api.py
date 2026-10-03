"""
    Purpose:
      ...

    Author:
        Francois Charette, Ph.D. & Jose Solomon, Ph.D.

    MiniAutonomous®
"""

# CARLA/e2e_driver imports
import carla
from sim_ui.world import World
from sim_ui.carla_utils import HUD
from sim_ui.vehicle_controller import (KeyboardController,
                                       SteeringWheelController,
                                       AIController)

# Standard imports
from dataclasses import dataclass
import pygame


@dataclass
class InputArgs:
    """
        CARLA self.client input arguments
    """
    autopilot: bool = False
    debug: bool = False
    filter: str = 'vehicle.*'
    gamma: float = 2.2
    # To get access to the Mustang ? Default is '2'
    generation: str = '1'
    # Make sure that it matches with "res"
    height: int = 480
    width: int = 640
    # Make sure that it matches with "height"/"width"
    res: str = '640x480'
    host: str = '127.0.0.1'
    port: int = 2000
    rolename: str = 'hero'
    sync: bool = False


class CarlaAPI(object):
    def __init__(self) -> None:
        """
            Sets up the classes to connect this UI with the CARLA server.
        """
        super().__init__()
        self.args: object = InputArgs
        self.client: object = carla.Client
        self.sim_world: object = carla.Client.get_world
        self.traffic_manager: object = carla.Client.get_trafficmanager
        self.hud: object = HUD
        self.world: object = World
        self.controller: object = KeyboardController
        self.str_wheel_controller: object = SteeringWheelController
        self.ai_controller: object = AIController
        self.clock: object = pygame.time.Clock
        self.settings: object
        self.original_settings: object
        self.display: object
        # List of supported spawn point index
        self.spawnPointList: list = [4, 6, 78, 104]
        # default to the first available spawn point!
        self.spawnPointIndex: int = self.spawnPointList[0]

    def connect_client(self) -> str:
        """
          Method that initialize the connection between CARLA client and server
        """
        pygame.init()
        pygame.font.init()
        self.world = None
        self.original_settings = None

        try:
            self.client = carla.Client(self.args.host, self.args.port)
            self.client.set_timeout(10.0)
            try:
                self.sim_world = self.client.get_world()
            except Exception as e:
                print(f'Exception {e} occurred!')
                return "Please make sure the CARLA server is running ..."

            if self.args.sync:
                self.original_settings = self.sim_world.get_settings()
                self.settings = self.sim_world.get_settings()
                if not self.settings.synchronous_mode:
                    self.settings.synchronous_mode = True
                    self.settings.fixed_delta_seconds = 0.05
                self.sim_world.apply_settings(self.settings)
                self.traffic_manager = self.client.get_trafficmanager()
                self.traffic_manager.set_synchronous_mode(True)

            if self.args.autopilot and not \
                        self.sim_world.get_settings().synchronous_mode:
                print("WARNING: You are currently in asynchronous mode and "
                        "could  experience some issues with the traffic "
                        "simulation")

            self.display = pygame.display.set_mode(
                                        (self.args.width,self.args.height),
                                        pygame.HWSURFACE | pygame.DOUBLEBUF)
            self.display.fill((0, 0, 0))
            pygame.display.flip()
            self.hud = HUD(self.args.width, self.args.height)
            self.world = World(self.sim_world, self.hud, self.args,
                               self.spawnPointIndex)
            self.controller = KeyboardController(self.world, self,
                                                    self.args.autopilot)
            if self.args.sync:
                self.sim_world.tick()
            else:
                self.sim_world.wait_for_tick()
            self.clock = pygame.time.Clock()
            return ""
        except Exception as e:
            print(f'\nCould NOT connect to CARLA server? Error states: {e}')
            exit(-1)

