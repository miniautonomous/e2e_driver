"""
    Purpose:
        Interface to control vehicle or pedestrian with a G29 Steering Wheel
        and Pedal Controller.

        Extracted directly from CARLA example code for 'DualControl' interface.

        Modifications made for Logitech G29 Steering wheel & Logitech F310 Gamepad
        by MiniAutonomous®.

    Reference:
        CARLA: An Open Urban Driving Simulator
        Alexey Dosovitskiy, German Ros, Felipe Codevilla, Antonio Lopez,
        Vladlen Koltun; PMLR 78:1-16
"""
import math
from configparser import ConfigParser

# Carla imports
import carla
import pygame
from pygame.locals import *
from sim_ui.vehicle_controller import BaseVehicleController

# Standard imports
from typing import Union
import os


# Maps a UI-selectable device profile to the exact pygame joystick
_DEVICE_PROFILES = {
    "wheel": {
        "device_name": "Logitech G29 Driving Force Racing Wheel",
        "config_file": "wheel_config.ini",
        "curve": "g29",
    },
    "joystick": {
        "device_name": "Logitech Gamepad F310",
        "config_file": "joystick_config.ini",
        "curve": "linear",
    },
}


class SteeringWheelController(BaseVehicleController):
    def __init__(self, world, key_source, device_profile: str = "wheel",
                  start_in_autopilot: bool = False):
        """
        Parameters
        ----------
        world: (carla.World) CARLA simulation environment
        key_source: the CarlaWindow instance whose keyPressEvent/
            keyReleaseEvent populate the keyboard state this
            controller reads (_held_keys / _key_up_queue). The
            joystick/wheel axes and buttons still come from pygame
            directly, unaffected by this.
        device_profile: "wheel" (G29) or "joystick" (Gamepad F310) --
            selects which connected pygame joystick device and which
            config file/response curve to use. See _DEVICE_PROFILES.
        start_in_autopilot
        """
        super().__init__()
        self._autopilot_enabled = start_in_autopilot
        self._key_source = key_source
        if isinstance(world.player, carla.Vehicle):
            self._control = carla.VehicleControl()
            world.player.set_autopilot(self._autopilot_enabled)
        elif isinstance(world.player, carla.Walker):
            self._control = carla.WalkerControl()
            self._autopilot_enabled = False
            self._rotation = world.player.get_transform().rotation
        else:
            raise NotImplementedError("Actor type not supported")
        self._steer_cache = 0.0
        world.hud.notification("Press 'H' or '?' for help.", seconds=4.0)

        # initialize the joystick/wheel device matching this profile
        pygame.joystick.init()
        profile = _DEVICE_PROFILES[device_profile]
        self._curve = profile["curve"]

        self._joystick = None
        for i in range(pygame.joystick.get_count()):
            candidate = pygame.joystick.Joystick(i)
            if candidate.get_name() == profile["device_name"]:
                self._joystick = candidate
                break
        if self._joystick is None:
            raise ValueError(
                f"No connected device matches the '{device_profile}' "
                f"profile (expected '{profile['device_name']}')")
        self._joystick.init()

        # Parser configuration -- built from this file's own location
        # rather than the process's CWD, so it resolves correctly no
        # matter where e2e_driving_gui.py is launched from.
        self._parser = ConfigParser()
        config_dir = os.path.dirname(os.path.abspath(__file__))
        self._parser.read(os.path.join(config_dir, profile["config_file"]))
        section = profile["device_name"]
        self._steer_idx = int(self._parser.get(section, 'steering_wheel'))
        self._throttle_idx = int(self._parser.get(section, 'throttle'))
        self._brake_idx = int(self._parser.get(section, 'brake'))
        self._reverse_idx = int(self._parser.get(section, 'reverse'))
        self._handbrake_idx = int(self._parser.get(section, 'handbrake'))

        # property for compatibility with the other controllers
        self.model_filename = ("Steering Wheel control: "
                               if device_profile == "wheel" else
                               "Joystick control: ")

    def parse_events(self, client, world, clock) -> (
            Union)[carla.VehicleControl, carla.WalkerControl]:
        """
            General event parser for the steering wheel controller

        Parameters
        ----------
        client
        world
        clock

        """
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return True
            elif event.type == pygame.JOYBUTTONDOWN:
                if event.button == 0:
                    world.restart()
                elif event.button == 1:
                    world.hud.toggle_info()
                elif event.button == 2:
                    world.camera_manager.toggle_camera()
                elif event.button == 3:
                    world.next_weather()
                elif event.button == self._reverse_idx:
                    self._control.gear = 1 if self._control.reverse else -1
                elif event.button == 23:
                    world.camera_manager.next_sensor()

        key_up_events, self._key_source._key_up_queue = \
            self._key_source._key_up_queue, []
        for event in key_up_events:
            if self._is_quit_shortcut(event.key, event.ctrl):
                return True
            elif event.key == K_BACKSPACE:
                world.restart()
            elif event.key == K_F1:
                world.hud.toggle_info()
            elif event.key == K_h or (event.key == K_SLASH and event.shift):
                world.hud.help.toggle()
            elif event.key == K_TAB:
                world.camera_manager.toggle_camera()
            elif event.key == K_c and event.shift:
                world.next_weather(reverse=True)
            elif event.key == K_c:
                world.next_weather()
            elif event.key == K_BACKQUOTE:
                world.camera_manager.next_sensor()
            elif K_0 < event.key <= K_9:
                world.camera_manager.set_sensor(event.key - 1 - K_0)
            elif event.key == K_r:
                world.camera_manager.toggle_recording()
            if isinstance(self._control, carla.VehicleControl):
                if event.key == K_q:
                    self._control.gear = 1 if self._control.reverse else -1
                elif event.key == K_m:
                    self._control.manual_gear_shift = \
                        not self._control.manual_gear_shift
                    self._control.gear = world.player.get_control().gear
                    world.hud.notification('%s Transmission' %
                                           ('Manual' if
                                            self._control.manual_gear_shift
                                            else 'Automatic'))
                elif (self._control.manual_gear_shift and event.key ==
                      K_COMMA):
                    self._control.gear = max(-1, self._control.gear - 1)
                elif (self._control.manual_gear_shift and event.key ==
                      K_PERIOD):
                    self._control.gear = self._control.gear + 1
                elif event.key == K_p:
                    self._autopilot_enabled = not self._autopilot_enabled
                    world.player.set_autopilot(self._autopilot_enabled)
                    world.hud.notification('Autopilot %s' %
                                           ('On' if self._autopilot_enabled
                                            else 'Off'))

        if not self._autopilot_enabled:
            if isinstance(self._control, carla.VehicleControl):
                self._parse_vehicle_keys(self._key_source._held_keys,
                                         clock.get_time())
                self._parse_vehicle_wheel()
                self._control.reverse = self._control.gear < 0
            elif isinstance(self._control, carla.WalkerControl):
                self._parse_walker_keys(self._key_source._held_keys,
                                        clock.get_time())
            # Apply control is no longer done here, but returns a control object
            return self._control

    def _parse_vehicle_keys(self, keys, milliseconds):
        self._control.throttle = 1.0 if K_UP in keys or K_w in keys else 0.0
        steer_increment = 5e-4 * milliseconds
        if K_LEFT in keys or K_a in keys:
            self._steer_cache -= steer_increment
        elif K_RIGHT in keys or K_d in keys:
            self._steer_cache += steer_increment
        else:
            self._steer_cache = 0.0
        self._steer_cache = min(0.7, max(-0.7, self._steer_cache))
        self._control.steer = round(self._steer_cache, 1)
        self._control.brake = 1.0 if K_DOWN in keys or K_s in keys else 0.0
        self._control.hand_brake = K_SPACE in keys

    def _parse_vehicle_wheel(self):
        if self._curve == "g29":
            self._parse_vehicle_wheel_g29()
        else:
            self._parse_vehicle_wheel_linear()

    def _parse_vehicle_wheel_g29(self):
        num_axes = self._joystick.get_numaxes()
        js_inputs = [float(self._joystick.get_axis(i)) for i in range(num_axes)]
        js_buttons = [float(self._joystick.get_button(i)) for i in
                      range(self._joystick.get_numbuttons())]

        """
            Custom function to map range of inputs [1, -1] to outputs [0, 1] 
            i.e 1 from inputs means nothing is pressed
            For the steering, it seems fine as it is
        """
        k1 = 1.0  # 0.55
        steer_cmd = k1 * math.tan(1.1 * js_inputs[self._steer_idx])

        k2 = 1.6  # 1.6
        throttle_cmd = k2 + (2.05 * math.log10(
            -0.7 * js_inputs[self._throttle_idx] + 1.4) - 1.2) / 0.92
        if throttle_cmd <= 0:
            throttle_cmd = 0
        elif throttle_cmd > 1:
            throttle_cmd = 1

        brake_cmd = 1.6 + (2.05 * math.log10(
            -0.7 * js_inputs[self._brake_idx] + 1.4) - 1.2) / 0.92
        if brake_cmd <= 0:
            brake_cmd = 0
        elif brake_cmd > 1:
            brake_cmd = 1

        self._control.steer = steer_cmd
        # self._control.brake = brake_cmd
        self._control.brake = 0
        self._control.throttle = throttle_cmd
        self._control.hand_brake = bool(js_buttons[self._handbrake_idx])

    def _parse_vehicle_wheel_linear(self):
        """
            Response curve for a generic gamepad-style joystick (tested
            against a Gamepad F310), confirmed via a live probe
            (claude_notes/probe_joystick.py) against this exact hardware.

            Steer/throttle (joystick_config.ini's "steering_wheel" and
            "throttle" entries) are ordinary stick axes -- rest at 0.0,
            symmetric -1..1 -- so unlike the G29 wheel path, no
            rest-at-1/full-at--1 trigger convention applies to them.
            Confirmed correct: pushing the stick forward increases
            throttle.

            Brake ("brake" entry) IS a real analog trigger on this
            hardware (rest at -1.0, full press at 1.0). Uses the standard
            rest-at-1/full-at--1 trigger convention, same as the G29
            wheel path.
        """
        num_axes = self._joystick.get_numaxes()
        js_inputs = [float(self._joystick.get_axis(i)) for i in range(num_axes)]
        js_buttons = [float(self._joystick.get_button(i)) for i in
                      range(self._joystick.get_numbuttons())]

        self._control.steer = max(-1.0, min(1.0, js_inputs[self._steer_idx]))

        # Stick convention: pushing the stick away from you (up) reads
        # as a negative axis value -- treat that as forward throttle.
        throttle_cmd = max(0.0, -js_inputs[self._throttle_idx])
        self._control.throttle = min(1.0, throttle_cmd)

        brake_cmd = (js_inputs[self._brake_idx] + 1.0) / 2.0
        self._control.brake = max(0.0, min(1.0, brake_cmd))
        self._control.hand_brake = bool(js_buttons[self._handbrake_idx])

    def _parse_walker_keys(self, keys, milliseconds):
        self._control.speed = 0.0
        if K_DOWN in keys or K_s in keys:
            self._control.speed = 0.0
        if K_LEFT in keys or K_a in keys:
            self._control.speed = .01
            self._rotation.yaw -= 0.08 * milliseconds
        if K_RIGHT in keys or K_d in keys:
            self._control.speed = .01
            self._rotation.yaw += 0.08 * milliseconds
        if K_UP in keys or K_w in keys:
            self._control.speed = 5.556 if K_LSHIFT in keys \
                else 2.778
        self._control.jump = K_SPACE in keys
        self._rotation.yaw = round(self._rotation.yaw, 1)
        self._control.direction = self._rotation.get_forward_vector()
