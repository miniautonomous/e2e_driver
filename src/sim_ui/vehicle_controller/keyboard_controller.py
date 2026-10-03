"""
    Purpose:
        Interface to control vehicle or pedestrian with a keyboard.

        Extracted from CARLA example code for manual keyboard control.

    Reference:
        CARLA: An Open Urban Driving Simulator
        Alexey Dosovitskiy, German Ros, Felipe Codevilla, Antonio Lopez,
        Vladlen Koltun; PMLR 78:1-16
"""

# Carla imports
import carla
from pygame.locals import *
from sim_ui.vehicle_controller import BaseVehicleController

# Standard imports
from typing import Union


class KeyboardController(BaseVehicleController):
    def __init__(self, world, key_source, start_in_autopilot: bool = False):
        """
        Parameters
        ----------
            world: (carla.World) CARLA simulation environment
            key_source: the CarlaWindow instance whose keyPressEvent/
                keyReleaseEvent populate the keyboard state this
                controller reads (_held_keys / _key_up_queue).
            start_in_autopilot
        """
        super().__init__()
        self._autopilot_enabled = start_in_autopilot
        self._key_source = key_source
        # We are dealing with a vehicle
        if isinstance(world.player, carla.Vehicle):
            self._control = carla.VehicleControl()
            world.player.set_autopilot(self._autopilot_enabled)
            self._lights = carla.VehicleLightState.NONE
            world.player.set_light_state(self._lights)
        # We are dealing with a pedestrian
        elif isinstance(world.player, carla.Walker):
            self._control = carla.WalkerControl()
            self._autopilot_enabled = False
            self._rotation = world.player.get_transform().rotation
        else:
            raise NotImplementedError("Actor type not supported")
        self._steer_cache = 0.0
        world.hud.notification("Press 'H' or '?' for help.", seconds=5.0)
        # property for compatilibility with the other controllers
        self.model_filename = "Keyboard control: "

    def parse_events(self, client, world, clock) -> Union[carla.VehicleControl,
        carla.WalkerControl, bool]:
        """
            General event parser for the keyboard controller.

        Parameters
        ----------
        client
        world
        clock

        """
        # Current light state
        current_lights = None
        if isinstance(self._control, carla.VehicleControl):
            current_lights = self._lights
        key_up_events, self._key_source._key_up_queue = \
            self._key_source._key_up_queue, []
        for event in key_up_events:
            if self._is_quit_shortcut(event.key, event.ctrl):
                return True
            elif event.key == K_BACKSPACE:
                if self._autopilot_enabled:
                    world.player.set_autopilot(False)
                    world.restart()
                    world.player.set_autopilot(True)
                else:
                    world.restart()
            elif event.key == K_F1:
                world.hud.toggle_info()
            elif event.key == K_v and event.shift:
                world.next_map_layer(reverse=True)
            elif event.key == K_v:
                world.next_map_layer()
            elif event.key == K_b and event.shift:
                world.load_map_layer(unload=True)
            elif event.key == K_b:
                world.load_map_layer()
            elif event.key == K_h or (event.key == K_SLASH and event.shift):
                world.hud.help.toggle()
            elif event.key == K_TAB:
                world.camera_manager.toggle_camera()
            elif event.key == K_c and event.shift:
                world.next_weather(reverse=True)
            elif event.key == K_c:
                world.next_weather()
            elif event.key == K_g:
                world.toggle_radar()
            elif event.key == K_BACKQUOTE:
                world.camera_manager.next_sensor()
            elif event.key == K_n:
                world.camera_manager.next_sensor()
            elif event.key == K_w and event.ctrl:
                if world.constant_velocity_enabled:
                    world.player.disable_constant_velocity()
                    world.constant_velocity_enabled = False
                    world.hud.notification("Disabled Constant"
                                            " Velocity Mode")
                else:
                    world.player.enable_constant_velocity(
                        carla.Vector3D(17, 0, 0))
                    world.constant_velocity_enabled = True
                    world.hud.notification("Enabled Constant Velocity"
                                            " Mode at 60 km/h")
            elif event.key == K_o:
                try:
                    if world.doors_are_open:
                        world.hud.notification("Closing Doors")
                        world.doors_are_open = False
                        world.player.close_door(carla.VehicleDoor.All)
                    else:
                        world.hud.notification("Opening doors")
                        world.doors_are_open = True
                        world.player.open_door(carla.VehicleDoor.All)
                except Exception as e:
                    print(f'Unable open player door due to {e}')
                    pass
            elif event.key == K_t:
                if world.show_vehicle_telemetry:
                    world.player.show_debug_telemetry(False)
                    world.show_vehicle_telemetry = False
                    world.hud.notification("Disabled Vehicle Telemetry")
                else:
                    try:
                        world.player.show_debug_telemetry(True)
                        world.show_vehicle_telemetry = True
                        world.hud.notification("Enabled Vehicle Telemetry")
                    except Exception as e:
                        print(f'Unable to set up hud due to {e}')
                        pass
            elif K_0 < event.key <= K_9:
                index_ctrl = 0
                if event.ctrl:
                    index_ctrl = 9
                world.camera_manager.set_sensor(event.key
                                                - 1 - K_0 + index_ctrl)
            elif event.key == K_r and not event.ctrl:
                world.camera_manager.toggle_recording()
            elif event.key == K_r and event.ctrl:
                if world.recording_enabled:
                    client.stop_recorder()
                    world.recording_enabled = False
                    world.hud.notification("Recorder is OFF")
                else:
                    client.start_recorder("manual_recording.rec")
                    world.recording_enabled = True
                    world.hud.notification("Recorder is ON")
            elif event.key == K_p and event.ctrl:
                # Stop recorder
                client.stop_recorder()
                world.recording_enabled = False
                # Work around to fix camera at start of replaying
                current_index = world.camera_manager.index
                world.destroy_sensors()
                # Disable autopilot
                self._autopilot_enabled = False
                world.player.set_autopilot(self._autopilot_enabled)
                world.hud.notification("Replaying file"
                                        " 'manual_recording.rec'")
                # Replayer
                client.replay_file("manual_recording.rec",
                                    world.recording_start, 0, 0)
                world.camera_manager.set_sensor(current_index)
            elif event.key == K_MINUS and event.ctrl:
                if event.shift:
                    world.recording_start -= 10
                else:
                    world.recording_start -= 1
                world.hud.notification("Recording start time is %d"
                                        % (world.recording_start))
            elif event.key == K_EQUALS and event.ctrl:
                if event.shift:
                    world.recording_start += 10
                else:
                    world.recording_start += 1
                world.hud.notification("Recording start time is %d"
                                        % (world.recording_start))
            if isinstance(self._control, carla.VehicleControl):
                if event.key == K_q:
                    self._control.gear = 1 if self._control.reverse else -1
                elif event.key == K_m:
                    self._control.manual_gear_shift =\
                        not self._control.manual_gear_shift
                    self._control.gear = world.player.get_control().gear
                    world.hud.notification('%s Transmission' %
                                           ('Manual' if
                                            self._control.manual_gear_shift
                                            else 'Automatic'))
                elif (self._control.manual_gear_shift and event.key
                      == K_COMMA):
                    self._control.gear = max(-1, self._control.gear - 1)
                elif (self._control.manual_gear_shift and event.key
                      == K_PERIOD):
                    self._control.gear = self._control.gear + 1
                elif event.key == K_p and not event.ctrl:
                    self._autopilot_enabled = not self._autopilot_enabled
                    world.player.set_autopilot(self._autopilot_enabled)
                    world.hud.notification(
                        'Autopilot %s' % ('On' if self._autopilot_enabled
                                          else 'Off'))
                elif event.key == K_l and event.ctrl:
                    current_lights ^= carla.VehicleLightState.Special1
                elif event.key == K_l and event.shift:
                    current_lights ^= carla.VehicleLightState.HighBeam
                elif event.key == K_l:
                    # Use 'L' key to switch between lights:
                    # closed -> position -> low beam -> fog
                    if not self._lights & carla.VehicleLightState.Position:
                        world.hud.notification("Position lights")
                        current_lights |= carla.VehicleLightState.Position
                    else:
                        world.hud.notification("Low beam lights")
                        current_lights |= carla.VehicleLightState.LowBeam
                    if self._lights & carla.VehicleLightState.LowBeam:
                        world.hud.notification("Fog lights")
                        current_lights |= carla.VehicleLightState.Fog
                    if self._lights & carla.VehicleLightState.Fog:
                        world.hud.notification("Lights off")
                        current_lights ^= carla.VehicleLightState.Position
                        current_lights ^= carla.VehicleLightState.LowBeam
                        current_lights ^= carla.VehicleLightState.Fog
                elif event.key == K_i:
                    current_lights ^= carla.VehicleLightState.Interior
                elif event.key == K_z:
                    current_lights ^= carla.VehicleLightState.LeftBlinker
                elif event.key == K_x:
                    current_lights ^= carla.VehicleLightState.RightBlinker

        if not self._autopilot_enabled:
            if isinstance(self._control, carla.VehicleControl):
                self._parse_vehicle_keys(self._key_source._held_keys,
                                         clock.get_time())
                self._control.reverse = self._control.gear < 0
                # Set automatic control-related vehicle lights
                if self._control.brake:
                    current_lights |= carla.VehicleLightState.Brake
                else: # Remove the Brake flag
                    current_lights &= ~carla.VehicleLightState.Brake
                if self._control.reverse:
                    current_lights |= carla.VehicleLightState.Reverse
                else: # Remove the Reverse flag
                    current_lights &= ~carla.VehicleLightState.Reverse
                # Change the light state only if necessary
                if current_lights != self._lights:
                    self._lights = current_lights
                    world.player.set_light_state(
                        carla.VehicleLightState(self._lights))
            elif isinstance(self._control, carla.WalkerControl):
                self._parse_walker_keys(self._key_source._held_keys,
                                        clock.get_time(), world)
            # Apply control is no longer done here, but returns a control object
            return self._control
                        
    def _parse_vehicle_keys(self, keys, milliseconds):
        """
            Car/motorcycle specific keyboard interface
        Parameters
        ----------
        keys:
        milliseconds

        Returns
        -------

        """
        if K_UP in keys or K_w in keys:
            self._control.throttle = min(self._control.throttle + 0.01, 1.00)
        else:
            self._control.throttle = 0.0

        if K_DOWN in keys or K_s in keys:
            self._control.brake = min(self._control.brake + 0.2, 1)
        else:
            self._control.brake = 0

        steer_increment = 5e-4 * milliseconds
        if K_LEFT in keys or K_a in keys:
            if self._steer_cache > 0:
                self._steer_cache = 0
            else:
                self._steer_cache -= steer_increment
        elif K_RIGHT in keys or K_d in keys:
            if self._steer_cache < 0:
                self._steer_cache = 0
            else:
                self._steer_cache += steer_increment
        else:
            self._steer_cache = 0.0
        self._steer_cache = min(0.7, max(-0.7, self._steer_cache))
        self._control.steer = round(self._steer_cache, 1)
        self._control.hand_brake = K_SPACE in keys

    def _parse_walker_keys(self, keys, milliseconds, world):
        """
            Walker specific keyboard interface
        @TODO: Add types to the declarations once you have a run environment
        Parameters
        ----------
        keys
        milliseconds
        world

        Returns
        -------
        """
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
            self._control.speed = world.player_max_speed_fast if\
                K_LSHIFT in keys else \
                world.player_max_speed
        self._control.jump = K_SPACE in keys
        self._rotation.yaw = round(self._rotation.yaw, 1)
        self._control.direction = self._rotation.get_forward_vector()
