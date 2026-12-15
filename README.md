# Deep Learning in the Visual Domain
This is the accompanying repository to the book [_"Deep Learning in the Visual Domain: Backpropagation in Theory, Code & 
Practice for Convolutional Networks and Vision Transformers"_](https://www.wiley.com/en-us/shop/general-introductory-electrical-electronics-engineering/deep-learning-in-the-visual-domain-backpropagation-in-theory-code-and-practice-for-convolutional-networks-and-vision-transformers-p-9781394427918),
by José Solomon and François Charette. It is the companion source code to Chapter 6: an end-to-end 
GUI built on top of the [CARLA](https://carla.org/) urban driving simulator, used to record training data, train 
several neural network architectures, and drive the simulated vehicle autonomously using the trained model's inference.

<br>

# Contents
* [Installation](#installation)
  * [Python Requirements](#python-requirements)
  * [CARLA Simulator](#carla-simulator)
* [Tutorials](#tutorials)
  * [CARLA Client GUI](#carla-client-gui)
  * [CARLA Server](#carla-server)
  * [Qt Designer](#qt-designer)
* [Training Data & Trained Models](#training-data--trained-models)
* [Controls](#controls)
  * [Keyboard](#keyboard)
  * [Steering Wheel](#steering-wheel)
  * [Joystick](#joystick)
  * [AI (Autonomous)](#ai-autonomous)
* [Running the Tests](#running-the-tests)
* [Troubleshooting](#troubleshooting)
  * [Cannot Connect to CARLA Server](#cannot-connect-to-carla-server)
* [Contributing](#contributing)
* [Appendix](#appendix)
  * [Simulator Vehicle Selection](#simulator-vehicle-selection)
  * [Simulator Spawn Points](#simulator-spawn-points)

<br>

---
# Installation
An Integrated Development Environment (IDE), Python, and the CARLA Simulator are required to run this repository.

<br>

## Python Requirements
Two ways to set up the environment -- pick whichever fits your workflow.

**Conda** (recommended if you're following along without much Python packaging experience):
```
conda env create -f environment.yml
conda activate e2e_driver
```

**Plain venv + pip** (this is what was used to validate the packaging for this release):
```
python3.8 -m venv .venv
source .venv/bin/activate
pip install -e .
```
Python 3.8 specifically -- the CARLA 0.9.15 client wheel is only published for a handful of Python versions, and 3.8 is 
the one this repository is built and tested against.

<br>

## CARLA Simulator
[CARLA](https://github.com/carla-simulator/carla) is an open source urban driving simulator.

<u>Reference:</u><br>
<i>CARLA: An Open Urban Driving Simulator</i><br>
Alexey Dosovitskiy, German Ros, Felipe Codevilla, Antonio Lopez, Vladlen Koltun; PMLR 78:1-16<br>
[PDF](https://proceedings.mlr.press/v78/dosovitskiy17a/dosovitskiy17a.pdf), 
[talk](https://www.youtube.com/watch?v=xfyK03MEZ9Q&t=9870s)

Download **CARLA version 0.9.15** specifically from the official release page:

**https://github.com/carla-simulator/carla/releases#release-0.9.15**

We're deliberately staying on 0.9.15 rather than the current 0.9.16 -- it needs meaningfully less GPU/graphics horsepower,
which matters if you're following along without high-end hardware. Extract the release archive and note where you placed 
it; you'll launch the server from that location in the [CARLA Server](#carla-server) section below.

<br>

---
# Tutorials

<br>

## CARLA Client GUI

The CARLA Client GUI is built specifically to record training data and test a trained network's inference -- confirming it 
can repeat the training course by driving the vehicle itself.

*** <i>The CARLA Client GUI can run ONLY if the [CARLA server](#carla-server) itself is already running, since the client 
gets its images from the server.</i>

Launch it (with the server already running, and your Python environment active) from the repository root:
```
python src/e2e_driving_gui.py
```

<br>

## CARLA Server
Start the CARLA server from wherever you extracted the 0.9.15 release:

**Linux:**
```
./CarlaUE4.sh
```

**Windows:**
```
CarlaUE4.exe
```

The server takes a few seconds to open its window.

<br>

If your machine has multiple GPUs, you can pin the server to a specific one:

**Linux:**
```
./CarlaUE4.sh -graphicsadapter=<N>
```

**Windows:**
```
CarlaUE4.exe -graphicsadapter=<N>
```
Where `<N>` is the desired GPU index -- for example, `-graphicsadapter=1` runs the server on the second GPU.

<br>

## Qt Designer
Qt Designer is a stand-alone tool for building Python GUIs, made by 
[Qt Group](https://www.qt.io/download-open-source#consider), which offers both open-source and commercial licenses.

<p align="center"><img src="docs/QtDesignerSample.png" width="850">
<br><b>Figure 1: </b><i>Qt Designer Sample</i></p><br>

`src/sim_ui/ui/carla.ui` should work out of the box, but if you want to modify it:
```
qt6-tools designer src/sim_ui/ui/carla.ui
```
Later versions of Qt Designer automatically regenerate the matching Python module (swapping `.ui` for `_ui.py`) in the 
same folder when you save.

<br>

If for some reason `carla_ui.py` doesn't get regenerated automatically, build it manually:
```
pyuic6 src/sim_ui/ui/carla.ui -o src/sim_ui/ui/carla_ui.py
```

<br>

---
# Training Data & Trained Models

We encourage the user (hopefully reader ;D) to become familiar with the GUI by driving the vehicle through the cityscape. 
Once comfortable with vehicle dynamics/controls, leverage the GUI to record raw data for your own model training.
Samples of raw training recordings and trained checkpoints aren't stored in this repository -- they live on the 
MiniAutonomous shared Google Drive, where the data that was used to train our <i>ViTdev</i> model is stored, along with a 
robust driving checkpoint model ready to use when launching from Spawn Coordinate 4 (more on that in 
[Simulator Spawn Points](#simulator-spawn-points)):

* **Training data** (`.hdf5` recordings from the CARLA Client GUI's recording feature): [Training Data](https://drive.google.com/drive/folders/1XFoXMAQuLFlwnJDsKHQ9kDi5atrzH4-Z?usp=sharing)
* **Trained model checkpoints** (`.pth` files, ready to load in AI mode): [Trained Models](https://drive.google.com/drive/folders/1RP5IA58EYbt7KYPRxVBcIJAxjru5PXzP?usp=sharing)

Please note that if you drop a checkpoint from `Trained_Models` into `src/model_zoo/`, it'll show up in the AI-mode file 
picker. Please see [Running the Tests](#running-the-tests) for how to run a sanity check that the model is nominally 
functional. A full training cycle is documented in `notebooks/train.ipynb`.

<br>

---
# Controls

The GUI supports four ways to drive the vehicle, selectable from the "Vehicle Control" dropdown once connected to the 
CARLA server. All of them, keyboard included, work directly from the GUI window -- no separate window ever needs focus.

<br>

## Keyboard
WASD or the arrow keys for throttle/steer, Space for handbrake, Q to toggle reverse gear. Press **H** in the GUI for the 
full shortcut list (camera views, weather, recording, lights, etc.) -- the same shortcut set from CARLA's own reference 
`manual_control.py`.

<br>

## Steering Wheel
Tested against a Logitech G29. Axis/button mapping lives in `src/sim_ui/vehicle_controller/wheel_config.ini`. If your 
wheel reports different axis indices, that's the file to edit.

<br>

## Joystick
Tested against a Logitech Gamepad F310. Axis/button mapping lives in `src/sim_ui/vehicle_controller/joystick_config.ini`. 
Device selection is automatic and by name, so a wheel and a gamepad can both be connected at once without conflicting. 
Steer, throttle, and analog brake (left trigger) all work.

<br>

## AI (Autonomous)
Loads a trained `.pth` checkpoint and drives using the model's inference. See 
[Training Data & Trained Models](#training-data--trained-models) for where to get a checkpoint. Selecting a model also 
sets the vehicle's spawn point automatically, from the checkpoint's own metadata.

<br>

---
# Running the Tests
`tests/test_model_shapes.py` checks that every model in `model_zoo` (all four CNN variants plus the Vision Transformer) 
produces the correct output tensor shape for a forward pass. `tests/test_custom_layers.py` does the same for the shared 
building blocks those models are made from (`BaseModel`'s convolution-block builders, its `input_image_dim` property). 
Neither needs a CARLA server, a GPU, or training data -- they're a quick way to confirm the model code itself is sound 
after cloning, or after making changes to any of the network definitions. They're also meant as a template: if you add a 
new model or layer to `model_zoo`, these two files show the pattern for testing it.

```
pip install -e .[dev]
pytest tests/
```

<br>

---
# Troubleshooting
Solutions to the most common problems.

<br>

## Cannot Connect to CARLA Server
If the Python GUI client can't connect to the server, it's most likely a previous crash that left the port "locked."

**Linux:**
```
lsof -i :2000
kill -9 <PID>
```

**Windows:**
First find the PID using the port:
```
netstat -ano
```
which lists all ports and their associated PID:
```
(base) PS C:\WINDOWS\system32> netstat -ano

Active Connections

Proto  Local Address          Foreign Address        State           PID
TCP    0.0.0.0:135            0.0.0.0:0              LISTENING       1772
TCP    0.0.0.0:445            0.0.0.0:0              LISTENING       4
TCP    0.0.0.0:902            0.0.0.0:0              LISTENING       10388
TCP    0.0.0.0:912            0.0.0.0:0              LISTENING       10388
TCP    0.0.0.0:2000           0.0.0.0:0              LISTENING       25056
etc ...
```
Find the correct port (`2000` for the default CARLA server address) and note its PID, then:
```
taskkill /PID <#> /f
```
For example: `taskkill /PID 25056 /f`.

<br>

---
# Contributing
Fork it, experiment with it, extend it -- that's exactly the intent of this repository. For questions, ideas, or to show 
off what you built with it, reach out on [Discord](https://discord.gg/Drd7QbfzTE) to share with the community, or reach out
to us authors at [email](mailto:miniautonomous@gmail.com). PRs are accepted here once we have enough time to review, 
(nothing merges to `main` without a review from Jose or Francois), though forking and reaching out is our preferred way 
for people to engage. See [CONTRIBUTING.md](CONTRIBUTING.md) for more.

<br>

---
# Appendix

---

<br>

## Simulator Vehicle Selection
CARLA simulator offers a variety of vehicles. The Mustang was chosen as the default vehicle for this application. Any 
vehicle can be used, as long as training-data recordings and inference testing are performed with the *same* vehicle.
* The default vehicle is selected in `World.restart()`, in `src/sim_ui/world/world.py` -- it looks up 
`vehicle.ford.mustang` by blueprint ID from CARLA's blueprint library.
* The vehicle color is set immediately after, also in `World.restart()`.

<br>

## Simulator Spawn Points
The spawn point indicates where the vehicle appears on the map. The default map, "Town10HD_Opt", has approximately 155 
possible spawn points. By default, only 4 are wired into the GUI: 4, 6, 78, and 104.

Here are samples of other spawn point indices the CARLA simulator supports:

<br>

<p align="center"><img src="docs/spawnPoint000.png" width="550">
<br><i>Spawn Point 000</i></p><br>

<br>

<p align="center"><img src="docs/spawnPoint001.png" width="550">
<br><i>Spawn Point 001</i></p><br>

<br>

<p align="center"><img src="docs/spawnPoint002.png" width="550">
<br><i>Spawn Point 002</i></p><br>

<br>

<p align="center"><img src="docs/spawnPoint003.png" width="550">
<br><i>Spawn Point 003</i></p><br>

<br>

<p align="center"><img src="docs/spawnPoint004.png" width="550">
<br><i>Spawn Point 004</i></p><br>

The remaining spawn points (there are ~155 in total on "Town10HD_Opt") aren't shown here to keep this README readable -- 
their screenshots are still in `docs/` (`spawnPoint005.png` through `spawnPoint154.png`) if you want to browse them 
directly.

