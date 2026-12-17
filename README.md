# Open-Ended Preference Learning System using Social Robotics

## Create the workspace and clone the project

Run these commands in Bash on Ubuntu 24.04. They create a workspace at `~/ros_ws`,
clone the project into `src/preference_learning`, and set up Python in `.venv`.

```bash
sudo apt update
sudo apt install -y git software-properties-common
sudo add-apt-repository -y universe
sudo apt install -y python3-venv

mkdir -p ~/ros_ws/src
cd ~/ros_ws
git clone https://github.com/BriannaStan/preference_learning.git src/preference_learning

/usr/bin/python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

## Simulator

```bash
cd ~/ros_ws/src/preference_learning
source ~/ros_ws/.venv/bin/activate
python -m pip install 'google-genai>=2,<3' openai 'pydantic>=2' scipy 'matplotlib>=3.7'
export PYTHONPATH="$PWD/shared${PYTHONPATH:+:$PYTHONPATH}"
python -m sim.train --help
```

Training requires a separate experiment JSON and credentials for its model provider.
Run `python -m sim.train path/to/config.json` with `.venv` active and `PYTHONPATH` set as above.
You can find predefined configs in configs folder.

## Spoken conversation

Run this section in an Ubuntu 24.04 desktop session with a microphone, speakers and a [Gemini API key](https://aistudio.google.com/apikey). The [virtual buttons](https://github.com/BriannaStan/shutter-buttons) open in a [Qt window](https://doc.qt.io/qt-6/linux-requirements.html).

Install [ROS 2 Jazzy](https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html) and build the workspace

```bash
cd ~/ros_ws
sudo apt install -y curl
base=https://github.com/ros-infrastructure/ros-apt-source/releases
tag=$(basename "$(curl -fsSL -o /dev/null -w '%{url_effective}' "$base/latest")")
curl -fsSL "$base/download/$tag/ros2-apt-source_${tag}.noble_all.deb" -o /tmp/ros2-apt-source.deb
sudo dpkg -i /tmp/ros2-apt-source.deb
sudo apt update
sudo apt install -y ros-jazzy-ros-base ros-jazzy-ros2launch ros-jazzy-py-trees-ros ros-dev-tools \
  build-essential python3-dev libportaudio2 libxcb-cursor0 libxcb-icccm4 libxcb-keysyms1 libxkbcommon-x11-0
source /opt/ros/jazzy/setup.bash
source .venv/bin/activate
git clone https://github.com/BriannaStan/shutter-buttons.git src/shutter-buttons
python -m pip install 'torch>=2.5' --index-url https://download.pytorch.org/whl/cpu
python -m pip install --upgrade -r src/preference_learning/requirements.txt PySide6
python /usr/bin/colcon build --base-paths src --symlink-install \
  --cmake-args -DPython3_EXECUTABLE="$VIRTUAL_ENV/bin/python"
```

In the same terminal, cache the [Pocket TTS](https://pypi.org/project/pocket-tts/3.3.0/) voice once.

```bash
HF_HUB_OFFLINE=0 pocket-tts generate --voice alba --text "Hello" --output-path /tmp/hello.wav
```

### Run with Gemini Live

By default, ROS streams microphone audio to **Gemini Live** and starts **Pocket TTS** locally to speak replies.
Open a new Bash terminal and enter the microphone name shown by `sounddevice` instead of **MIC DEVICE**. Also, fill in you GEMINI_API_KEY in the export.

```bash
cd ~/ros_ws
source /opt/ros/jazzy/setup.bash
source .venv/bin/activate
source install/setup.bash
export GEMINI_API_KEY="your API key"
python -m sounddevice
ros2 launch story conversation.launch.py device:="MIC DEVICE" input_channels:=1 selected_channels:='[0]'
```

### Optional ZED gaze tracking

The default conversation runs without a camera. For a ZED 2i, complete the [spoken conversation setup](#spoken-conversation) first.

#### Install the ZED gaze requirements
To install the optional ZED gaze follow the instructions from https://gitlab.com/interactive-machines/shutter/shutter-zed

Connect the camera and follow [Run with Gemini Live](#run-with-gemini-live). Replace the final launch command with the following to start the camera and conversation together.

```bash
ros2 launch story conversation.launch.py device:="MIC DEVICE" input_channels:=1 selected_channels:='[0]' gaze_tracking:=true
```

[License](LICENSE)
