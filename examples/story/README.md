
# Story conversation pipeline

The default ROS 2 pipeline streams microphone audio to Gemini Live.
Pocket TTS speaks replies locally on the CPU.

```text
capture_node -> /audio/participants -> audio_processing -> /voice_activity/channels
                         |                                       |
                         +----------------> duplex_node <--------+
                                            |          ^
                                            v          |
                                           Gemini Live
                                                 |
                                               /turn
                                                 |
                                            speech_tree
                                                 |
                                              /speech
                                                 |
                                            Pocket TTS
```

## Launch options

Follow the [Ubuntu setup](../../README.md) to build and start the conversation.
Run `ros2 launch story conversation.launch.py --show-args` for all defaults.

| Argument | Purpose |
| --- | --- |
| `pipeline` | Select `live` (default) or `asr_reasoning`. |
| `asr_url` | Set the NeMo endpoint. The default is `ws://127.0.0.1:8083/v1/audio/transcriptions/realtime`. |
| `device`, `input_channels`, `selected_channels`, `sample_rate` | Configure microphone capture. |
| `speaker_labels` | Name the speakers with a JSON list such as `'["Speaker 1","Speaker 2"]'`. |
| `output_device`, `output_sample_rate`, `voice` | Configure speech playback. |
| `time_limit_minutes` | In `asr_reasoning`, set a session limit or use `0` for no limit. |
| `session_state_input`, `session_state_output` | In `asr_reasoning`, load or save story state under `~/.ros/story/sessions/`. |
| `preferences_input`, `preferences_output` | Load or save preferences under `~/.ros/story/preferences/`. |
| `buttons` | Use `virtual` (default) or `hardware`. Hardware requires the micro-ROS agent and a port such as `button_port:=/dev/ttyACM0`. |
| `gaze_tracking` | Set to `true` after [installing shutter-zed](../../README.md#optional-zed-gaze-tracking) to enable RGB capture and gaze tracking. Defaults to `false`. |

## Optional NeMo pipeline

For local speech recognition and Gemini text reasoning, install [NeMo Speech](https://github.com/NVIDIA/NeMo-Speech.cpp#installation) once.

```bash
curl -fsSL https://github.com/NVIDIA/NeMo-Speech.cpp/raw/main/scripts/install.sh | sh -s -- --backend cpu
```

Check that NeMo can use local TCP port 8083 on the ROS machine.

```bash
python3 -c 'import socket; socket.socket().bind(("127.0.0.1", 8083)); print("Port 8083 is available")'
```

Start the server and leave it running.

```bash
~/.local/bin/nemo-speech serve --asr-model nemotron-en --port 8083
```

In a second terminal, follow the [launch steps](../../README.md#run-with-gemini-live) and append
`pipeline:=asr_reasoning` to the `ros2 launch` command. The Live connection message only appears in Live mode.

If port 8083 is busy, check another port such as 8084. Use `--port 8084` for NeMo and also append
`asr_url:=ws://127.0.0.1:8084/v1/audio/transcriptions/realtime` to the launch command.
