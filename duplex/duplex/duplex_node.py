import rclpy
from rclpy.node import Node
from pathlib import Path
import queue
from std_msgs.msg import Bool, String, UInt8MultiArray
from .task import (
    TOOL_NAME,
    PREFERENCE_TOOL_NAME,
    reasoning_config,
    preferences_system_instruction,
    session_config,
)
from story.state import STATE_TOOL_NAME, StoryStateStore
from story.task import LIVE_SYSTEM_PROMPT
from interfaces.msg import ParticipationAll, Turn, ButtonFeedback
import json
from .preferences import PreferenceStore
from .session_clock import SessionClock
from .session_log import SessionLog

import asyncio
import os
import threading
from .gemini_client import GeminiClient
from .nemo_client import ASRError, NemoASRClient
from .turn_assembler import TurnAssembler

from google.genai import types
import numpy as np
import time


class DuplexNode(Node):

    def __init__(self):
        super().__init__('duplex_node')

        self.declare_parameter('audio_topic', '/audio/participants')
        self.declare_parameter('participation_topic', '/voice_activity/channels')
        self.declare_parameter('sample_rate', 16000)
        self.declare_parameter('channel_count', 2)
        self.declare_parameter('speaker_labels', ['Speaker 1', 'Speaker 2'])
        self.declare_parameter('model', 'gemini-3.8-live')
        self.declare_parameter('api_key_env', 'GEMINI_API_KEY')
        self.declare_parameter('pre_roll_ms', 400)
        self.declare_parameter('preferences_input', '')
        self.declare_parameter('preferences_output', '')
        self.declare_parameter('session_log_output', '')
        self.declare_parameter('session_state_input', '')
        self.declare_parameter('session_state_output', '')
        self.declare_parameter('time_limit_minutes', 0.0)

        self.declare_parameter('pipeline', 'live')
        self.declare_parameter('asr_url',
                               'ws://127.0.0.1:8083/v1/audio/transcriptions/realtime')
        self.declare_parameter('asr_language', 'en')
        self.declare_parameter('asr_flush_timeout_ms', 400)
        self.declare_parameter('echo_tail_ms', 200)
        self.declare_parameter('reasoning_model', 'gemini-3.8-flash')
        self.declare_parameter('reasoning_timeout_s', 45.0)
        self.declare_parameter('history_limit', 12)

        self.sample_rate = self.get_parameter('sample_rate').value
        self.channel_count = self.get_parameter('channel_count').value
        self.speaker_labels = list(self.get_parameter('speaker_labels').value)
        self.pipeline = self.get_parameter('pipeline').value

        self.feedback_queue = queue.SimpleQueue()

        self.model = self.get_parameter('model').value
        api_key_env = self.get_parameter('api_key_env').value
        self.api_key = os.getenv(api_key_env)
        self.pre_roll_ms = self.get_parameter('pre_roll_ms').value

        self._input_lock = threading.RLock()
        self.preference_store = PreferenceStore(
            output_path=self.get_parameter('preferences_output').value,
            input_path=self.get_parameter('preferences_input').value,
        )
        self.session_log = None
        if self.pipeline == 'live':
            self.unresolved_hypotheses = []

            journal_output = self.get_parameter('session_log_output').value
            if journal_output:
                log_path = Path(journal_output).expanduser().resolve()
            else:
                log_dir = Path.home() / '.ros' / 'story' / 'session_logs'
                log_path = log_dir / f'{self.preference_store.path.stem}.events.jsonl'

            self.session_log = SessionLog(log_path)
            self.get_logger().info(f'Session log events: {log_path}')

        self.get_logger().info(f'preferences: {self.preference_store.path}')

        self.tts_speaking_subscription = self.create_subscription(
            Bool, '/tts_speaking', self.tts_speaking_callback, 10
        )

        self.gemini_client = (
            GeminiClient(self.api_key, self.get_parameter('reasoning_model').value)
            if self.api_key else None
        )
        self.reasoning_timeout = self.get_parameter('reasoning_timeout_s').value
        self.history_limit = self.get_parameter('history_limit').value
        self.session_state = None
        self.session_clock = None
        if self.pipeline == 'asr_reasoning':
            self.session_state = StoryStateStore(
                input_path=self.get_parameter('session_state_input').value,
                output_path=self.get_parameter('session_state_output').value,
            )
            self.get_logger().info(f'session state: {self.session_state.path}')
            restored = self.session_state.data.get('timing')
            self.session_clock = SessionClock(
                time_limit_minutes=self.get_parameter('time_limit_minutes').value,
                restored=restored or None,
            )
        self._published = False
        self._suppressed = False
        self.live_queue = queue.SimpleQueue()
        self.control_queue = queue.SimpleQueue()
        self.active_channels = set()
        self.voice_active = False
        self._speech_paused = False
        self._tts_speaking = False
        self._tts_stopped_at = 0.0

        self.audio_subscription = self.create_subscription(
            UInt8MultiArray,
            self.get_parameter('audio_topic').value,
            self.audio_callback,
            10
        )
        self.participation_subscription = self.create_subscription(
            ParticipationAll,
            self.get_parameter('participation_topic').value,
            self.participation_callback,
            10
        )
        self.button_feedback_subscription = self.create_subscription(
            ButtonFeedback,
            "/button_feedback",
            self.button_feedback_callback,
            10,
        )
        self.gaze_subscription = self.create_subscription(
            String,
            "/gaze",
            self.gaze_callback,
            10,
        )

        self.turn_pub = self.create_publisher(Turn, '/turn', 10)
        self.voice_active_pub = self.create_publisher(Bool, '/voice_active', 10)

        if self.pipeline == 'asr_reasoning':
            self.asr_flush_timeout = (
                self.get_parameter('asr_flush_timeout_ms').value / 1000.0
            )
            self.asr_clients = [
                NemoASRClient(
                    self.get_parameter('asr_url').value,
                    channel=channel,
                    sample_rate=self.sample_rate,
                    language=self.get_parameter('asr_language').value,
                )
                for channel in range(self.channel_count)
            ]
            self.assembler = TurnAssembler(
                speaker_labels=self.speaker_labels,
                echo_tail=self.get_parameter('echo_tail_ms').value / 1000.0,
            )
            self.asr_audio_queue = queue.Queue(maxsize=20)
            self.reasoning_queue = queue.SimpleQueue()
            self._context_revision = 0
            self._history = []

        self._gemini_stop = threading.Event()
        worker = (
            self._pipeline_worker
            if self.pipeline == 'asr_reasoning' else self._gemini_worker
        )
        self._gemini_thread = threading.Thread(
            target=worker,
            name=self.pipeline,
            daemon=True,
        )
        self._gemini_thread.start()

    def _reset_reply(self):
        self._published = False
        self._suppressed = False

    def _log_session_event(self, event_type, *, timestamp=None, **data):
        if self.session_log is None or self._gemini_stop.is_set():
            return None

        if timestamp is None:
            timestamp = self.get_clock().now().nanoseconds / 1e9

        with self._input_lock:
            return self.session_log.append(event_type, timestamp=timestamp, **data)

    def button_feedback_callback(self, msg):
        feedback = "Positive" if msg.positive else "Negative"
        feedback = f"[{feedback} feedback button pressed]"

        with self._input_lock:
            now = time.monotonic()
            if self.pipeline == 'asr_reasoning':
                self._context_revision += 1
            stamp = msg.header.stamp
            feedback_event_id = self._log_session_event(
                'feedback',
                timestamp=stamp.sec + stamp.nanosec / 1e9,
                button_id=msg.button_id,
                positive=msg.positive,
            )

            if not msg.positive:
                self._speech_paused = True
                self._suppressed = True

                turn = Turn()
                turn.header.stamp = self.get_clock().now().to_msg()
                turn.cancel_speech = True
                self.turn_pub.publish(turn)

            if self.pipeline == 'live':
                self.feedback_queue.put(feedback_event_id)
            else:
                self.control_queue.put(('feedback', now, feedback))

        self.get_logger().info(f"feedback: {feedback} (button {msg.button_id})")

    def gaze_callback(self, msg):
        event = msg.data.strip()
        if not event:
            return
        if self.pipeline == 'live':
            with self._input_lock:
                self.live_queue.put(('gaze', time.monotonic(), event))
        else:
            self._append_history('Gaze', event)

    def audio_callback(self, msg):
        pcm = bytes(msg.data)
        if not pcm:
            return

        if self.pipeline == 'asr_reasoning':
            with self._input_lock:
                if self.asr_audio_queue.full():
                    try:
                        self.asr_audio_queue.get_nowait()
                    except queue.Empty:
                        pass
                try:
                    self.asr_audio_queue.put_nowait(pcm)
                except queue.Full:
                    pass
            return

        mono_pcm = (
            np.frombuffer(pcm, dtype='int16')
            .reshape(-1, self.channel_count)
            .mean(axis=1)
            .astype('int16')
            .tobytes()
        )
        with self._input_lock:
            now = time.monotonic()
            if (self._tts_speaking or now - self._tts_stopped_at < 0.3) and not self.voice_active:
                return
            self.live_queue.put(('audio', now, mono_pcm))

    def participation_callback(self, msg):
        active = {
            channel.id for channel in msg.data
            if channel.is_active and 0 <= channel.id < self.channel_count
        }

        with self._input_lock:
            now = time.monotonic()

            self.voice_active = bool(active)
            self.voice_active_pub.publish(Bool(data=self.voice_active))
            if active and not self.active_channels:
                self._speech_paused = False
            if active == self.active_channels:
                return
            self.active_channels = active
            channels = tuple(sorted(active))
            if self.pipeline == 'live':
                self.live_queue.put(('activity', now, channels))
            else:
                self.control_queue.put(('activity', now, channels))

        labels = [self.speaker_labels[i] for i in sorted(active)]
        self.get_logger().info(f'active mics: {labels}')

    def tts_speaking_callback(self, msg):
        now = time.monotonic()
        with self._input_lock:
            self._tts_speaking = msg.data
            if not msg.data:
                self._tts_stopped_at = now
            if self.pipeline == 'live':
                return
            if msg.data:
                self.assembler.on_tts_start()
            else:
                self.assembler.on_tts_stop(now)

    def _pipeline_worker(self):
        try:
            asyncio.run(self._run_pipeline())
        except Exception as exc:
            if not self._gemini_stop.is_set():
                self.get_logger().error(f'pipeline error: {exc}')

    async def _run_pipeline(self):
        tasks = [
            asyncio.create_task(self._pump_audio()),
            asyncio.create_task(self._turn_control()),
            asyncio.create_task(self._reasoning_worker()),
        ]
        for channel in range(self.channel_count):
            tasks.append(asyncio.create_task(self._asr_channel(channel)))
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            for client in self.asr_clients:
                await client.close()
            if self.gemini_client is not None:
                await self.gemini_client.close()

    async def _pump_audio(self):
        while not self._gemini_stop.is_set():
            try:
                pcm = self.asr_audio_queue.get_nowait()
            except queue.Empty:
                await asyncio.sleep(0.01)
                continue
            samples = np.frombuffer(pcm, dtype='int16').reshape(-1, self.channel_count)
            for channel, client in enumerate(self.asr_clients):
                if client.connected:
                    frame = np.ascontiguousarray(samples[:, channel]).tobytes()
                    try:
                        await client.send_pcm(frame)
                    except (ASRError, OSError):
                        pass

    async def _asr_channel(self, channel):
        client = self.asr_clients[channel]
        backoff = 0.5
        while not self._gemini_stop.is_set():
            try:
                await client.connect()
                self.get_logger().info(f'asr ch{channel} connected')
                backoff = 0.5
                while not self._gemini_stop.is_set():
                    try:
                        segment = await client.recv(timeout=1.0)
                    except asyncio.TimeoutError:
                        continue
                    if segment is not None:
                        self._handle_segment(segment)
            except Exception as exc:
                if self._gemini_stop.is_set():
                    break
                self.get_logger().warning(f'asr ch{channel} disconnected: {exc}')
                await asyncio.sleep(backoff)
                backoff = min(5.0, backoff * 2)
            finally:
                await client.close()

    def _handle_segment(self, segment):
        if not segment.text and not segment.is_final:
            return
        if segment.is_final:
            self.get_logger().info(f'asr final ch{segment.channel}: {segment.text!r}')
        else:
            self.get_logger().debug(f'asr partial ch{segment.channel}: {segment.text!r}')
        with self._input_lock:
            self.assembler.on_segment(segment, time.monotonic())
            if segment.text.strip():
                self._context_revision += 1

    async def _turn_control(self):
        while not self._gemini_stop.is_set():
            try:
                kind, _, payload = self.control_queue.get_nowait()
            except queue.Empty:
                await asyncio.sleep(0.01)
                continue

            if kind == 'activity':
                channels = payload
                with self._input_lock:
                    if channels:
                        self.session_clock.start()
                    active = () if channels else self.assembler.active()
                    self.assembler.on_activity(channels)
                    was_open = self.assembler.has_open_turn()
                if not channels and was_open:
                    await self._close_current_turn(active)
            else:
                await self._close_current_turn(None)
                with self._input_lock:
                    self._context_revision += 1
                    request = {
                        'kind': 'feedback',
                        'items': [payload],
                        'revision': self._context_revision,
                    }
                self.reasoning_queue.put(request)

    async def _close_current_turn(self, active_channels):
        with self._input_lock:
            if active_channels is None:
                active_channels = self.assembler.active()
            has_pending = bool(self.assembler.pending_channels())
        for channel in active_channels:
            client = self.asr_clients[channel]
            if client.connected:
                try:
                    await client.commit()
                except (ASRError, OSError):
                    pass
        if has_pending:
            await asyncio.sleep(self.asr_flush_timeout)
        with self._input_lock:
            closed = self.assembler.close_turn()
            revision = self._context_revision
        if closed is not None:
            labels, text = closed
            self.reasoning_queue.put(
                {'kind': 'turn', 'labels': labels, 'text': text, 'revision': revision}
            )

    async def _reasoning_worker(self):
        while not self._gemini_stop.is_set():
            try:
                request = self.reasoning_queue.get_nowait()
            except queue.Empty:
                await asyncio.sleep(0.02)
                continue
            try:
                await self._handle_reasoning_request(request)
            except Exception as exc:
                self.get_logger().error(f'reasoning error: {exc}')

    async def _handle_reasoning_request(self, request):
        revision = request['revision']
        self._checkpoint_session_timing()
        config = reasoning_config(
            self.preference_store.preferences, state_enabled=self.session_state is not None,
        )
        contents = self._build_contents(request)
        self.get_logger().info(f'reasoning request:\n{contents}')
        if request['kind'] == 'turn':
            for line in request['text'].splitlines():
                self._append_history('Participants', line)
        else:
            for item in request['items']:
                self._append_history('Feedback', item)

        if self.gemini_client is None:
            return

        try:
            calls = await self.gemini_client.decide(
                config, contents,
                timeout=self.reasoning_timeout,
            )
        except Exception as exc:
            self.get_logger().warning(f'reasoning skipped: {exc}')
            return

        self.get_logger().info(f'reasoning response: calls={calls}')

        for call in calls or []:
            with self._input_lock:
                if revision != self._context_revision:
                    self.get_logger().info(f'pipeline {call.name}: discarded_stale')
                    continue
                args = call.args or {}
                if call.name == TOOL_NAME:
                    speech = args.get('speech', '').strip()
                    if not speech:
                        self.get_logger().info(f'pipeline {call.name}: silent')
                    elif self.voice_active or self._speech_paused:
                        self.get_logger().info(f'pipeline {call.name}: speech_dropped_suppressed')
                    else:
                        self._publish_speech(speech)
                        self._append_history('Robot', speech)
                        self.get_logger().info(f'pipeline {call.name}: spoken')
                elif call.name == PREFERENCE_TOOL_NAME:
                    self.preference_store.update(
                        args['key'], args['value'], args['reason']
                    )
                    self.get_logger().info(f"saved preference: {args['key']}")
                elif self.session_state is not None and call.name == STATE_TOOL_NAME:
                    self.session_state.update(args)
                    self.get_logger().info(f'pipeline {call.name}: state_applied')

    def _append_history(self, role, text):
        with self._input_lock:
            self._history.append((role, text))
            if len(self._history) > self.history_limit:
                del self._history[:-self.history_limit]

    def _checkpoint_session_timing(self):
        if self.session_state is not None and self.session_clock is not None:
            self.session_state.checkpoint_timing(self.session_clock.snapshot())

    def _build_contents(self, request):
        blocks = []
        if self.session_clock is not None:
            blocks.append('Session timing (seconds; null limit means no deadline):\n'
                          + json.dumps(self.session_clock.snapshot()))
        if self.session_state is not None:
            blocks.append('Current task state:\n'
                          + json.dumps(self.session_state.story, ensure_ascii=False))
        if request['kind'] == 'turn':
            blocks.append('[Active microphone channels: ' + ', '.join(request['labels']) + ']')
            blocks.append(request['text'])
        if request.get('items'):
            blocks.append('[Feedback events: ' + ' | '.join(request['items']) + ']')
        with self._input_lock:
            history = list(self._history)
        if history:
            blocks.append('Recent conversation:')
            blocks.extend(f'{role}: {text}' for role, text in history)
        return '\n'.join(blocks)

    def _gemini_worker(self):
        asyncio.run(self._hold_gemini_session())

    async def _hold_gemini_session(self):
        if self.gemini_client is None:
            self.get_logger().error('Gemini API key is missing')
            return
        backoff = 1.0
        try:
            while not self._gemini_stop.is_set():
                try:
                    async with self.gemini_client.connect_live(
                        self.model, session_config(self.preference_store.preferences)
                    ) as session:
                        if self._gemini_stop.is_set():
                            return
                        backoff = 1.0
                        self.get_logger().info(f'connected to gemini live: {self.model}')
                        self._log_session_event('session_start')

                        tasks = (
                            asyncio.create_task(self._receive_gemini(session)),
                            asyncio.create_task(self._send_audio(session)),
                            asyncio.create_task(self._process_live_feedback_queue(session)),
                        )
                        try:
                            done, _ = await asyncio.wait(
                                tasks, return_when=asyncio.FIRST_COMPLETED
                            )
                            for task in done:
                                task.result()
                        finally:
                            for task in tasks:
                                task.cancel()
                            await asyncio.gather(*tasks, return_exceptions=True)
                except Exception as exc:
                    if self._gemini_stop.is_set():
                        break
                    self.get_logger().warning(f'gemini live disconnected: {exc}')
                    await asyncio.sleep(backoff)
                    backoff = min(10.0, backoff * 2)
        finally:
            await self.gemini_client.close()

    def destroy_node(self):
        self._gemini_stop.set()
        self._gemini_thread.join(timeout=15.0)
        if self.pipeline == 'asr_reasoning':
            self._checkpoint_session_timing()
        return super().destroy_node()

    async def _receive_gemini(self, session):
        native_parts = []
        while not self._gemini_stop.is_set():
            async for message in session.receive():
                content = message.server_content
                if content is not None and content.input_transcription is not None:
                    transcript = content.input_transcription
                    if transcript.text:
                        self.get_logger().info(f'transcript: {transcript.text!r}')
                    if transcript.text or transcript.finished:
                        self._log_session_event(
                            'transcript',
                            text=transcript.text or '',
                            finished=transcript.finished,
                        )

                if message.tool_call_cancellation is not None or (
                    content is not None and content.interrupted
                ):
                    native_parts.clear()
                    with self._input_lock:
                        self._suppressed = True

                if message.tool_call is not None:
                    native_parts.clear()
                    await self._handle_tool_call(session, message.tool_call)

                if content is not None and content.output_transcription is not None:
                    out_text = content.output_transcription.text
                    if out_text:
                        native_parts.append(out_text)

                if content is not None and content.turn_complete:
                    fallback_speech = ''.join(native_parts).strip()
                    native_parts.clear()
                    with self._input_lock:
                        if (
                            fallback_speech
                            and not self._published
                            and not self._suppressed
                            and not self.voice_active
                            and not self._speech_paused
                        ):
                            self._published = True
                            self.get_logger().info(
                                f'decision (native fallback): action=SPEAK speech={fallback_speech!r}'
                            )
                            self._log_session_event(
                                'decision',
                                action='SPEAK',
                                speech=fallback_speech,
                                call_id='native',
                            )
                            self._publish_speech(fallback_speech)
                        self._reset_reply()
                        if self._speech_paused:
                            self._suppressed = True

    async def _process_live_feedback_queue(self, session):
        while not self._gemini_stop.is_set():
            try:
                event_id = self.feedback_queue.get_nowait()
            except queue.Empty:
                await asyncio.sleep(0.05)
                continue

            self.get_logger().info(f'Inferring preferences for feedback event {event_id}')
            try:
                events = self.session_log.events(through=event_id)
                scored = await self.gemini_client.infer_preferences(
                    events,
                    self.preference_store.preferences,
                    self.unresolved_hypotheses,
                    timeout=self.reasoning_timeout,
                )
            except Exception as exc:
                self.get_logger().error(f'Feedback event {event_id}: {exc}')
                continue

            proposed = [
                {k: c[k] for k in ('key', 'value', 'reason')}
                for c in scored
            ]
            if not proposed:
                self.get_logger().info(f'Feedback event {event_id}: no new preference inferred (already covered or inconclusive)')
                continue

            self.unresolved_hypotheses = list(proposed)
            best_idx = max(range(len(scored)), key=lambda i: scored[i]['score'])
            winner = self.unresolved_hypotheses.pop(best_idx)
            self.preference_store.update(
                winner['key'], winner['value'], winner['reason']
            )
            self.get_logger().info(f"saved preference: {json.dumps(winner, ensure_ascii=False)}")

            instruction = preferences_system_instruction(
                LIVE_SYSTEM_PROMPT, self.preference_store.preferences
            )
            try:
                await session.send_context_update(system_instruction=instruction)
            except Exception as exc:
                self.get_logger().error(
                    f'Preference saved for event {event_id}, but Live update failed: {exc}'
                )

    async def _handle_tool_call(self, session, tool_call):
        responses = []

        for call in tool_call.function_calls or []:
            if self._gemini_stop.is_set():
                return

            args = call.args or {}
            action = args.get('action')
            speech = args.get('speech', '').strip()
            with self._input_lock:
                if self.voice_active or self._speech_paused:
                    self._suppressed = True

                if not self._published and not self._suppressed:
                    self._published = True
                    self.get_logger().info(f'decision: action={action} speech={speech!r}')
                    self._log_session_event(
                        'decision',
                        action=action,
                        speech=speech if action == 'SPEAK' else '',
                        call_id=call.id,
                    )

                    if action == 'SPEAK' and speech:
                        self._publish_speech(speech)

            responses.append(types.FunctionResponse(
                id=call.id,
                name=call.name,
                response={'result': 'ok'},
                scheduling=types.FunctionResponseScheduling.SILENT,
            ))

        if responses:
            await session.send_tool_response(function_responses=responses)

    def _publish_speech(self, speech):
        turn = Turn()
        turn.header.stamp = self.get_clock().now().to_msg()
        turn.speech = speech
        self.turn_pub.publish(turn)

    async def _send_audio(self, session):
        with self._input_lock:
            self.live_queue = queue.SimpleQueue()
            self.live_queue.put(
                ('activity', time.monotonic(), tuple(sorted(self.active_channels)))
            )

        active = ()
        pre_roll = bytearray()
        limit = self.sample_rate * self.pre_roll_ms // 1000 * 2
        last_audio_time = None

        while True:
            try:
                kind, stamp, payload = self.live_queue.get_nowait()
            except queue.Empty:
                await asyncio.sleep(0.01)
                continue

            if last_audio_time is not None and stamp - last_audio_time > 0.5:
                pre_roll.clear()

            if kind == 'audio':
                last_audio_time = stamp
                if active:
                    await session.send_realtime_input(
                        audio=types.Blob(data=payload, mime_type=f'audio/pcm;rate={self.sample_rate}')
                    )
                else:
                    pre_roll.extend(payload)
                    if len(pre_roll) > limit:
                        del pre_roll[:-limit]
                continue

            if kind == 'gaze':
                await session.send_realtime_input(text=payload)
                continue

            channels = payload
            if channels == active:
                continue
            if channels:
                if not active:
                    await session.send_realtime_input(
                        activity_start=types.ActivityStart()
                    )
                labels = [self.speaker_labels[index] for index in channels]
                await session.send_realtime_input(
                    text=f'[Active microphone channels: {", ".join(labels)}]'
                )
                if not active and pre_roll:
                    await session.send_realtime_input(
                        audio=types.Blob(data=bytes(pre_roll), mime_type=f'audio/pcm;rate={self.sample_rate}')
                    )
                    pre_roll.clear()
            elif active:
                with self._input_lock:
                    if not self._speech_paused:
                        self._reset_reply()

                await session.send_realtime_input(
                    activity_end=types.ActivityEnd()
                )
            active = channels


def main(args=None):
    rclpy.init(args=args)
    duplex = DuplexNode()
    try:
        rclpy.spin(duplex)
    except KeyboardInterrupt:
        pass
    finally:
        duplex.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
