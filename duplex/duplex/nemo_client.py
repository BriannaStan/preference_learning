import asyncio
import json
from dataclasses import dataclass

import websockets


class ASRError(RuntimeError):
    pass


@dataclass(frozen=True)
class Segment:
    channel: int
    text: str
    is_final: bool


class NemoASRClient:

    def __init__(self, url, *, channel, sample_rate, language='en', connect_timeout=10.0):
        self._url = url
        self._channel = channel
        self._sample_rate = sample_rate
        self._language = language
        self._connect_timeout = connect_timeout
        self._ws = None

    @property
    def connected(self):
        return self._ws is not None

    async def connect(self):
        ws = await asyncio.wait_for(
            websockets.connect(self._url, max_size=None), self._connect_timeout
        )
        try:
            async with asyncio.timeout(10.0):
                while True:
                    event = await self._read_event(ws)
                    if event is None:
                        continue
                    if event.get('type') == 'error':
                        payload = event.get('error') or event
                        raise ASRError(str(payload.get('message', 'asr error')))
                    if event.get('type') == 'session.created':
                        break
        except asyncio.TimeoutError:
            raise ASRError('timeout waiting for session.created')

        session = {
            'sample_rate': self._sample_rate,
            'automatic_punctuation': True,
            'language': self._language,
        }
        await ws.send(json.dumps({'type': 'session.update', 'session': session}))
        self._ws = ws

    async def _read_event(self, ws, *, timeout=None):
        raw = await asyncio.wait_for(ws.recv(), timeout)
        return json.loads(raw) if isinstance(raw, str) else None

    async def send_pcm(self, pcm):
        await self._ws.send(pcm)

    async def commit(self):
        await self._ws.send(json.dumps({'type': 'input_audio_buffer.commit'}))

    async def recv(self, *, timeout=None):
        event = await self._read_event(self._ws, timeout=timeout)
        if event is None:
            return None
        event_type = event.get('type', '')
        if event_type == 'error':
            payload = event.get('error') or event
            raise ASRError(str(payload.get('message', 'asr error')))
        if 'input_audio_transcription' not in event_type:
            return None
        is_final = event_type.endswith('.completed')
        if not is_final and not event_type.endswith('.delta'):
            return None
        key = 'transcript' if is_final else 'delta'
        return Segment(
            channel=self._channel,
            text=event.get(key) or '',
            is_final=is_final,
        )

    async def close(self):
        ws, self._ws = self._ws, None
        if ws is not None:
            await ws.close()
