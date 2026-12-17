import json
from datetime import datetime
from pathlib import Path


STATE_TOOL_NAME = 'update_story_state'
STAGES = (
    'ordinary_world', 'call_to_adventure', 'refusal_of_call',
    'meeting_mentor', 'crossing_threshold', 'tests_allies_enemies',
    'approach_inmost_cave', 'ordeal', 'reward', 'road_back',
    'resurrection', 'return_with_elixir',
)

STATE_PARAMETERS = {
    'type': 'object',
    'properties': {
        'summary': {'type': 'string'},
        'current_stage': {'type': 'string', 'enum': list(STAGES)},
        'completed_stages': {
            'type': 'array',
            'items': {'type': 'string', 'enum': list(STAGES)},
        },
        'confirmed_facts': {'type': 'array', 'items': {'type': 'string'}},
        'proposals': {'type': 'array', 'items': {'type': 'string'}},
        'open_questions': {'type': 'array', 'items': {'type': 'string'}},
    },
}


class StoryStateStore:
    def __init__(self, input_path='', output_path=''):
        data = {
            'story': {
                'summary': '',
                'current_stage': None,
                'completed_stages': [],
                'confirmed_facts': [],
                'proposals': [],
                'open_questions': [],
            },
            'timing': {},
        }
        if input_path:
            source = Path(input_path).expanduser().resolve()
            data = json.loads(source.read_text(encoding='utf-8'))
        if not output_path:
            stamp = datetime.now().astimezone().strftime('%Y_%m_%d_%H_%M_%S')
            output_path = Path.home() / '.ros' / 'story' / 'sessions' / f'session_{stamp}.json'
        self.path = Path(output_path).expanduser().resolve()
        self._save(data)

    @property
    def story(self):
        return self.data['story']

    def update(self, args):
        for key in STATE_PARAMETERS['properties']:
            if key in args and args[key] is not None:
                self.story[key] = args[key]
        self._save(self.data)
        return self.data

    def checkpoint_timing(self, snapshot_dict):
        self.data['timing'] = dict(snapshot_dict)
        self._save(self.data)

    def _save(self, data):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        self.data = data
