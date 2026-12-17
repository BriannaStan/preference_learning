import json
from datetime import datetime, timezone
from pathlib import Path


class PreferenceStore:
    def __init__(self, output_path='', input_path=None):
        self.preferences = {}

        if input_path:
            source = Path(input_path).expanduser()
            loaded = json.loads(source.read_text(encoding='utf-8'))
            self.preferences = loaded.get('preferences', {})

        if not output_path:
            stamp = datetime.now().astimezone().strftime('%Y_%m_%d_%H_%M_%S')
            output_path = (Path.home() / '.ros' / 'story' / 'preferences' / f'session_{stamp}.json')

        self.path = Path(output_path).expanduser().resolve()
        self._save()

    def update(self, key, value, reason):
        self.preferences[key.strip()] = {
            'value': value.strip(),
            'reason': reason.strip(),
            'updated_at': datetime.now(timezone.utc).isoformat(),
        }
        self._save()
        return self.preferences

    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = {'preferences': self.preferences}
        self.path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
