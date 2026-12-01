from pathlib import Path
import json
r=Path(__file__).resolve().parents[1]
rows=json.loads((r/'evidence/final_evaluation.json').read_text(encoding='utf8'))
assert len(rows)==240 and len({(x['id'],x['condition'],x['budget']) for x in rows})==240
assert all(x['ok'] for x in rows)
assert len(json.loads((r/'evidence/course_cards.json').read_text(encoding='utf8')))==32
print('240 unique request records and 32 cards verified. Request success is not semantic correctness.')
