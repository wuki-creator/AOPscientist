"""Verify archived research outputs and editable equations without installing analysis packages."""
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
from xml.etree import ElementTree as ET
import json

ROOT = Path(__file__).resolve().parent
PAPER = ROOT / 'paper'
RUN = ROOT / 'research' / 'AOP' / 'RSI形式验证'
def load(name):
    return json.loads((RUN/name).read_text(encoding='utf8'))

receipt = load('lean-check.json')
assert receipt['passed'] and receipt['source_sha256'] == sha256((RUN/'RiskEvidence.lean').read_bytes()).hexdigest()
checks = [row for row in receipt['messages'] if 'depends on axioms' in row['message'] or 'does not depend on any axioms' in row['message']]
assert len(checks) == 20 and all(row['severity'] > 2 for row in receipt['messages'])
results = load('results.json')
assert results['protocol_sha256'] == sha256((RUN/'复验设计.md').read_bytes()).hexdigest()
for state in results['experiments']:
    assert state['test_mse']['parent'] == state['test_mse']['duplicate']
    assert not state['admission']['promote']
assert load('mechanism-audit.json')['confirmed'] == 0
tex = [line[4:] for line in (PAPER/'manuscript.txt').read_text(encoding='utf8').splitlines() if line.startswith('@eq ')]
equations = ET.parse(PAPER/'equations.xml').getroot()
assert len(tex) == len(equations) == 15
for source, entry in zip(tex, equations):
    assert sha256(source.encode()).hexdigest() == entry.get('sha256')
with ZipFile(PAPER/'AOP_Virtual_Cell.docx') as word:
    assert word.testzip() is None
    xml = ET.fromstring(word.read('word/document.xml'))
    assert len(xml.findall('.//{http://schemas.openxmlformats.org/officeDocument/2006/math}oMath')) == len(tex)
assert (PAPER/'AOP_Virtual_Cell.pdf').read_bytes().startswith(b'%PDF-')
print('Verified 15 editable equations, the Lean receipt for 20 theorems, both evaluation decisions and the mechanism audit.')
