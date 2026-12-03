"""Type-check the standalone mathematical file on the public Lean playground."""
import asyncio
import hashlib
import json
from pathlib import Path

from websockets.asyncio.client import connect

ROOT = Path(__file__).resolve().parent
URI = 'file:///RiskEvidence.lean'

async def verify():
    raw = (ROOT/'RiskEvidence.lean').read_bytes()
    source = raw.decode('utf-8') + '\n#eval Lean.versionString\n#check True.intro\n'
    host = 'live.lean-lang.org'
    async with connect(f'wss://{host}/websocket/MathlibDemo', origin=f'https://{host}',
                       proxy=None, open_timeout=30, max_size=2**24, close_timeout=1,
                       user_agent_header='Mozilla/5.0') as ws:
        async def send(method, params, req=None):
            msg = dict(jsonrpc='2.0', method=method, params=params)
            if req is not None:
                msg['id'] = req
            await ws.send(json.dumps(msg))
        await send('initialize', dict(processId=None, rootUri='file:///', capabilities={}), 1)
        async with asyncio.timeout(150):
            async for raw_msg in ws:
                msg = json.loads(raw_msg)
                if msg.get('id') == 1 and 'result' in msg:
                    break
            await send('initialized', {})
            await send('textDocument/didOpen', dict(textDocument=dict(uri=URI, languageId='lean4', version=1, text=source)))
            async for raw_msg in ws:
                msg = json.loads(raw_msg)
                if 'id' in msg and 'method' in msg:
                    await ws.send(json.dumps(dict(jsonrpc='2.0', id=msg['id'], result=None)))
                if msg.get('method') != 'textDocument/publishDiagnostics':
                    continue
                records = msg['params']['diagnostics']
                if not any('True.intro : True' in x['message'] for x in records):
                    continue
                passed = all(x['severity']>2 for x in records)
                report = dict(source_sha256=hashlib.sha256(raw).hexdigest(), passed=passed,
                              service=host, messages=[{'line':x['range']['start']['line']+1,
                              'severity':x['severity'],'message':x['message']} for x in records])
                (ROOT/'lean-check.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
                for x in report['messages']:
                    print(x['line'], x['message'])
                return passed
            raise RuntimeError('Server closed before the end-of-file marker')
if __name__ == '__main__':
    raise SystemExit(0 if asyncio.run(verify()) else 1)
