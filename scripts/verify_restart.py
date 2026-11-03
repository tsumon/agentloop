"""Offline real-HTTP crash/restart regression. Run from the repository root."""
import asyncio, os, subprocess, tempfile, socket, sys
from pathlib import Path
import httpx

async def main():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    base_url = f"http://127.0.0.1:{port}"
    with tempfile.TemporaryDirectory() as directory:
        env = {**os.environ, 'AGENTLOOP_PROVIDER':'mock', 'AGENTLOOP_DATABASE':directory+'/audit.db',
               'AGENTLOOP_WORKSPACE':directory+'/files', 'AGENTLOOP_ALLOW_NETWORK':'0',
               'AGENTLOOP_ALLOW_PYTHON':'0', 'AGENTLOOP_API_TOKEN':'local-smoke-only'}
        process = None
        async def start():
            nonlocal process
            process = subprocess.Popen([sys.executable,'-m','uvicorn','agentloop.server:create_app','--factory','--port',str(port)], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            for _ in range(100):
                try:
                    async with httpx.AsyncClient(trust_env=False) as c:
                        if (await c.get(base_url+'/api/health', headers={'Authorization':'Bearer local-smoke-only'})).status_code == 200:
                            return
                except httpx.ConnectError:
                    await asyncio.sleep(.05)
            raise RuntimeError('server did not start')
        async def stop():
            if process and process.poll() is None:
                process.kill()
                await asyncio.to_thread(process.wait)
        try:
            await start()
            async with httpx.AsyncClient(trust_env=False, base_url=base_url, headers={'Authorization':'Bearer local-smoke-only'}, timeout=10) as client:
                import json
                run_id = None
                async with client.stream('POST','/api/run',json={'task':'Write hello to hello.txt','provider':'mock','approval_mode':'always'}) as response:
                    async for line in response.aiter_lines():
                        if not line.startswith('data: '): continue
                        data=json.loads(line[6:])
                        if 'run_id' in data: run_id=data['run_id']
                        if data.get('data',{}).get('guard') == 'approval_required':
                            call_id=data['data']['call_id']
                            # Abrupt process loss with a pending approval must never write.
                            await stop()
                            break
                assert run_id, 'no pending run observed'
                await start()
                saved=(await client.get('/api/runs/'+run_id)).json()
                assert saved['status']=='interrupted', saved
                assert saved['approvals'][0]['status']=='expired', saved
                assert not (Path(directory)/'files'/'hello.txt').exists()
                assert (await client.post('/api/approve/'+run_id,json={'call_id':call_id,'approved':True})).status_code==404
                print('PASS: real HTTP/SSE, token auth, abrupt restart, expired approval, no write/replay')
        finally:
            await stop()

asyncio.run(main())
