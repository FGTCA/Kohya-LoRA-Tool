import http.client
import json
import socket
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import Kohya一键工具 as core
from gui.modern_host import ModernUIBridge
from kohya_core import paths


class ExternalMcpTests(unittest.TestCase):
    def test_clean_profile_can_enable_and_call_tools(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(paths, 'data_dir', return_value=directory), \
                patch.object(paths, '_known_data_roots', return_value=[directory]):
            bridge = ModernUIBridge(core)
            mcp = bridge._external_mcp
            self.addCleanup(mcp.close)
            self.assertFalse(bridge.get_mcp_status()['running'])
            self.assertFalse(mcp.path.exists(), 'Opening the bridge must not create a directory at the settings filename')
            # Simulate a clean v0.19.28 profile after opening the MCP controls.
            mcp.path.mkdir()
            with socket.socket() as reservation:
                reservation.bind(('127.0.0.1', 0))
                port = reservation.getsockname()[1]
            started = bridge.configure_mcp(True, False, port)
            self.assertTrue(started['ok'], started.get('error'))
            self.assertTrue(mcp.path.is_file())
            headers = {'Content-Type': 'application/json', 'Accept': 'application/json, text/event-stream'}

            def post(method, request_id=None, params=None):
                request = {'jsonrpc': '2.0', 'method': method, 'params': params or {}}
                if request_id is not None:
                    request['id'] = request_id
                conn = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
                try:
                    conn.request('POST', '/mcp', json.dumps(request), headers)
                    response = conn.getresponse()
                    body = response.read()
                    return response.status, response.getheader('Mcp-Session-Id'), json.loads(body) if body else None
                finally:
                    conn.close()

            params = {'protocolVersion': '2025-11-25', 'capabilities': {},
                      'clientInfo': {'name': 'regression-test', 'version': '1'}}
            self.assertEqual(post('initialize', 1, params)[0], 401)
            headers['Authorization'] = 'Bearer ' + mcp.token
            status, session, init = post('initialize', 2, params)
            self.assertEqual(status, 200)
            self.assertTrue(session)
            self.assertEqual(init['result']['serverInfo']['name'], 'kohya-lora')
            headers.update({'Mcp-Session-Id': session, 'MCP-Protocol-Version': '2025-11-25'})
            self.assertEqual(post('notifications/initialized')[0], 202)
            tool_list = post('tools/list', 3)[2]['result']['tools']
            self.assertIn('list_projects', {tool['name'] for tool in tool_list})
            read = post('tools/call', 4, {'name': 'list_projects'})[2]['result']
            self.assertTrue(read['structuredContent']['ok'], read['structuredContent'])
            self.assertEqual(read['structuredContent']['projects'], [])
            create = {'name': 'create_project', 'arguments': {'project': 'MCP.fixture', 'template': 'SDXL'}}
            blocked = post('tools/call', 5, create)[2]['result']
            self.assertTrue(blocked['isError'])
            self.assertEqual(blocked['structuredContent']['code'], 'READ_ONLY')
            self.assertTrue(bridge.configure_mcp(True, True, port)['ok'])
            allowed = post('tools/call', 6, create)[2]['result']
            self.assertTrue(allowed['structuredContent']['ok'], allowed['structuredContent'])
            self.assertTrue((Path(directory) / 'projects' / 'MCP.fixture.json').is_file())
            project = {'name': 'get_project', 'arguments': {'project': 'MCP.fixture'}}
            saved = post('tools/call', 7, project)[2]['result']['structuredContent']
            self.assertTrue(saved['ok'], saved)
            update = {'name': 'update_project', 'arguments': {'project': 'MCP.fixture',
                      'expected_revision': saved['revision'], 'patch': {'trigger': 'test_subject'}}}
            applied = post('tools/call', 8, update)[2]['result']['structuredContent']
            self.assertTrue(applied['ok'], applied)
            self.assertEqual(core.load_project('MCP.fixture')['trigger'], 'test_subject')
            self.assertEqual(post('tools/call', 9, update)[2]['result']['structuredContent']['code'], 'CONFIG_CHANGED')
            mcp.close()
            reopened = ModernUIBridge(core)._external_mcp
            self.addCleanup(reopened.close)
            reopened.restore()
            self.assertTrue(reopened.status()['running'])
            reopened.close()
