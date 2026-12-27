import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class ModelTests(unittest.TestCase):
    def run_code(self, code, **env):
        proc = subprocess.run(
            [sys.executable, '-c', code], cwd=ROOT,
            env={**os.environ, **env}, check=True, capture_output=True, text=True,
        )
        return proc.stdout

    def test_config_metadata_and_inference(self):
        self.run_code('''
import json
import main
assert main.health_live()['live'] is True
assert main.health_ready().status_code == 200
assert main.server_metadata()['version'] == '2.0.0'
assert main.model_metadata('renamed')['name'] == 'renamed'
assert main.model_metadata('renamed')['versions'] == ['2.0.0']
p = json.load(open('examples/inference_request.json'))
a = main.infer('renamed', p)
assert a.status_code == 200
assert json.loads(a.body)['model_name'] == 'renamed'
for item in p['inputs']:
    n = len(item['data'])
    item['data'] = [i / n for i in range(n)]
b = main.infer('renamed', p)
assert b.status_code == 200
assert json.loads(a.body)['outputs'] != json.loads(b.body)['outputs']
''', MODEL_NAME='renamed', MODEL_PATH=str(ROOT / 'models/model.onnx'), MODEL_VERSION='2.0.0')

    def test_model_missing(self):
        self.run_code('''
import main
assert main.health_live()['live'] is True
assert main.health_ready().status_code == 503
assert main.infer(main.MODEL_NAME, {}).status_code == 503
''', MODEL_PATH='/missing-model.onnx')


if __name__ == '__main__':
    unittest.main()
