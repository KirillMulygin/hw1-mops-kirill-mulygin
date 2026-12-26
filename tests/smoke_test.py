import json
from urllib.request import Request, urlopen

payload = {
    "id": "test-ci",
    "inputs": [
        {
            "name": "x_macro",
            "shape": [1, 60, 4],
            "datatype": "FP32",
            "data": [0.0] * 240
        },
        {
            "name": "x_micro",
            "shape": [1, 24, 8],
            "datatype": "FP32",
            "data": [0.0] * 192
        }
    ]
}

request = Request(
    "http://localhost:8000/v2/models/BAAR4-guard/infer",
    data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json"},
    method="POST"
)

with urlopen(request) as response:
    result = json.load(response)
    assert response.status == 200

assert result["model_name"] == "BAAR4-guard"
assert result["id"] == "test-ci"
assert len(result["outputs"]) == 4

outputs = {
    item["name"]: item
    for item in result["outputs"]
}

assert outputs["class_probs"]["shape"] == [1, 4]
assert outputs["threat_prob"]["shape"] == [1]

assert abs(sum(outputs["class_probs"]["data"]) - 1) < 1e-5

print("Inference test passed")