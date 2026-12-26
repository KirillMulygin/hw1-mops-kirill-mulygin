import json
import time
import math
import statistics

from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen


URL = "http://localhost:8000/v2/models/BAAR4-guard/infer"

payload = {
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

body = json.dumps(payload).encode()


def send_request():

    start = time.perf_counter()

    request = Request(
        URL,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    with urlopen(request, timeout=5) as response:
        result = json.load(response)

        if response.status != 200 or len(result["outputs"]) != 4:
            raise ValueError("Invalid response")

    return (time.perf_counter() - start) * 1000


def percentile(values, p):

    values = sorted(values)

    return values[math.ceil(len(values) * p / 100) - 1]


def load_test(clients, duration=20):

    start = time.perf_counter()
    deadline = start + duration

    def worker():

        latencies = []
        errors = 0

        while time.perf_counter() < deadline:

            try:
                latencies.append(send_request())
            except Exception:
                errors += 1

        return latencies, errors

    with ThreadPoolExecutor(max_workers=clients) as executor:
        results = list(executor.map(
            lambda _: worker(),
            range(clients)
        ))

    elapsed = time.perf_counter() - start

    latencies = [
        latency
        for result, _ in results
        for latency in result
    ]

    errors = sum(error for _, error in results)

    success = len(latencies)
    total = success + errors

    return {
        "clients": clients,
        "duration_sec": round(elapsed, 2),
        "requests": total,
        "successful": success,
        "errors": errors,
        "rps": round(success / elapsed, 2),
        "mean_ms": round(statistics.mean(latencies), 2) if success else None,
        "p50_ms": round(percentile(latencies, 50), 2) if success else None,
        "p95_ms": round(percentile(latencies, 95), 2) if success else None,
        "p99_ms": round(percentile(latencies, 99), 2) if success else None,
        "error_rate_pct": round(errors / total * 100, 2) if total else None
    }


if __name__ == "__main__":

    # Прогрев модели
    for _ in range(10):
        send_request()

    for clients in [1, 4, 8, 16, 32]:

        result = load_test(clients)

        print(json.dumps(result), flush=True)