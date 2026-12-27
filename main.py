import json
import os
import numpy as np
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from onnx.reference import ReferenceEvaluator
from fastapi.exceptions import RequestValidationError

app = FastAPI()

MODEL_NAME = os.getenv("MODEL_NAME", "BAAR4-guard")
MODEL_PATH = os.getenv("MODEL_PATH", "models/model.onnx")
MODEL_VERSION = os.getenv("MODEL_VERSION", "1.0.0")

try:
    model = ReferenceEvaluator(MODEL_PATH)
except Exception as e:
    print(f"Ошибка загрузки модели: {e}")
    model = None


@app.get("/v2/health/live")
def health_live():
    return {"live": True}


@app.get("/v2/health/ready")
def health_ready():
    ready = model is not None

    return JSONResponse(
        content={"live": ready, "ready": ready},
        status_code=200 if ready else 503
    )


@app.get("/v2/models/{model_name}/ready")
def model_ready(model_name: str):
    ready = model_name == MODEL_NAME and model is not None

    return JSONResponse(
        content={"name": model_name, "ready": ready},
        status_code=200 if ready else 503
    )

@app.get("/v2")
def server_metadata():
    return {
        "name": "BAAR4-inference-server",
        "version": MODEL_VERSION,
        "model_name": MODEL_NAME,
        "extensions": []
    }

@app.get("/v2/models/{model_name}")
def model_metadata(model_name: str):

    if model_name != MODEL_NAME:
        return JSONResponse(
            status_code=400,
            content={"error": "Model not found"}
        )

    return {
        "name": MODEL_NAME,
        "versions": [MODEL_VERSION],
        "platform": "onnx_onnxv1",
        "inputs": [
            {
                "name": "x_macro",
                "datatype": "FP32",
                "shape": [-1, 60, 4] # -1 - динамическая размерность батча
            },
            {
                "name": "x_micro",
                "datatype": "FP32",
                "shape": [-1, 24, 8] # -1 - динамическая размерность батча
            }
        ],
        "outputs": [
            {
                "name": "class_logits",
                "datatype": "FP32",
                "shape": [-1, 4]
            },
            {
                "name": "threat_logits",
                "datatype": "FP32",
                "shape": [-1]
            },
            {
                "name": "class_probs",
                "datatype": "FP32",
                "shape": [-1, 4]
            },
            {
                "name": "threat_prob",
                "datatype": "FP32",
                "shape": [-1]
            }
        ]
    }

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request, exc):

    return JSONResponse(
        status_code=400,
        content={"error": "Invalid request body"}
    )

def validate_inputs(request):

    expected_shapes = {
        "x_macro": [60, 4],
        "x_micro": [24, 8]
    }

    inputs = {}

    for item in request["inputs"]:

        name = item["name"]
        shape = item["shape"]

        # Проверяем название тензора
        if name not in expected_shapes:
            raise ValueError(f"Unknown input: {name}")

        # Проверяем отсутствие дубликатов
        if name in inputs:
            raise ValueError(f"Duplicate input: {name}")

        # Проверяем тип данных
        if item["datatype"] != "FP32":
            raise ValueError(f"Invalid datatype: {name}")

        # Проверяем размерность
        if (
            not isinstance(shape, list)
            or len(shape) != 3
            or any(type(d) is not int or d <= 0 for d in shape)
            or shape[1:] != expected_shapes[name]
        ):
            raise ValueError(f"Invalid shape: {name}")

        # Преобразуем данные в массив
        array = np.asarray(item["data"])

        if array.dtype.kind not in "iuf":
            raise ValueError(f"Invalid data: {name}")

        array = array.astype(np.float32).reshape(shape)

        # Проверяем отсутствие NaN и Inf
        if not np.isfinite(array).all():
            raise ValueError(f"Non-finite values: {name}")

        inputs[name] = array

    # Проверяем наличие всех обязательных тензоров
    if set(inputs) != set(expected_shapes):
        raise ValueError("Missing required inputs")

    # Проверяем совпадение размеров батчей
    if inputs["x_macro"].shape[0] != inputs["x_micro"].shape[0]:
        raise ValueError("Batch sizes must match")

    return inputs

def validate_outputs(request):

    available_outputs = model.output_names

    if "outputs" not in request:
        return available_outputs

    if not isinstance(request["outputs"], list):
        raise ValueError("Outputs must be a list")

    output_names = []

    for item in request["outputs"]:

        name = item["name"]

        if name not in available_outputs:
            raise ValueError(f"Unknown output: {name}")

        if name in output_names:
            raise ValueError(f"Duplicate output: {name}")

        output_names.append(name)

    return output_names

def load_postgres_features(feature_id):
    import psycopg

    with psycopg.connect(
        host=os.environ["DB_HOST"],
        port=os.getenv("DB_PORT", "5432"),
        dbname=os.environ["DB_NAME"],
        user=os.environ["DB_USER"],
        password=os.environ["DB_PASSWORD"],
        connect_timeout=3,
    ) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT x_macro, x_micro FROM features WHERE feature_id = %s",
                (feature_id,),
            )
            row = cur.fetchone()
    if row is None:
        raise ValueError("Unknown feature_id")
    return row


def load_redis_features(feature_id, host):
    from redis import Redis

    with Redis(
        host=host,
        password=os.environ["DB_PASSWORD"],
        socket_connect_timeout=3,
        socket_timeout=3,
    ) as client:
        value = client.get(feature_id)
    if value is None:
        raise ValueError("Unknown feature_id")
    features = json.loads(value)
    if not isinstance(features, dict) or not all(
        isinstance(features.get(name), list) for name in ("x_macro", "x_micro")
    ):
        raise ValueError("Invalid feature data")
    return features["x_macro"], features["x_micro"]


def load_features(feature_id):
    if not isinstance(feature_id, str) or not feature_id:
        raise ValueError("Invalid feature_id")
    redis_host = os.getenv("REDIS_HOST")
    if redis_host:
        macro, micro = load_redis_features(feature_id, redis_host)
    else:
        macro, micro = load_postgres_features(feature_id)
    return [
        {"name": "x_macro", "shape": [1, 60, 4], "datatype": "FP32", "data": macro},
        {"name": "x_micro", "shape": [1, 24, 8], "datatype": "FP32", "data": micro},
    ]


@app.post("/v2/models/{model_name}/infer")
def infer(model_name: str, request: dict):

    if model_name != MODEL_NAME:
        return JSONResponse(
            status_code=400,
            content={"error": "Model not found"}
        )

    if model is None:
        return JSONResponse(
            status_code=503,
            content={"error": "Model is not ready"}
        )

    try:
        # Подготовка входных данных
        if "feature_id" in request:
            if "inputs" in request:
                raise ValueError("Provide either inputs or feature_id, not both")
            if not (os.getenv("DB_HOST") or os.getenv("REDIS_HOST")):
                return JSONResponse(status_code=503, content={"error": "Feature database is not configured"})
            from psycopg import Error as PostgresError
            from redis.exceptions import RedisError

            try:
                request = {**request, "inputs": load_features(request["feature_id"])}
            except (PostgresError, RedisError):
                return JSONResponse(status_code=503, content={"error": "Feature database is unavailable"})
        inputs = validate_inputs(request)

        # Определяем необходимые выходные тензоры
        # output_names = model.output_names
        output_names = validate_outputs(request)

        if "outputs" in request:
            output_names = [
                item["name"] for item in request["outputs"]
            ]

        # Выполняем инференс
        results = model.run(output_names, inputs)

        # Формируем ответ
        outputs = []

        for name, result in zip(output_names, results):
            outputs.append({
                "name": name,
                "shape": list(result.shape),
                "datatype": "FP32",
                "data": result.flatten().tolist()
            })

        response = {
            "model_name": MODEL_NAME,
            "model_version": MODEL_VERSION,
            "outputs": outputs
        }

        if "id" in request:
            response["id"] = request["id"]

        return JSONResponse(content=response)

    except Exception as e:
        return JSONResponse(
            status_code=400,
            content={"error": str(e)}
        )
