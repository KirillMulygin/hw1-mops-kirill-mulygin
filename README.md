# MLOps HSE — HW1 / HW2

HTTP inference для ONNX-модели BAAR4-guard (Open Inference Protocol). В HW2 добавлены Kubernetes, две реплики, общий том модели, проверка состояния, версии образа, HPA и тестовая база признаков.

## Подготовка

В текущем Kubernetes-кластере необходимы права администратора, StorageClass для PVC и Metrics API для HPA. Для локального запуска используется одноузловой Docker Desktop Kubernetes.

```sh
kubectl config current-context
kubectl get nodes
kubectl auth can-i '*' '*' --all-namespaces
kubectl get storageclass
kubectl top nodes
```

Если Metrics API недоступен, установить Metrics Server по инструкции проекта: https://github.com/kubernetes-sigs/metrics-server . Для локального тестового кластера с самоподписанным сертификатом kubelet может потребоваться `--kubelet-insecure-tls` (не для production).

Модель берётся из фиксированной ревизии Hugging Face:

```sh
mkdir -p models
curl -fL --retry 3 https://huggingface.co/aixk/BAAR4-guard/resolve/798c251a48a685ba2f5e61e9142bb5dd4b4b8a37/model.onnx -o models/model.onnx
shasum -a 256 models/model.onnx
```

SHA-256: `d1249cea51ad763638521f03b92f2c920c0bc04901d6773ae85bad2b0ae2eeea`.

Образы `1.0.0` и `2.0.0` отличаются метаданными (build-arg `MODEL_VERSION`). Образы можно собрать локально:

```sh
IMAGE=ghcr.io/kirillmulygin/hw1-mops-kirill-mulygin
for v in 1.0.0 2.0.0; do
  docker build --build-arg MODEL_VERSION="$v" -t "$IMAGE:$v" .
done
```

Убедиться, что оба образа доступны runtime Kubernetes. Если локальный кластер не видит образы, загрузить их в него или опубликовать через workflow `HW2 versioned images`, который собирает образы для amd64 и arm64. Для внешнего кластера образы должны быть доступны из реестра (публичный пакет либо настроенный доступ).

## Развёртывание

```sh
NS=hw2-test
kubectl create namespace "$NS"
kubectl -n "$NS" apply -f k8s/
kubectl -n "$NS" wait --for=condition=complete job/model-download --timeout=300s
kubectl -n "$NS" rollout status deployment/inference --timeout=300s
kubectl -n "$NS" rollout status deployment/feature-db --timeout=300s
kubectl -n "$NS" get pods,svc,pvc,job,hpa
```

Job `model-download` переносит зафиксированный артефакт модели из образа на PVC с атомарным переименованием. Deployment не использует встроенную копию: обе реплики читают `/data/model.onnx` с PVC. Init-контейнер ожидает появления файла. PVC имеет `ReadWriteOnce`: на одном узле он доступен нескольким Pod, у inference том смонтирован read-only. Readiness возвращает 200 только после загрузки ONNX. Liveness отражает состояние процесса.

## Проверка

DNS из отдельного Pod:

```sh
kubectl -n "$NS" run dns-test --rm -i --restart=Never --image=curlimages/curl:8.12.1 -- curl -fsS http://inference:8000/v2/health/ready
```

В отдельном терминале запустить `kubectl -n hw2-test port-forward svc/inference 8000:8000`.

```sh
curl -fsS http://localhost:8000/v2
curl -fsS http://localhost:8000/v2/models/BAAR4-guard
curl -fsS http://localhost:8000/v2/models/BAAR4-guard/infer -H 'Content-Type: application/json' --data-binary @examples/inference_request.json
```

ConfigMap и перезапуск:

```sh
kubectl -n "$NS" patch configmap inference-config --type merge -p '{"data":{"MODEL_NAME":"BAAR4-renamed"}}'
kubectl -n "$NS" rollout restart deployment/inference
kubectl -n "$NS" rollout status deployment/inference
curl -fsS http://localhost:8000/v2/models/BAAR4-renamed
kubectl -n "$NS" apply -f k8s/configmap.yaml
kubectl -n "$NS" rollout restart deployment/inference
kubectl -n "$NS" rollout status deployment/inference
```

После перезапуска при необходимости повторно открыть port-forward. Восстановление Pod и сохранность модели:

```sh
POD=$(kubectl -n "$NS" get pod -l app=inference -o jsonpath='{.items[0].metadata.name}')
kubectl -n "$NS" exec "$POD" -c inference -- sha256sum /data/model.onnx
kubectl -n "$NS" delete pod "$POD"
kubectl -n "$NS" rollout status deployment/inference
kubectl -n "$NS" get pod,job
```

В новом Pod проверить SHA-256 и повторить inference. Job повторно не запускается.

## Дополнительные задания

Обновление и откат (после каждого обновления повторно открыть port-forward):

```sh
kubectl -n "$NS" set image deployment/inference inference="$IMAGE:2.0.0"
kubectl -n "$NS" rollout status deployment/inference
# /v2 должен вернуть version=2.0.0
kubectl -n "$NS" rollout undo deployment/inference
kubectl -n "$NS" rollout status deployment/inference
# /v2 должен вернуть version=1.0.0
```

HPA: CPU requests 100m, порог 50%, 2–3 реплики. Создать нагрузку через ClusterIP из отдельного Pod на несколько минут:

```sh
kubectl -n "$NS" run load --image=ghcr.io/kirillmulygin/hw1-mops-kirill-mulygin:1.0.0 --image-pull-policy=IfNotPresent --restart=Never --command -- python -c 'import json,concurrent.futures,urllib.request; body=json.dumps({"inputs":[{"name":"x_macro","shape":[1,60,4],"datatype":"FP32","data":[0]*240},{"name":"x_micro","shape":[1,24,8],"datatype":"FP32","data":[0]*192}]}).encode(); url="http://inference:8000/v2/models/BAAR4-guard/infer"; exec("def worker():\n while True:\n  try:\n   with urllib.request.urlopen(urllib.request.Request(url,body,{\"Content-Type\":\"application/json\"}),timeout=10) as r: r.read()\n  except Exception: pass"); pool=concurrent.futures.ThreadPoolExecutor(12); list(pool.map(lambda _:worker(),range(12)))'
kubectl -n "$NS" get hpa -w
```

После появления трёх реплик удалить нагрузочный Pod (`kubectl -n "$NS" delete pod load`) и ждать возврата к двум. Окно стабилизации уменьшения масштаба — 60 секунд.

База признаков: `feature_id` вместо `inputs` позволяет получить оба входных тензора из PostgreSQL. Учетные данные берутся из Secret, запрос параметризован. Значения Secret предназначены только для временного тестового namespace. База использует `emptyDir` и при удалении Pod инициализируется заново. Для новых временных credentials их необходимо задать в Secret до старта базы и сервиса.

```sh
curl -fsS http://localhost:8000/v2/models/BAAR4-guard/infer -H 'Content-Type: application/json' --data-binary @examples/feature_request.json
kubectl -n "$NS" exec -i deployment/feature-db -- sh -c 'PGPASSWORD="$POSTGRES_PASSWORD" psql -v ON_ERROR_STOP=1 -U "$POSTGRES_USER" -d "$POSTGRES_DB"' < examples/update_features.sql
curl -fsS http://localhost:8000/v2/models/BAAR4-guard/infer -H 'Content-Type: application/json' --data-binary @examples/feature_request.json
```

Для исходных нулевых признаков локально получена вероятность угрозы около 0.9886, после изменения структуры признаков — около 0.1504; результаты могут незначительно отличаться в зависимости от окружения.

Локальные проверки логики: `python tests/test_hw2.py` при наличии модели и зависимостей. Удаление тестового namespace после окончания проверки: `kubectl delete namespace "$NS"`.
