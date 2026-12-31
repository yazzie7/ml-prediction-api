# ml-prediction-api

[![CI](https://github.com/yazzie7/ml-prediction-api/actions/workflows/ci.yml/badge.svg)](https://github.com/yazzie7/ml-prediction-api/actions/workflows/ci.yml)

Production-style ML service: a scikit-learn model served through a FastAPI REST API, containerized with Docker, with tests and CI.

The model predicts median house values from the
[California Housing dataset](https://scikit-learn.org/stable/datasets/real_world.html#california-housing-dataset)
(8 numeric features per census block group; target in units of $100,000).

## Roadmap

- [x] Project structure and dependencies (src/ layout, pytest)
- [x] Data loading and reproducible train/test split (`ml_api.data`)
- [x] Training pipeline (preprocessing + model) with evaluation metrics (`ml_api.train`)
- [x] Save/load the trained model artifact (`ml_api.model_store`)
- [x] FastAPI app with `/health` and `/predict` endpoints and input validation (`ml_api.api`)
- [x] API tests with FastAPI's TestClient
- [x] Dockerfile and run instructions
- [x] GitHub Actions CI (tests on every push)
- [x] Usage docs and example requests ([`docs/API.md`](docs/API.md), [`examples/`](examples/README.md))

## Run with Docker

```bash
docker build -t ml-prediction-api .
docker run --rm -p 8000:8000 ml-prediction-api
```

The build trains the model inside the image (so it needs internet access to
download the dataset) and the final image contains only the API and the trained
model, not the tests or the training data. Training and serving share one base
layer, so the model is always loaded by the scikit-learn version that saved it.

Check that it is up and make a prediction:

```bash
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"MedInc": 8.3252, "HouseAge": 41, "AveRooms": 6.984, "AveBedrms": 1.024,
       "Population": 322, "AveOccup": 2.556, "Latitude": 37.88, "Longitude": -122.23}'
```

To score many block groups at once, send up to 1000 of them to
`POST /predict/batch` as `{"instances": [...]}`.

Every prediction also comes with `outside_training_range`: the inputs whose
value lies outside anything the model saw in training (for example
`["HouseAge"]` for a 90-year-old block group when the data stops at 52).
The request is still answered, but for those inputs the model can only
extrapolate, so treat the number with more caution.

Every endpoint, field, unit, error response and the limits of the model's
predictions are described in the [API reference](docs/API.md).
More request bodies, including ones the API rejects and why, are in
[`examples/`](examples/README.md). Send one with
`curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d @examples/requests/fresno.json`.

The container runs as a non-root user and has a Docker `HEALTHCHECK` that calls
`/health` (`python -m ml_api.healthcheck`), so `docker ps` shows it as
`unhealthy` if the server is down or the model could not be loaded.

Each request gets one log line on stdout (`docker logs`) with the method,
path, status, duration and a request ID:

```
2026-12-25 19:51:32,834 INFO ml_api.access: POST /predict 200 3.1ms request_id=6f1c0e...
```

The same ID comes back in the `X-Request-ID` response header. Send your own
(letters, digits, `.`, `_` and `-`, up to 128 characters) to have it used
instead, for example to follow one call from a load balancer into these logs.
Anything else is replaced, so clients cannot write arbitrary text into the log.
The `HEALTHCHECK` probe shows up as a `GET /health` line every 30 seconds.

To serve a different model, mount it and point `MODEL_PATH` at it. It must have
been trained with the same scikit-learn version as the image, or `/health`
reports the mismatch. It must also have been trained on the API's eight
input columns, with the same names in the same order; a model trained on
anything else is refused at startup (503 from `/health`) rather than failing
every prediction later:

```bash
docker run --rm -p 8000:8000 -v "$PWD/models:/models:ro" \
  -e MODEL_PATH=/models/model.joblib ml-prediction-api
```

## Development

```bash
pip install -r requirements-dev.txt -c requirements.lock
                                        # runtime + test dependencies
python -m pytest -q
ruff check . && ruff format --check .   # lint and formatting, as CI runs them
PYTHONPATH=src python -m ml_api.train   # train, print metrics, save the model
PYTHONPATH=src uvicorn ml_api.api:app --log-config src/ml_api/log_config.json
                                        # serve it on http://127.0.0.1:8000
```

Interactive API docs are at http://127.0.0.1:8000/docs. The API loads the model
from `models/model.joblib`, or from the path in the `MODEL_PATH` environment
variable. Without a model it still starts, but `/health` and `/predict` return
503 with the reason.

Training prints two kinds of score. The `model CV` line is 5-fold
cross-validation on the training set: the average RMSE and how much it varies
from fold to fold, which shows whether the result depends on a lucky split. The
`baseline` and `model` lines are scores on the held-out test set, which
cross-validation never sees. Use the CV score to compare model changes, and the
test score only as the final estimate.

Training then prints the permutation importance of each input: how much the
test RMSE rises when that column is shuffled, most important first. It shows
which inputs the model leans on, so a ranking that changes sharply between
two training runs, or an input that should matter scoring 0, is worth a look.
The ranking is saved in the metadata and served at `GET /model` (see the
[API reference](docs/API.md#get-model) for how to read it).

Before training, a `data check` line counts the dataset rows that the API
would reject with 422 (for example more bedrooms than rooms, or a location
outside California) and shows the first few with the reason. It runs the
API's own request schema over the data, so the two cannot disagree. Any
rejected row means either the data needs a closer look or an API rule is too
strict for inputs like the ones the model learned from. It is a report, not
a gate: training continues either way.

A model is only saved if its test RMSE is at least 20% below the baseline's
(change the limit with `--min-improvement`). Otherwise training exits with
status 1 and leaves any existing model in place, which also makes the Docker
build fail instead of producing an image with a useless model. The limit is a
floor that catches broken runs, such as mixed-up data, not a sign of a good model.

The model is saved to `models/model.joblib` (change it with `--output`). It is not
committed: retrain to recreate it, and whenever the scikit-learn version changes.
Model files are pickles, so only load ones you trained yourself.

Next to it, training writes `models/model.json`: when the model was trained,
with which package and scikit-learn versions, on how many rows, its test-set
scores and the baseline's, the cross-validation mean and spread, the
feature-importance ranking, the smallest and largest value of each input in
the training rows, and the
SHA-256 of the model file. It is plain JSON, so you can read it without
unpickling anything, and the hash lets
`ml_api.model_store.load_metadata()` refuse metadata that belongs to a
different model file. The running API serves it at `GET /model`, so you
can ask a deployed container which model it is using and how well it scored.

Tests use a small synthetic dataset, so they run offline. The real dataset is
downloaded by scikit-learn the first time `ml_api.data.load_housing_data()` is
called and cached in `~/scikit_learn_data`.

## Dependencies

`requirements.txt` lists the packages the service needs, with the oldest
version of each it is known to work with. `requirements.lock` pins every
package, including the ones those pull in, to one exact version. The Docker
image and CI install with `-c requirements.lock`, so an image built next month
has the same packages as today's and CI tests the versions that ship. Without
the lock, each build would take whatever was newest that day, and a new
pandas or scikit-learn release could change or break the image with no change
to the code.

The lock covers Python 3.11 to 3.13 and every platform at once (uv's
`--universal`), so where a package has dropped an older Python it holds one
pin per version range: Python 3.11 gets an older numpy and scikit-learn than
the image's 3.12. After editing `requirements.txt`, or to take updates,
re-create the lock and run the tests:

```bash
pip install uv
uv pip compile requirements.txt --universal --python-version 3.11 -o requirements.lock
python -m pytest -q
```

`tests/test_requirements.py` fails if a package in `requirements.txt` is
missing from the lock or locked at a version it does not allow, so a
forgotten re-lock shows up in CI rather than in a Docker build. The test tools
in `requirements-dev.txt` are not locked: they do not ship in the image.

## Continuous integration

GitHub Actions (`.github/workflows/ci.yml`) runs the test suite on every push
and pull request, on Python 3.11, 3.12 (the version in the Docker image) and
3.13. Because the tests are offline, CI never downloads the dataset. A newer
push to the same branch cancels the older run, and the workflow token can only
read the repository.

A `docker` job builds the image (downloading the dataset and training the
model, as `docker build` always does), checks that the container runs as user
10001, starts it, and runs `scripts/smoke.py` against it. The tests call the
app in-process, so only this job notices a broken `Dockerfile`: a wrong `CMD`,
a file left out of the image, or a model that cannot be loaded inside the
container. The smoke test waits for `/health` to answer 200, calls `/model`,
checks that an `X-Request-ID` is echoed, sends every file in
`examples/requests` (`invalid_*.json` must get 422) and checks that
`/predict/batch` returns the same values as one-by-one calls. It uses only the
standard library, so you can run it against any running instance:

```bash
python scripts/smoke.py http://127.0.0.1:8000
```

A separate `lint` job runs [ruff](https://docs.astral.sh/ruff/) once:
`ruff check` for likely bugs, unused or undefined names, import order and
outdated syntax (rules configured in `pyproject.toml`), and
`ruff format --check` so the code keeps one layout. Run `ruff format .` to
fix formatting and `ruff check --fix .` for the findings ruff can fix itself.
The ruff version is pinned in `requirements-dev.txt`, because new releases add
rules and CI should not fail on code nobody changed.
