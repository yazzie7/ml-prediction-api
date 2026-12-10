# ml-prediction-api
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
- [ ] Dockerfile and run instructions
- [ ] GitHub Actions CI (tests on every push)
- [ ] Usage docs and example requests

## Development

```bash
pip install -r requirements.txt
python -m pytest -q
PYTHONPATH=src python -m ml_api.train   # train, print metrics, save the model
PYTHONPATH=src uvicorn ml_api.api:app   # serve it on http://127.0.0.1:8000
```

Interactive API docs are at http://127.0.0.1:8000/docs. The API loads the model
from `models/model.joblib`, or from the path in the `MODEL_PATH` environment
variable. Without a model it still starts, but `/health` and `/predict` return
503 with the reason.

The model is saved to `models/model.joblib` (change it with `--output`). It is not
committed: retrain to recreate it, and whenever the scikit-learn version changes.
Model files are pickles, so only load ones you trained yourself.

Tests use a small synthetic dataset, so they run offline. The real dataset is
downloaded by scikit-learn the first time `ml_api.data.load_housing_data()` is
called and cached in `~/scikit_learn_data`.
