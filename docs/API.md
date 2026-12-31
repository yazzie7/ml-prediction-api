# API reference

The service has four endpoints: `GET /health` to check that it can make
predictions, `GET /model` to see which model is serving and how well it
scored, `POST /predict` to get one prediction, and `POST /predict/batch` to
get many in one request. All speak JSON. While the server
runs, FastAPI also serves an interactive version of this reference at
`/docs` (Swagger UI), `/redoc`, and the raw OpenAPI schema at `/openapi.json`.

All examples assume the API is running on `http://127.0.0.1:8000` (see the
main [README](../README.md) for Docker and local setup).

Every response, errors included, has an `X-Request-ID` header. Quote it when
reporting a problem: the server logs one line per request with that ID. To use
your own ID, send it in the same header; it is kept if it is 1 to 128
letters, digits, `.`, `_` or `-`, and replaced with a new one otherwise. An
unexpected server error answers `500` with `{"detail": "Internal Server Error"}`
and the header, and the server logs the traceback under the same ID.

## `GET /health`

Reports whether a model is loaded. Use it for load-balancer and container
health checks; the Docker image already calls it from its `HEALTHCHECK`.

```bash
curl -i http://127.0.0.1:8000/health
```

| Status | Body | Meaning |
| --- | --- | --- |
| 200 | `{"status": "ok", "detail": null}` | A model is loaded; `/predict` will work. |
| 503 | `{"status": "unavailable", "detail": "<reason>"}` | No usable model. `detail` says why, for example `No model at models/model.joblib. Train one with: python -m ml_api.train`, a scikit-learn version mismatch, or a model trained on other input columns than the API sends. |

The server starts even without a model, so the 503 makes the problem visible
from outside instead of only in the logs. Fix it by training a model or
pointing `MODEL_PATH` at one, then restarting the server: the model is loaded
once, at startup.

## `GET /model`

Describes the model being served, from the `model.json` file that training
writes next to the model: when it was trained, with which versions, on how
many rows, how it scored on the held-out test set next to a
predict-the-mean baseline, how much its error varied in cross-validation,
and which inputs it relies on most.

```bash
curl http://127.0.0.1:8000/model
```

**200 OK**:

```json
{
  "trained_at": "2026-12-17T18:49:00+00:00",
  "package_version": "0.1.0",
  "sklearn_version": "1.9.1",
  "feature_columns": ["MedInc", "HouseAge", "AveRooms", "AveBedrms",
                      "Population", "AveOccup", "Latitude", "Longitude"],
  "n_train_rows": 16512,
  "n_test_rows": 4128,
  "metrics": {"mae": 0.31, "rmse": 0.47, "r2": 0.83},
  "baseline_metrics": {"mae": 0.91, "rmse": 1.14, "r2": 0.0},
  "model_sha256": "<64 hex characters>",
  "cross_validation": {"rmse_mean": 0.47, "rmse_std": 0.01, "n_folds": 5},
  "feature_importance": [
    {"feature": "Latitude", "rmse_increase": 0.62},
    {"feature": "Longitude", "rmse_increase": 0.55},
    {"feature": "MedInc", "rmse_increase": 0.31},
    {"feature": "AveOccup", "rmse_increase": 0.12},
    {"feature": "AveRooms", "rmse_increase": 0.04},
    {"feature": "HouseAge", "rmse_increase": 0.03},
    {"feature": "AveBedrms", "rmse_increase": 0.01},
    {"feature": "Population", "rmse_increase": 0.0}
  ],
  "feature_ranges": {
    "MedInc": {"min": 0.4999, "max": 15.0001},
    "HouseAge": {"min": 1.0, "max": 52.0},
    "AveRooms": {"min": 0.846, "max": 141.909},
    "AveBedrms": {"min": 0.333, "max": 34.067},
    "Population": {"min": 3.0, "max": 35682.0},
    "AveOccup": {"min": 0.692, "max": 1243.333},
    "Latitude": {"min": 32.54, "max": 41.95},
    "Longitude": {"min": -124.35, "max": -114.31}
  }
}
```

(The scores and ranges above are illustrative; the real ones come from your training run.)
MAE and RMSE are in the target's units of $100,000, so an MAE of 0.31 means
predictions are off by about $31,000 on average. `model_sha256` is the hash
of the model file, so two deployments can be checked to serve the same model.

`cross_validation` comes from the training rows only: `rmse_mean` is the
average error over the folds and `rmse_std` is how much it varied between
them. A test `rmse` several `rmse_std` away from `rmse_mean` suggests the test
split was unusually easy or hard. It is `null` for models trained before this
score was recorded; retrain to add it.

`feature_importance` lists the eight inputs, most important first, by
permutation importance on the test set: each column is shuffled in turn (five
times, averaged) and `rmse_increase` is how much the test RMSE rises, in
$100,000s. A value near 0 means the model barely uses that input; a small
negative one is noise. It measures what this model relies on, not what
causes house prices, and two inputs that carry the same information
(`Latitude` and `Longitude`, `AveRooms` and `AveBedrms`) partly stand in for
each other, so each looks less important alone than the pair is. Like
`cross_validation`, it is `null` for models trained before it was recorded.

`feature_ranges` gives the smallest and largest value of each input in the
rows the model was fitted on. They are not the limits `/predict` enforces
(see the field table below): a request can be valid and still lie outside
them. The model's trees only split between values they have seen, so beyond
these ranges it treats a value like the nearest one it learned from, however
much further out the input is, and its prediction is an extrapolation
rather than something the training data supports. Most inputs have a few
extreme rows (an `AveOccup` above 1,000 is a block group of dormitories or
similar), so the ranges are wide; an input outside them is rare and worth
treating with suspicion; `/predict` and `/predict/batch` name such inputs in
`outside_training_range`. It is `null` for models trained before it was
recorded.

| Status | Meaning |
| --- | --- |
| 404 | A model is loaded but its metadata is missing, unreadable, or belongs to a different model file. `detail` says which. Predictions still work; retrain to recreate the metadata. |
| 503 | No model is loaded, as for `/health`. |

A missing `model.json` does not make `/health` fail: the metadata describes
the model but is not needed to use it, so it should not take the service out
of a load balancer. Like the model, it is read once, at startup.

## `POST /predict`

Predicts the median house value of one census block group (a neighbourhood of
roughly 600 to 3,000 people), not the price of a single house.

### Request body

A JSON object with exactly these eight numeric fields. All are required, and
any other field is an error. The names match the dataset's columns.

| Field | Meaning | Allowed values |
| --- | --- | --- |
| `MedInc` | Median household income, in units of $10,000 (so `8.3` means $83,000) | > 0 |
| `HouseAge` | Median age of the houses, in years | ≥ 0 |
| `AveRooms` | Average number of rooms per household | > 0 |
| `AveBedrms` | Average number of bedrooms per household | ≥ 0 |
| `Population` | Number of people living in the block group | ≥ 0 |
| `AveOccup` | Average number of people per household | > 0 |
| `Latitude` | Degrees north | 32 to 42 |
| `Longitude` | Degrees east (negative: west of Greenwich) | -125 to -114 |

`NaN` and infinite values are rejected, and so is an `AveBedrms` greater than
`AveRooms`: bedrooms are counted among the rooms, so such a block group
cannot exist (equal values are accepted). The latitude and longitude limits are
a rectangle around California: the model has never seen anywhere else, so it
refuses to guess. Values that are unusual but possible, such as a block group
with 30 rooms per household, are accepted.

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"MedInc": 8.3252, "HouseAge": 41, "AveRooms": 6.984, "AveBedrms": 1.024,
       "Population": 322, "AveOccup": 2.556, "Latitude": 37.88, "Longitude": -122.23}'
```

Ready-made bodies, valid and invalid, are in [`examples/requests`](../examples/README.md).

The same call from Python, with [httpx](https://www.python-httpx.org/)
(`requests` works the same way):

```python
import httpx

features = {
    "MedInc": 8.3252, "HouseAge": 41, "AveRooms": 6.984, "AveBedrms": 1.024,
    "Population": 322, "AveOccup": 2.556, "Latitude": 37.88, "Longitude": -122.23,
}
response = httpx.post("http://127.0.0.1:8000/predict", json=features)
response.raise_for_status()
print(response.json()["median_house_value"])
```

### Responses

**200 OK**: the prediction, in US dollars, and the inputs that lie outside
the values the model was trained on.

```json
{"median_house_value": 415000.0, "outside_training_range": []}
```

The number above only shows the shape; the actual value depends on the
trained model.

`outside_training_range` names, in field order, each input that is below
the smallest or above the largest value of that input in the training rows
(the `feature_ranges` of [`GET /model`](#get-model); a value equal to either
end counts as seen). For example, a `HouseAge` of 90 in a model trained on
ages up to 52 gives `["HouseAge"]`. The request is still answered: the
value is valid, but for that input the model treats it like the nearest
value it learned from, so the prediction is an extrapolation and deserves
less trust. An empty list means every input is inside the ranges. `null`
means the server could not check, because the model's metadata is missing
(`GET /model` answers 404) or was written before ranges were recorded;
retrain to add them.

**422 Unprocessable Entity**: the body is not valid JSON, a field is missing,
unknown or out of range. `detail` lists every problem, and `loc` names the
field, so a client can fix the request without guessing. Sending a negative
`Population` returns:

```json
{
  "detail": [
    {
      "type": "greater_than_equal",
      "loc": ["body", "Population"],
      "msg": "Input should be greater than or equal to 0",
      "input": -10.0,
      "ctx": {"ge": 0.0}
    }
  ]
}
```

A misspelled field name such as `MedIncome` produces two errors: `MedInc` is
missing, and `MedIncome` is not permitted.

**503 Service Unavailable**: no model is loaded. `detail` gives the same
reason as `/health`:

```json
{"detail": "No model at models/model.joblib. Train one with: python -m ml_api.train"}
```

## `POST /predict/batch`

Predicts the median house values of several block groups in one request. Use
it instead of calling `/predict` in a loop: the model scores all rows in a
single call, which is much faster than one HTTP round trip per row.

### Request body

A JSON object with one key, `instances`: a list of between 1 and 1000 objects,
each with exactly the eight fields described under [`POST /predict`](#post-predict),
with the same limits. Send more than 1000 rows as several requests.

```bash
curl -X POST http://127.0.0.1:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d '{"instances": [
        {"MedInc": 8.3252, "HouseAge": 41, "AveRooms": 6.984, "AveBedrms": 1.024,
         "Population": 322, "AveOccup": 2.556, "Latitude": 37.88, "Longitude": -122.23},
        {"MedInc": 1.5, "HouseAge": 41, "AveRooms": 6.984, "AveBedrms": 1.024,
         "Population": 322, "AveOccup": 2.556, "Latitude": 36.7, "Longitude": -119.8}
      ]}'
```

### Responses

**200 OK**: one value per row, in US dollars, in the same order as
`instances`, so the *n*-th value belongs to the *n*-th row.

```json
{
  "median_house_values": [415000.0, 72000.0],
  "outside_training_range": [[], ["AveOccup"]]
}
```

`outside_training_range` has one entry per row, in the same order, each
meaning what it means for [`POST /predict`](#responses): a list of inputs
outside the training ranges, or `null` for every row when the server has no
ranges to check against.

**422 Unprocessable Entity**: the whole batch is rejected if any row is
invalid, the list is empty or longer than 1000, or the body is not an object
with only an `instances` key. No partial results are returned. Each error's
`loc` includes the row's position (counting from 0), so a negative `MedInc`
in the second row is reported at `["body", "instances", 1, "MedInc"]`.

**503 Service Unavailable**: no model is loaded, as for `/predict`.

## Interpreting predictions

The model is trained on the California Housing dataset, which comes from the
**1990 US census**. Keep that in mind before using the numbers:

- **Prices are 1990 dollars** and are not adjusted for inflation or for
  anything that happened to the housing market since.
- **The dataset caps house values at $500,001**, so the model has never seen a
  more expensive area and will underestimate the most expensive ones.
- **Predictions stay within the training prices.** The model clips its output
  to the lowest and highest house value it was trained on (about $15,000 to
  $500,001), so it never returns a negative price or one above the cap. A
  prediction equal to either end means "at least" or "at most" that much.
- **It is an estimate for an area**, the median over a block group, so it says
  little about any single house.
- **It does not extrapolate.** The model is a gradient-boosted tree
  ensemble, and trees predict the same value for every input beyond the
  largest one they were trained on. House age, for example, is capped at
  52 years in the data, so a 90-year-old block group is treated like a
  52-year-old one. The API accepts such values but they add no information,
  and names them in each response's `outside_training_range`.

`GET /model` shows the served model's error on the held-out test set next to
a predict-the-mean baseline; `PYTHONPATH=src python -m ml_api.train` prints
the same numbers when it trains. Both also give a cross-validation score that
shows how much the error varies between splits of the training data.
