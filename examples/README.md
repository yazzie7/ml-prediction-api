# Example requests

Request bodies for `POST /predict`, ready to send with curl from the
repository root while the API runs on port 8000:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d @examples/requests/berkeley.json
```

| File | What it shows | Expected status |
| --- | --- | --- |
| `requests/berkeley.json` | First row of the dataset (a high-income Berkeley block group); also the example on the `/docs` page | 200 |
| `requests/los_angeles.json` | Older, denser central Los Angeles block group | 200 |
| `requests/fresno.json` | Lower-income inland block group | 200 |
| `requests/invalid_outside_california.json` | Seattle coordinates: rejected, the model only knows California | 422 |
| `requests/invalid_unknown_field.json` | Typo `MedIncome` instead of `MedInc`: unknown fields are errors, not ignored | 422 |
| `requests/invalid_negative_population.json` | A count below zero cannot describe a real block group | 422 |
| `requests/invalid_more_bedrooms_than_rooms.json` | More bedrooms than rooms per household: a bedroom is one of the rooms | 422 |

Only `berkeley.json` is a real row of the dataset; the other valid examples
are illustrative values for their area. Income is in units of $10,000 and the
response is in US dollars.

`tests/test_examples.py` sends every file here to the API, so an example that
stops matching the schema fails the test suite instead of misleading readers.
Files named `invalid_*.json` must be rejected with 422; all others must succeed.
