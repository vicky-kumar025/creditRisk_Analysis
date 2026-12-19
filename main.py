from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib
import struct
from contextlib import asynccontextmanager
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

ml_model = {} #{"model":"credit_risk_model.pkl"}

_UBJ_RNG_KEY = b"L\x00\x00\x00\x00\x00\x00\x00\trng_stateS"


def _extract_rng_state(buf: bytes) -> bytes:
    pos = buf.find(_UBJ_RNG_KEY)
    if pos == -1:
        raise ValueError("rng_state not found in XGBoost buffer")
    len_pos = pos + len(_UBJ_RNG_KEY)
    old_len = struct.unpack_from(">q", buf, len_pos + 1)[0]
    return buf[len_pos + 9 : len_pos + 9 + old_len]


def _replace_rng_state(buf: bytes, new_rng: bytes) -> bytearray:
    pos = buf.find(_UBJ_RNG_KEY)
    if pos == -1:
        return bytearray(buf)
    len_pos = pos + len(_UBJ_RNG_KEY)
    old_len = struct.unpack_from(">q", buf, len_pos + 1)[0]
    return bytearray(
        buf[: len_pos + 1]
        + struct.pack(">q", len(new_rng))
        + new_rng
        + buf[len_pos + 9 + old_len :]
    )


def _load_model_with_rng_fallback(path: str):
    try:
        return joblib.load(path)
    except Exception as exc:
        from xgboost import XGBClassifier
        from xgboost.core import Booster, XGBoostError

        if not isinstance(exc, XGBoostError) or "input stream corrupted" not in str(exc):
            raise

        # Model was pickled on Linux (libstdc++ mt19937 rng_state format);
        # substitute a native rng_state (unused during inference) so it loads here.
        dummy = XGBClassifier(n_estimators=1, max_depth=1, verbosity=0)
        dummy.fit([[0.0], [1.0]], [0, 1])
        native_rng = _extract_rng_state(bytes(dummy.get_booster().__getstate__()["handle"]))

        orig_setstate = Booster.__setstate__

        def _patched_setstate(self, state):
            handle = state.get("handle")
            if handle is not None:
                state = dict(state)
                state["handle"] = _replace_rng_state(bytes(handle), native_rng)
            return orig_setstate(self, state)

        Booster.__setstate__ = _patched_setstate
        try:
            return joblib.load(path)
        finally:
            Booster.__setstate__ = orig_setstate


@asynccontextmanager
async def lifespan(app: FastAPI):
    ml_model['model'] = _load_model_with_rng_fallback('credit_risk_model.pkl')
    ml_model['threshold'] = joblib.load('best_threshold.pkl')

    yield

    ml_model.clear()

app = FastAPI(lifespan=lifespan)


#The only columns that user will see and provide inputs.
class LoanApplication(BaseModel): #Pydantic Model (Validation)
    person_age: int
    person_income: float
    person_home_ownership: str
    person_emp_length: float
    loan_intent: str
    loan_grade: str
    loan_amnt: float
    loan_int_rate: float
    loan_percent_income: float
    cb_person_default_on_file: str
    cb_person_cred_hist_length: int



@app.post('/predict')
def predict(data : LoanApplication):
    input_df = pd.DataFrame([data.dict()])

    probability = ml_model['model'].predict_proba(input_df)[:, 1][0]

    prediction = int(probability >= ml_model["threshold"])

    return {
        "default_probability": probability,
        "default_prediction": prediction,
        "threshold": ml_model["threshold"],
        "Result": "High Risk" if prediction == 1 else "Low Risk"
    }

app.mount("/", StaticFiles(directory="static", html=True), name="static")
