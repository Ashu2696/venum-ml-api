from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import logging
import torch

from model_loader import load_model

# Optimize CPU threads
torch.set_num_threads(1)

app = FastAPI(title="Venum Matcher API")

logging.basicConfig(level=logging.INFO)


# Request schema
class CompareRequest(BaseModel):
    url1: str
    url2: str


@app.get("/")
def home():
    return {"status": "Venum Matcher API is running"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/compare")
def compare(request: CompareRequest):
    try:
        logging.info(f"Comparing URLs: {request.url1} | {request.url2}")

        model = load_model()

        result = model(request.url1, request.url2)

        logging.info(f"Score: {result.get('score')}")

        return result

    except Exception as e:
        logging.error(f"Error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))