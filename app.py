"""Part F: FastAPI app serving the refund-risk model (Part B), the ticket classifier (Part C)
and the care agent (Part E). Runs on localhost only.

Start from the repository root:
    uvicorn app:app --host 127.0.0.1 --port 8000
"""
from datetime import date
from typing import Literal, Optional

from fastapi import FastAPI
from pydantic import BaseModel, Field, field_validator

from src.agent import run_agent
from src.memory import Memory
from src.predict import RISK_THRESHOLD, load_model, predict_one
from src.text import classify_ticket, get_embedder

MODEL_VERSION = "v2"
_bundle = load_model(MODEL_VERSION)
get_embedder()  # load the sentence-embedding model (used by /triage and by agent memory) at start-up
classify_ticket("warm up")  # load the routing classifier at start-up, not on the first request

app = FastAPI(title="Swiggy Care Copilot", version="1.0.0")
sessions: dict[str, Memory] = {}


class OrderIn(BaseModel):
    """The cleaned-order fields that predict_one needs (everything except refund_requested)."""
    customer_id: str = Field(pattern=r"^C\d{4}$", examples=["C0001"])
    order_id: Optional[str] = Field(default=None, pattern=r"^ORD\d{6}$")
    order_date: date
    order_hour: int = Field(ge=0, le=23)
    city: str = Field(min_length=1)
    city_tier: Literal["Metro", "Tier-2"]
    cuisine_category: str = Field(min_length=1)
    membership_level: Literal["Basic", "Silver", "Gold"]
    payment_mode: Literal["UPI", "Card", "Cash on Delivery", "Wallet"]
    weather: Literal["Clear", "Rain"]
    items_count: int = Field(ge=1)
    order_value_inr: float = Field(gt=0)
    delivery_distance_km: float = Field(ge=0, le=14)
    promised_eta_min: int = Field(gt=0)
    actual_delivery_min: int = Field(gt=0)
    restaurant_rating: float = Field(ge=0, le=5)
    customer_age: float = Field(ge=0, le=120)
    customer_tenure_days: int = Field(ge=0)
    orders_last_90d: int = Field(ge=0)
    avg_order_value_inr: float = Field(gt=0)
    is_high_value_order: bool


class TicketIn(BaseModel):
    text: str

    @field_validator("text")
    @classmethod
    def not_blank(cls, v):
        if not v.strip():
            raise ValueError("text must not be empty or blank")
        return v


class AskIn(BaseModel):
    message: str
    session_id: str = Field(min_length=1)


@app.get("/health")
def health():
    """Service status and the model version in use."""
    return {"status": "ok", "model_version": MODEL_VERSION, "model_type": _bundle["model_type"],
            "risk_threshold": RISK_THRESHOLD}


@app.post("/predict-risk")
def predict_risk(order: OrderIn):
    """Refund-risk probability of one cleaned order, the threshold used and the flag."""
    probability = predict_one(order.model_dump(), version=MODEL_VERSION)
    return {"customer_id": order.customer_id, "order_id": order.order_id, "probability": probability,
            "RISK_THRESHOLD": RISK_THRESHOLD, "flag": probability >= RISK_THRESHOLD,
            "model_version": MODEL_VERSION}


@app.post("/triage")
def triage(ticket: TicketIn):
    """Route a ticket: category and confidence from classify_ticket."""
    category, confidence = classify_ticket(ticket.text)
    return {"category": category, "confidence": confidence}


@app.post("/ask")
def ask(request: AskIn):
    """Send a message to the care agent; one Memory is kept per session_id."""
    session = sessions.setdefault(request.session_id, Memory())
    result = run_agent(request.message, session)
    return {"session_id": request.session_id, "answer": result["answer"], "trace": result["trace"]}
