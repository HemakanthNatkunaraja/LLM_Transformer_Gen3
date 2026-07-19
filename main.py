from fastapi import FastAPI, Response, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
from mhmb_trigger_llm_alerts import check_anomalies
import os
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("llm_transformer")

# Load environment variables
load_dotenv()
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Groq model can be overridden via env (model IDs change over time)
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

app = FastAPI(title="MHMB LLM Transformer")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Input model for vitals
class VitalsInput(BaseModel):
    skin_temperature: float
    heart_rate: float
    blood_pressure_systolic: float
    blood_pressure_diastolic: float
    SpO2: float
    mobility: int
    ecg_anomaly: bool


# Lazily-initialised RAG components. These require external services
# (Pinecone index "mhmb" + Groq API), so we build them on first use and
# degrade gracefully if they are unavailable.
_retriever = None
_llm = None
_rag_error = None


def _get_rag():
    global _retriever, _llm, _rag_error
    if _retriever is not None and _llm is not None:
        return _retriever, _llm
    if _rag_error is not None:
        return None, None
    try:
        from preprocess_books import get_embeddings
        from langchain_pinecone import PineconeVectorStore
        from langchain_groq import ChatGroq

        _retriever = PineconeVectorStore.from_existing_index(
            index_name="mhmb",
            embedding=get_embeddings(),
        ).as_retriever(search_type="similarity", search_kwargs={"k": 3})
        _llm = ChatGroq(model_name=GROQ_MODEL)
        logger.info("RAG pipeline initialised (Pinecone + Groq).")
    except Exception as e:  # noqa: BLE001
        _rag_error = str(e)
        logger.warning(f"RAG unavailable, falling back to anomaly-only mode: {e}")
        return None, None
    return _retriever, _llm


def _explain_anomaly_text(combined_description: str) -> dict:
    retriever, llm = _get_rag()
    if retriever is None or llm is None:
        return {
            "status": "alert",
            "anomalies": combined_description,
            "llm_explanation": None,
            "note": "LLM explanation unavailable (Pinecone/Groq not configured). "
                    "Anomaly detection is still active.",
            "sources": [],
        }

    query = (
        f"The patient shows the following anomalies: {combined_description}. "
        f"What might this indicate and what actions should be taken?"
    )
    try:
        docs = retriever.invoke(query)
        context = "\n\n".join(d.page_content for d in docs)
        sources = sorted({d.metadata.get("source", "Unknown") for d in docs})
        prompt = (
            "You are a medical assistant. Using the context below, explain the "
            "possible clinical significance of the patient's anomalies and the "
            "recommended actions.\n\n"
            f"Context:\n{context}\n\nQuestion: {query}"
        )
        result = llm.invoke(prompt)
        explanation = getattr(result, "content", str(result))
        return {
            "status": "alert",
            "anomalies": combined_description,
            "llm_explanation": explanation,
            "sources": sources,
        }
    except Exception as e:  # noqa: BLE001
        logger.error(f"LLM generation failed: {e}")
        return {
            "status": "alert",
            "anomalies": combined_description,
            "llm_explanation": None,
            "note": f"LLM generation failed: {e}",
            "sources": [],
        }


def generate_combined_alert(anomalies: dict) -> dict:
    description_list = [
        "abnormal ECG" if k == "ecg_anomaly" else f"{k.replace('_', ' ')} = {v}"
        for k, v in anomalies.items()
    ]
    return _explain_anomaly_text("; ".join(description_list))


class ExplainReadingInput(BaseModel):
    patient_username: str
    anomalies_description: str
    vitals: dict | None = None


class HealthQAInput(BaseModel):
    question: str


@app.get("/")
def root():
    return {"message": "MHMB LLM Transformer running", "rag_ready": _retriever is not None}


@app.post("/analyze")
async def analyze_vitals(vitals: VitalsInput, response: Response):
    data = vitals.dict()
    anomalies = check_anomalies(data)

    if not anomalies:
        response.status_code = status.HTTP_204_NO_CONTENT
        return

    return generate_combined_alert(anomalies)


@app.post("/explain-reading")
async def explain_reading(body: ExplainReadingInput):
    """Generate an LLM explanation for alerts already detected by the backend."""
    result = _explain_anomaly_text(body.anomalies_description)
    result["patient_username"] = body.patient_username
    if body.vitals:
        result["vitals"] = body.vitals
    return result


@app.post("/health-qa")
async def health_qa(body: HealthQAInput):
    """Answer a patient health question using Pinecone medical guidelines + Groq."""
    question = body.question.strip()
    if not question:
        return {"answer": None, "note": "Question cannot be empty.", "sources": []}

    retriever, llm = _get_rag()
    if retriever is None or llm is None:
        return {
            "answer": None,
            "note": "AI Q&A unavailable (Pinecone/Groq not configured).",
            "sources": [],
        }

    query = question
    try:
        docs = retriever.invoke(query)
        context = "\n\n".join(d.page_content for d in docs)
        sources = sorted({d.metadata.get("source", "Unknown") for d in docs})
        prompt = (
            "You are a helpful medical assistant for patients. Using ONLY the "
            "trusted medical context below, answer in plain language. Keep the "
            "answer concise (3-5 sentences). Remind the patient to consult their "
            "doctor for personal medical decisions.\n\n"
            f"Context:\n{context}\n\nPatient question: {query}"
        )
        result = llm.invoke(prompt)
        answer = getattr(result, "content", str(result))
        return {"answer": answer, "sources": sources, "note": None}
    except Exception as e:  # noqa: BLE001
        logger.error(f"Health Q&A failed: {e}")
        return {"answer": None, "note": f"AI Q&A failed: {e}", "sources": []}
