"""
Anomaly detection helpers for the MHMB LLM Transformer.

The pure anomaly-detection logic (check_anomalies) has NO external dependencies
so it can always be imported by the API. The optional RAG-based explanation demo
lives under __main__ and is initialised lazily so importing this module never
touches Pinecone/Groq.
"""
import os
from dotenv import load_dotenv

load_dotenv()

# Normal ranges for vitals
NORMAL_RANGES = {
    "skin_temperature": (36.1, 37.2),
    "heart_rate": (60, 100),
    "blood_pressure_systolic": (90, 120),
    "blood_pressure_diastolic": (60, 80),
    "SpO2": (95, 100),
    "mobility": (1000, 20000),
}


def check_anomalies(data):
    anomalies = {}
    for key, value in data.items():
        if key == "ecg_anomaly" and value is True:
            anomalies[key] = "Abnormal ECG"
        elif key in NORMAL_RANGES:
            low, high = NORMAL_RANGES[key]
            if value < low or value > high:
                anomalies[key] = value
    return anomalies


def trigger_alert(message):
    print(message)


if __name__ == "__main__":
    # Optional standalone RAG demo (requires Pinecone index "mhmb" + Groq key)
    from preprocess_books import get_embeddings
    from langchain_pinecone import PineconeVectorStore
    from langchain_groq import ChatGroq

    GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

    retriever = PineconeVectorStore.from_existing_index(
        index_name="mhmb",
        embedding=get_embeddings(),
    ).as_retriever(search_type="similarity", search_kwargs={"k": 3})
    llm = ChatGroq(model_name=GROQ_MODEL)

    patient_data = {
        "skin_temperature": 38.2,
        "heart_rate": 105,
        "blood_pressure_systolic": 130,
        "blood_pressure_diastolic": 90,
        "SpO2": 91,
        "mobility": 500,
        "ecg_anomaly": True,
    }

    anomalies = check_anomalies(patient_data)
    if anomalies:
        desc = "; ".join(
            "abnormal ECG" if k == "ecg_anomaly" else f"{k.replace('_', ' ')} = {v}"
            for k, v in anomalies.items()
        )
        query = f"The patient shows the following anomalies: {desc}. What might this indicate?"
        docs = retriever.invoke(query)
        context = "\n\n".join(d.page_content for d in docs)
        result = llm.invoke(f"Context:\n{context}\n\nQuestion: {query}")
        print(getattr(result, "content", str(result)))
