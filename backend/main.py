# backend/main.py
from fastapi import FastAPI
from backend.rag import init_rag, answer_question

app = FastAPI()

@app.on_event("startup")
def startup_event():
    init_rag()  

@app.post("/ask")
def ask(question: str):
    try:
        answer = answer_question(question)
        return {"answer": answer}
    except Exception as e:
        return {"error": str(e)}
