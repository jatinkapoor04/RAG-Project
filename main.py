from fastapi import FastAPI
from pydantic import BaseModel
from rag_pipeline import get_rag_response, init_rag

app = FastAPI()

class QueryRequest(BaseModel):
    query: str
    session_id: str


class QueryResponse(BaseModel):
    answer: str

@app.on_event("startup")
def startup_event():
    init_rag()

@app.post("/chat", response_model = QueryResponse)
def chat_endpoint(request: QueryRequest):
    answer = get_rag_response(
        query=request.query,
        session_id=request.session_id
    )
    return {"answer": answer}
