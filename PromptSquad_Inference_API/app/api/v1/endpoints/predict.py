from fastapi import APIRouter
from app.schema.payload import QueryRequest
from app.services.logic_pipeline import process_task1
from app.services.physics_pipeline import process_task2

router = APIRouter()

@router.post("/predict")
async def predict_endpoint(req: QueryRequest):
    if req.type == "type1":
        result = await process_task1(req)
    elif req.type == "type2":
        result = await process_task2(req)
    else:
        result = {
            "query_id": req.query_id,
            "answer": "Unknown",
            "unit": "",
            "explanation": "Invalid type provided.",
            "premises_used": [],
            "reasoning": None
        }
    return [result]
