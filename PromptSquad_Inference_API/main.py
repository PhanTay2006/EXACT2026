from fastapi import FastAPI
from app.api.v1.router import api_router

app = FastAPI(
    title="Exact 2026 Prediction Server",
    description="Unified endpoint for Type 1 and Type 2 Logic/Physics queries",
    version="1.0.0"
)

# Thêm tất cả các endpoint từ v1 router (ví dụ: /predict)
# Chúng ta đưa router vào gốc (prefix="") để endpoint sẽ là "/predict" thay vì "/api/v1/predict"
app.include_router(api_router, prefix="")

@app.get("/index")
async def hello_world():
    return {"message": "Exact 2026 Model Server is running!"}

@app.get("/v1/models")
async def get_models():
    """
    Proxy endpoint for model verification.
    Queries the underlying vLLM server on port 8000 and returns the active models.
    """
    import httpx
    try:
        async with httpx.AsyncClient() as client:
            response = await client.get("http://127.0.0.1:8000/v1/models")
            return response.json()
    except Exception as e:
        return {"object": "list", "data": [], "error": str(e)}

if __name__ == "__main__":
    import uvicorn
    import os
    uvicorn.run(app, host=os.getenv("HOST", "0.0.0.0"), port=int(os.getenv("PORT", 8080)))
