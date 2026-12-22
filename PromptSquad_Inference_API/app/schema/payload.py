from pydantic import BaseModel
from typing import List, Optional

class QueryRequest(BaseModel):
    query_id: str
    type: str
    query: str
    premises: List[str] = []
    options: List[str] = []
