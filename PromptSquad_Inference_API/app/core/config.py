import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    VLLM_API_BASE = os.getenv("VLLM_API_BASE", "http://127.0.0.1:8000/v1")
    BASE_MODEL = os.getenv("BASE_MODEL", "Qwen/Qwen2.5-7B-Instruct")
    
    LORA_T1_NL2FOL = os.getenv("LORA_NAME_T1_NL2FOL", "task1_nl2fol")
    LORA_T1_EXPLAIN = os.getenv("LORA_NAME_T1_EXPLAIN", "task1_explain")
    LORA_T2_PHYSICS = os.getenv("LORA_NAME_T2_PHYSICS", "task2_physics")
    
    MAX_TOKENS_FOL = 1024
    MAX_TOKENS_EXPLAIN = 512
    MAX_TOKENS_T2_TURN1 = 768
    MAX_TOKENS_T2_TURN2 = 256

cfg = Config()
