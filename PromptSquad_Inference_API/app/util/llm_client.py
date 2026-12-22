from openai import AsyncOpenAI
from app.core.config import cfg

client = AsyncOpenAI(api_key="EMPTY", base_url=cfg.VLLM_API_BASE)

async def generate_vllm(system_prompt: str, user_prompt: str, lora_name: str, max_tokens: int, assistant_prefix: str = None):
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]
    if assistant_prefix:
        messages.append({"role": "assistant", "content": assistant_prefix})
        
    response = await client.chat.completions.create(
        model=lora_name,
        messages=messages,
        max_tokens=max_tokens,
        temperature=0.0
    )
    return response.choices[0].message.content.strip()
