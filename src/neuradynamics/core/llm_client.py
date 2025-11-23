from openai import OpenAI
from langsmith.wrappers import wrap_openai
from neuradynamics.config import settings
from typing import List, Dict

# Replace raw OpenAI(...) with wrapped client
_base_client = OpenAI(api_key=settings.OPENAI_API_KEY)
client = wrap_openai(_base_client)                  # <<< critical change

def get_embedding(text: str, model: str = None) -> List[float]:
    model = model or settings.EMBEDDING_MODEL
    resp = client.embeddings.create(
        model=model,
        input=text
    )
    return resp.data[0].embedding

def get_embeddings_for_texts(texts: List[str], model: str = None) -> List[List[float]]:
    model = model or settings.EMBEDDING_MODEL
    resp = client.embeddings.create(
        model=model,
        input=texts
    )
    return [d.embedding for d in resp.data]

def chat_completion(messages: List[Dict], model: str = None, temperature: float = 0.0) -> str:
    model = model or settings.LLM_MODEL
    resp = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature
    )
    return resp.choices[0].message.content.strip()

def simple_prompt_answer(system_prompt: str, user_prompt: str) -> str:
    return chat_completion(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
    )
