import asyncio

from fastapi import FastAPI
from huggingface_hub import hf_hub_download
from llama_cpp import Llama
from pydantic import BaseModel

lock = asyncio.Lock()

class Message(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    messages: list[Message]
    max_tokens: int = 256

app = FastAPI()
model_path = hf_hub_download(
    repo_id="Qwen/Qwen3-4B-GGUF",
    filename="Qwen3-4B-Q4_K_M.gguf",
)
llm = Llama(
    model_path=model_path,
    n_gpu_layers=-1,
    n_ctx = 2048,
)
@app.get("/")
async def root():
    output = llm(
        "Q: Name the planets in the solar system? A: ",  # Prompt
        max_tokens=32,  # Generate up to 32 tokens, set to None to generate up to the end of the context window
        stop=["Q:", "\n"],  # Stop generating just before the model would generate a new question
        echo=True  # Echo the prompt back in the output
    )  # Generate a completion, can also call create_completion
    print(output)

    return {"message": output}

@app.post("/chat")
async def chat(req: ChatRequest):
    async with lock:
        loop = asyncio.get_event_loop()
        output = await loop.run_in_executor(None, _infer_chat, req.messages, req.max_tokens)
    return {"output": output}

def _infer_chat(messages: list[Message], max_tokens: int) -> str:
    result = llm.create_chat_completion(
        messages=[m.model_dump() for m in messages], # type: ignore[arg-type]
        max_tokens=max_tokens,
        temperature=0.7,
    )
    return result["choices"][0]["message"]["content"]