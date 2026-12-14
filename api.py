import os
from typing import Literal

from accelerate import infer_auto_device_map
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from peft import PeftModel
from pydantic import BaseModel
import torch
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)

load_dotenv()

BASE_MODEL_NAME = os.getenv("BASE_MODEL_NAME", "Qwen/Qwen2.5-7B-Instruct")
LORA_PATH = os.getenv(
    "LORA_PATH", "./moroccan_math_project_backup/qwen25_moroccan_math_final_lora"
)
GPU_MAX_MEMORY = os.getenv("GPU_MAX_MEMORY", "3200MB")
CPU_MAX_MEMORY = os.getenv("CPU_MAX_MEMORY", "12GB")

# برومبت نظام افتراضي في حال عدم استيراد المنهجية الخاصة مباشرة من main.py
DEFAULT_SYSTEM_PROMPT = (
    "You are an elite AI Mathematical Reasoning Engine engineered for the Moroccan "
    "secondary education curriculum (1ère Bac Sc Math, 2ème Bac Sc Math, 2ème Bac Sc Phys). "
    "Follow official Moroccan grading methodology and proof structure strictly."
)

app = FastAPI(title="Moroccan Math AI API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = None
tokenizer = None


class MathRequest(BaseModel):
    track: Literal["1ere_bac_sc_math", "2eme_bac_sc_math", "2eme_bac_sc_phys"]
    question: str
    max_new_tokens: int = 512
    temperature: float = 0.2


def build_max_memory() -> dict[int | str, str]:
    if torch.cuda.is_available():
        return {0: GPU_MAX_MEMORY, "cpu": CPU_MAX_MEMORY}
    return {"cpu": CPU_MAX_MEMORY}


@app.on_event("startup")
def load_model():
    global model, tokenizer

    if not os.path.exists(LORA_PATH):
        print(f"⚠️ تحذير: مسار أوزان LoRA غير موجود حالياً: {LORA_PATH}")
        return

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
        llm_int8_enable_fp32_cpu_offload=True,
    )

    max_memory = build_max_memory()
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME)
    model_config = AutoConfig.from_pretrained(BASE_MODEL_NAME)

    with torch.device("meta"):
        meta_model = AutoModelForCausalLM.from_config(
            model_config,
            dtype=torch.float16,
        )

    device_map = infer_auto_device_map(
        meta_model,
        max_memory=max_memory,
        no_split_module_classes=["Qwen2DecoderLayer"],
        dtype=torch.float16,
    )
    del meta_model

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_NAME,
        config=model_config,
        quantization_config=bnb_config,
        device_map=device_map,
        max_memory=max_memory,
    )
    model = PeftModel.from_pretrained(
        base_model,
        LORA_PATH,
        device_map=device_map,
        max_memory=max_memory,
    )
    model.eval()
    print("✅ تم تحميل النموذج وأوزان LoRA بنجاح.")


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "lora_path_exists": os.path.exists(LORA_PATH),
        "model_loaded": model is not None and tokenizer is not None,
    }


@app.post("/solve")
def solve_math(req: MathRequest):
    if model is None or tokenizer is None:
        raise HTTPException(
            status_code=503,
            detail="النموذج غير محمل حالياً (تأكد من وجود GPU كافية ومسار أوزان LoRA).",
        )

    system_content = f"{DEFAULT_SYSTEM_PROMPT}\nTarget Track: {req.track}"
    messages = [
        {"role": "system", "content": system_content},
        {"role": "user", "content": req.question},
    ]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    input_device = model.get_input_embeddings().weight.device
    inputs = tokenizer([text], return_tensors="pt").to(input_device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
            do_sample=req.temperature > 0,
        )

    generated_ids = outputs[0][inputs["input_ids"].shape[1] :]
    answer = tokenizer.decode(generated_ids, skip_special_tokens=True)
    return {"track": req.track, "answer": answer}