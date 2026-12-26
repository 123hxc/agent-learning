import os
os.environ["HF_ENDPOINT"]= "https://hf-mirror.com"
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
model_id = "Qwen/Qwen3-0.6B"
device = "cpu"
print(f"Using device:{device}")
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id).to(device)
print("模型和分词器加载完成")
def chat(
        prompt,
        temperature=0.7,
        top_p=0.8,
        top_k=20,
        new_max_tokens=256        
):
    print(f"Temperature:{temperature}")
    messages = [
    {"role":"system","content":"You are a helpful assistant."},
    {"role":"user","content":prompt}    
]
    text = tokenizer.apply_chat_template(
    messages,
    tokenize = False,
    add_generation_prompt = True,
    enable_thinking = False
)
    print(f"Text:{text}")
    model_inputs = tokenizer([text],return_tensors="pt").to(device)
    print("编码后请输入文本")
    print(model_inputs)
    generated_ids = model.generate(
        model_inputs.input_ids,
        max_new_tokens = 512
    )
    generated_ids = [
    output_ids[len(input_ids):] for input_ids,output_ids in zip(model_inputs.input_ids,generated_ids)    
]
    return tokenizer.batch_decode(generated_ids,skip_special_tokens=True)[0]
prompt = "请为一家开在大学校园里的咖啡店取三个名字，并简要解释理由。"
response = chat(prompt,temperature=1)   
print(response) 
    













