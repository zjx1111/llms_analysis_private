"""
Multi-GPU parallel processing script for survey generation.
Each GPU processes a portion of the data independently.
"""
import json
# import torch
import re
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from typing import List, Dict, Any, Optional, Tuple
from tqdm.auto import tqdm
import time
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
import multiprocessing as mp
import os
import sys
import argparse

OUTPUT_BASE_DIR = Path("output")  # fixed; innermost folder from args
MODEL_ID_DEFAULT = "models/Meta-Llama-3-8B-Instruct"

# Generation parameters for variation between interviewees
GENERATION_TEMPERATURE = 0.8
GENERATION_TOP_P = 0.9
GENERATION_TOP_K = 50
GENERATION_REPETITION_PENALTY = 1.1
SURVEY_PROMPT_TEXT_PATH = "large_scale_cross_cultural_dataset/survey/survey_prompt_clean.txt"
DEMOGRAPHICS_PATH = "output/demographics_subset_10k.json"
# Sampling: use at most this many users; filter by profile "completeness" first
DEFAULT_MAX_SAMPLES = 10_000
DEFAULT_MIN_KEYS_FILLED = 5


def _count_filled_keys(profile: Dict) -> int:
    """Count keys whose value is non-null and non-empty (for dict/list/str)."""
    if not isinstance(profile, dict):
        return 0
    n = 0
    for v in profile.values():
        if v is None:
            continue
        if isinstance(v, (str, list, dict)) and len(v) == 0:
            continue
        n += 1
    return n


def filter_and_sample_demographics(
    demographics_list: List[Dict],
    min_keys_filled: int = DEFAULT_MIN_KEYS_FILLED,
    max_samples: int = DEFAULT_MAX_SAMPLES,
) -> List[str]:
    """
    Keep only profiles with at least min_keys_filled non-empty fields (JSON 比较全),
    then take up to max_samples. Returns list of profile JSON strings (indent=2, same as try_single_sample).
    """
    complete = [p for p in demographics_list if _count_filled_keys(p) >= min_keys_filled]
    sampled = complete[:max_samples]
    return [json.dumps(p, ensure_ascii=False, indent=2) for p in sampled]


def get_all_question_ids(survey_for_prompt_json: list) -> List[str]:
    """Extract all question_ids from survey_for_prompt.json (list of blocks with question_id)."""
    return [b["question_id"] for b in survey_for_prompt_json if "question_id" in b]


def _is_filled_value(v: Any) -> bool:
    """True if value is non-null and non-empty (for str/list/dict)."""
    if v is None:
        return False
    if isinstance(v, str) and v.strip() == "":
        return False
    if isinstance(v, (list, dict)) and len(v) == 0:
        return False
    return True


def filter_complete_profiles(
    profiles: List[Dict],
    min_filled_keys: int = 5,
    max_samples: int = 10_000,
) -> List[Dict]:
    """Keep profiles with at least min_filled_keys non-empty fields, then take first max_samples."""
    complete = []
    for p in profiles:
        if not isinstance(p, dict):
            continue
        filled = sum(1 for v in p.values() if _is_filled_value(v))
        if filled >= min_filled_keys:
            complete.append(p)
        if len(complete) >= max_samples:
            break
    return complete


def load_survey_prompt_text(path: str) -> str:
    """Load full survey content from survey_prompt_text.txt for use in prompt."""
    with open(path, "r", encoding="utf-8") as f:
        return f.read().strip()


def build_system_message() -> str:
    """Same prompt as try_single_sample.py."""
    return """You are a survey respondent. You must ONLY answer the survey questions based on the respondent profile. Do not output anything else. Do NOT include: "Here are the responses", JSON {}, markdown, or any text before/after the answer lines. Start immediately with the first question_id.
"""



GLOBAL_SYSTEM_MSG = build_system_message()

def parse_answer_text(text: str) -> Dict[str, str]:
    """Parse answer text in format "question_id: answer" into a dictionary."""
    parsed = {}
    lines = text.strip().split('\n')
    
    for line in lines:
        line = line.strip()
        if not line:
            continue
        
        if line.lower() in ['survey', 'responses:', 'answers:', 'na'] and ':' not in line:
            continue
        
        if line.startswith(':'):
            line = line[1:].strip()
        
        if (line.startswith('"') and line.endswith('"')) or (line.startswith("'") and line.endswith("'")):
            line = line[1:-1].strip()
        
        if ':' in line:
            parts = line.split(':', 1)
            if len(parts) == 2:
                question_id = parts[0].strip().strip('"').strip("'")
                answer = parts[1].strip()
                
                if answer.startswith('"') and answer.endswith('"'):
                    answer = answer[1:-1]
                elif answer.startswith("'") and answer.endswith("'"):
                    answer = answer[1:-1]
                else:
                    answer = answer.strip('"').strip("'")
                
                if question_id.startswith("Survey/"):
                    question_id = question_id[7:]
                
                if question_id and not question_id.lower() in ['survey', 'response', 'answer', 'assistant']:
                    parsed[question_id] = answer
    
    return parsed

def validate_and_fix_format(text: str, expected_question_ids: List[str]) -> Tuple[str, bool]:
    """Validate and fix the format of the answer text."""
    text = text.strip()
    
    if text.startswith('{') and text.endswith('}'):
        try:
            json_data = json.loads(text)
            lines = []
            for qid, answer in json_data.items():
                qid = qid.replace("Survey/", "")
                if isinstance(answer, (list, dict)):
                    answer = json.dumps(answer)
                lines.append(f"{qid}: {answer}")
            text = '\n'.join(lines)
        except:
            text = text.strip('{}').strip()
    
    prefixes_to_remove = [
        "Here are the responses:", "Here are my responses:",
        "Here are the answers:", "Here are my answers:",
        "Responses:", "Answers:", "Respondent Profile:",
        "Survey", "assistant", "Assistant", "ASSISTANT",
    ]
    for prefix in prefixes_to_remove:
        if text.lower().startswith(prefix.lower()):
            text = text[len(prefix):].strip()
            text = text.lstrip(':').strip()
    
    parsed = parse_answer_text(text)
    found_question_ids = set(parsed.keys())
    expected_set = set(expected_question_ids)
    
    fixed_lines = []
    for qid in expected_question_ids:
        if qid in parsed:
            answer = parsed[qid]
            if ' - ' in answer:
                parts = answer.split(' - ', 1)
                if parts[0].strip().isdigit():
                    answer = parts[1].strip() if len(parts) > 1 else parts[0].strip()
                else:
                    answer = parts[0].strip()
            answer = answer.strip('"').strip("'")
            fixed_lines.append(f"{qid}: {answer}")
        else:
            fixed_lines.append(f"{qid}: NA")
    
    fixed_text = '\n'.join(fixed_lines)
    
    questions_found_ratio = len(found_question_ids) / len(expected_set) if expected_set else 0
    has_quotes = any('"' in line or "'" in line for line in fixed_lines[:5])
    has_braces = any('{' in line or '}' in line for line in fixed_lines)
    first_lines_lower = [line.lower() for line in fixed_lines[:3]]
    has_unwanted_prefix = any(
        any(prefix in line for prefix in ['here', 'response', 'answer', 'survey', 'assistant', ': '])
        for line in first_lines_lower
        if not any(qid.lower() in line for qid in expected_question_ids[:3])
    )
    na_count = sum(1 for line in fixed_lines if line.endswith(': NA'))
    na_ratio = na_count / len(fixed_lines) if fixed_lines else 1.0
    pattern_valid = all(
        ':' in line and len(line.split(':', 1)) == 2 
        for line in fixed_lines[:min(5, len(fixed_lines))]
    )
    
    is_valid = (
        questions_found_ratio >= 0.9 and
        not has_quotes and
        not has_braces and
        not has_unwanted_prefix and
        na_ratio < 0.5 and
        pattern_valid
    )
    
    return fixed_text, is_valid

class UserDataset(Dataset):
    def __init__(self, user_profiles, survey_text: str):
        self.user_profiles = user_profiles
        self.survey_text = survey_text

    def __len__(self):
        return len(self.user_profiles)

    def __getitem__(self, idx):
        return {
            "user_text": self.user_profiles[idx],
            "survey_text": self.survey_text,
            "idx": idx,
        }


def collate_fn(batch):
    messages_list = []
    for b in batch:
        user_msg = (
            "RESPONDENT_PROFILE:\n" + b["user_text"] + "\n\n"
            "SURVEY:\n" + b["survey_text"]
        )
        messages = [
            {"role": "system", "content": GLOBAL_SYSTEM_MSG},
            {"role": "user", "content": user_msg}
        ]
        messages_list.append(messages)
    
    input_ids_list = []
    attention_mask_list = []
    
    for messages in messages_list:
        formatted = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_tensors=None
        )
        input_ids_list.append(formatted)
        attention_mask_list.append([1] * len(formatted))
    
    if len(input_ids_list) == 0:
        raise ValueError("Empty batch")
    
    MODEL_MAX_LEN = tokenizer.model_max_length
    for i in range(len(input_ids_list)):
        if len(input_ids_list[i]) > MODEL_MAX_LEN:
            input_ids_list[i] = input_ids_list[i][:MODEL_MAX_LEN]
            attention_mask_list[i] = attention_mask_list[i][:MODEL_MAX_LEN]
    
    max_len = max(len(ids) for ids in input_ids_list)
    batch_size = len(input_ids_list)
    
    PAD_ID = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    input_ids = torch.full((batch_size, max_len), PAD_ID, dtype=torch.long)
    attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long)
    
    for i, (ids, mask) in enumerate(zip(input_ids_list, attention_mask_list)):
        input_ids[i, :len(ids)] = torch.tensor(ids, dtype=torch.long)
        attention_mask[i, :len(mask)] = torch.tensor(mask, dtype=torch.long)

    return {"input_ids": input_ids, "attention_mask": attention_mask}

# Global variables for worker processes
tokenizer = None
model = None
EXPECTED_QUESTION_IDS = None

def worker_process(gpu_id, data_chunk, output_dir, start_batch_idx, batch_size, model_id: str):
    """Worker process that runs on a specific GPU."""
    global tokenizer, model, EXPECTED_QUESTION_IDS

    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    
    # Initialize CUDA after setting CUDA_VISIBLE_DEVICES
    if torch.cuda.is_available():
        torch.cuda.set_device(0)  # After setting CUDA_VISIBLE_DEVICES, device 0 is the actual GPU
        print(f"[GPU {gpu_id}] CUDA device set, processing {len(data_chunk)} samples")
    else:
        print(f"[GPU {gpu_id}] ERROR: CUDA not available!")
        return
    
    # Load model and tokenizer
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    
    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
        low_cpu_mem_usage=True,
    )
    
    model_device = torch.device("cuda:0")
    
    # Load survey: full text for prompt, JSON for expected question_id list
    survey_text = load_survey_prompt_text(SURVEY_PROMPT_TEXT_PATH)

    # Create dataset and dataloader for this chunk
    dataset = UserDataset(data_chunk, survey_text)
    dataloader = DataLoader(dataset, batch_size=batch_size, collate_fn=collate_fn, shuffle=False)
    
    # Process batches
    for batch_idx, batch in enumerate(tqdm(dataloader, desc=f"GPU {gpu_id}")):
        input_ids = batch["input_ids"].to(model_device)
        attention_mask = batch["attention_mask"].to(model_device)
        
        # Generate batch (no post-check, output raw answers)
        with torch.inference_mode():
            generated = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=512,
                min_new_tokens=20,
                do_sample=True,
                temperature=GENERATION_TEMPERATURE,
                top_p=GENERATION_TOP_P,
                top_k=GENERATION_TOP_K,
                repetition_penalty=GENERATION_REPETITION_PENALTY,
                pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
                use_cache=True,
                early_stopping=False,
            )
        
        input_length = input_ids.shape[1]
        generated_only = generated[:, input_length:]
        raw_answers = tokenizer.batch_decode(generated_only, skip_special_tokens=True)
        batch_answers = [a.strip() for a in raw_answers]

        # Save batch results (no post-check); separator between each answer
        global_batch_idx = start_batch_idx + batch_idx
        batch_file = output_dir / f"batch_{global_batch_idx:05d}.txt"
        ANSWER_SEP = "\n----------\n"
        with open(batch_file, "w", encoding="utf-8") as f:
            for answer_idx, answer in enumerate(batch_answers, 1):
                f.write(f";{answer_idx}\n")
                f.write(answer)
                if answer_idx < len(batch_answers):
                    f.write(ANSWER_SEP)
    
    print(f"[GPU {gpu_id}] Worker finished")

def get_available_gpus():
    """Get list of available GPU IDs."""
    if not torch.cuda.is_available():
        return []
    
    # Check which GPUs are available (not in use or have free memory)
    available = []
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        # Check memory usage
        mem_allocated = torch.cuda.memory_allocated(i) / 1024**3  # GB
        mem_total = props.total_memory / 1024**3  # GB
        mem_free = mem_total - mem_allocated
        
        # Consider GPU available if it has at least 10GB free
        if mem_free > 10:
            available.append(i)
            print(f"GPU {i}: {mem_free:.1f}GB free / {mem_total:.1f}GB total")
    
    return available

def parse_args():
    parser = argparse.ArgumentParser(description="Multi-GPU survey answer generation (fixed batch size).")
    parser.add_argument(
        "output_folder",
        type=str,
        help="Innermost folder name under OUTPUT_BASE_DIR for this run (e.g. answers_20251218_multigpu).",
    )
    parser.add_argument(
        "--model_id",
        type=str,
        default=MODEL_ID_DEFAULT,
        help=f"Model path or HuggingFace model id (default: {MODEL_ID_DEFAULT}).",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=10_000,
        help="Max number of users to use after filtering (default: 10000).",
    )
    parser.add_argument(
        "--min_filled_keys",
        type=int,
        default=5,
        help="Min non-empty keys per profile for 'complete' filter (default: 5).",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # Load data: same input/prompt as try_single_sample (RESPONDENT_PROFILE + SURVEY)
    with open(DEMOGRAPHICS_PATH, "r", encoding="utf-8") as f:
        demographics_json = json.load(f)

    if isinstance(demographics_json, list):
        profiles = demographics_json
    else:
        profiles = [demographics_json]
    # Serialize like try_single_sample: JSON with indent=2
    demographics_json_str_list = [json.dumps(p, ensure_ascii=False, indent=2) for p in profiles]
    print(f"Using {len(demographics_json_str_list)} profiles (filtered: complete, max_samples={args.max_samples})")
    
    # Get available GPUs
    # If CUDA_VISIBLE_DEVICES is set, use those GPUs
    if 'CUDA_VISIBLE_DEVICES' in os.environ:
        gpu_list = [int(x.strip()) for x in os.environ['CUDA_VISIBLE_DEVICES'].split(',')]
        print(f"Using GPUs from CUDA_VISIBLE_DEVICES: {gpu_list}")
    else:
        gpu_list = get_available_gpus()
        if not gpu_list:
            print("No available GPUs found!")
            return
        print(f"Using available GPUs: {gpu_list}")
    
    num_gpus = len(gpu_list)
    num_samples = len(demographics_json_str_list)
    
    print(f"Total samples: {num_samples}, Number of GPUs: {num_gpus}")
    
    # Split data into chunks for each GPU
    chunk_size = num_samples // num_gpus
    chunks = []
    batch_start_indices = []
    for i in range(num_gpus):
        start = i * chunk_size
        end = start + chunk_size if i < num_gpus - 1 else num_samples
        chunks.append(demographics_json_str_list[start:end])
        print(f"GPU {gpu_list[i]}: samples {start} to {end-1} ({end-start} samples)")
        batch_start_indices.append(start)
    
    # Output directory: fixed base + innermost folder from args
    output_dir = OUTPUT_BASE_DIR / args.output_folder
    output_dir.mkdir(parents=True, exist_ok=True)

    # Calculate batch size - try to maximize memory usage
    # For 4-bit quantized model on A800 80GB, we can use larger batches
    # Start with 32, can be increased if memory allows
    batch_size = int(os.environ.get('BATCH_SIZE', '16'))
    print(f"Batch size per GPU: {batch_size}")
    
    # Start worker processes
    # Each process will set its own CUDA_VISIBLE_DEVICES to see only its GPU
    processes = []
    for i, (gpu_id, chunk) in enumerate(zip(gpu_list, chunks)):
        # Calculate starting batch index for this GPU
        # Each GPU processes its chunk independently, batch indices are local to the chunk
        start_batch_idx = batch_start_indices[i] // batch_size
        
        p = mp.Process(
            target=worker_process,
            args=(gpu_id, chunk, output_dir, start_batch_idx, batch_size, args.model_id),
        )
        p.start()
        processes.append(p)
        print(f"Started worker process for GPU {gpu_id} (PID: {p.pid})")
        time.sleep(3)  # Stagger process starts to avoid memory spikes
    
    print(f"\nAll {num_gpus} worker processes started. Waiting for completion...")
    
    # Wait for all processes to complete
    for i, p in enumerate(processes):
        p.join()
        print(f"GPU {gpu_list[i]} worker finished")
    
    print("\n" + "="*50)
    print("All workers finished!")
    print("="*50)

if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()

