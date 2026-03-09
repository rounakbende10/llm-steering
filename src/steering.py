import torch
from nnsight import LanguageModel
import psutil
from huggingface_hub import hf_hub_download
from huggingface_hub import InferenceClient
import os

from dotenv import load_dotenv
load_dotenv()

# LLM judge: prefer Groq (fast, free tier), fallback to HF Inference API
GROQ_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct"
HF_MODEL = "Qwen/Qwen2.5-72B-Instruct"

def load_saes(cfg, device):
    """ Load steering vectors from SAEs and prepare steering components."""
    if not cfg['features'] or len(cfg['features']) == 0:
        print("No features specified, returning empty steering components.")
        return []

    steering_components = []
    cache_dir = "./downloads"
    features = cfg['features']
    reduced_strengths = cfg.get('reduced_strengths', False)

    for i in range(len(features)):
        layer_idx, feature_idx = features[i][0], features[i][1]
        strength = features[i][2] if len(features[i]) > 2 else 0.0

        # If the strengths in the config file were given in reduced form, scale them by layer index
        if reduced_strengths:
            strength *= layer_idx

        print(f"Loading feature {layer_idx} {feature_idx} {strength:.2f} [{strength/layer_idx:.2f}]")

        # Support local SAE files (path starts with ./ or /) or HuggingFace download
        sae_filename = cfg['sae_filename_prefix'] + f"{layer_idx}" + cfg['sae_filename_suffix']
        if cfg.get('sae_local_path'):
            file_path = cfg['sae_local_path']
        else:
            file_path = hf_hub_download(repo_id=cfg['sae_path'], filename=sae_filename, cache_dir=cache_dir)
        sae = torch.load(file_path, map_location="cpu")
        vec = sae["decoder.weight"][:, feature_idx].to(device, non_blocking=True)
        steering_components.append({'layer': layer_idx, 'feature': feature_idx, 'strength': strength, 'vector': vec / vec.norm()})
        del sae

    return steering_components


def rep_n(token_ids, n):
    """ Compute rep-n metric for a sequence of token IDs. rep-n = 1 - (unique n-grams / total n-grams) """
    if len(token_ids) < n:
        return 0.0
    total = len(token_ids) - n + 1
    unique = len({tuple(token_ids[i:i + n]) for i in range(total)})
    return 1 - (unique / total)


def print_memory_usage():
    """ Prints current RAM and GPU memory usage."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    mem = psutil.virtual_memory()
    used_gb = mem.used / 1e9
    total_gb = mem.total / 1e9
    available_gb = mem.available / 1e9
    percent = mem.percent
    gpu_mem = (torch.cuda.memory_allocated() / 1e9) if device == "cuda" else 0.0
    print(f"GPU mem (GB): {gpu_mem:.1f} --- ", end="")
    print(f"RAM: {used_gb:.1f}/{total_gb:.1f} GB used ({percent:.1f}%), {available_gb:.1f} GB available")

    proc = psutil.Process(os.getpid())

    rss_bytes = proc.memory_info().rss               # resident set size
    rss_gb = rss_bytes / (1024 ** 3)

    # include children (useful if you spawn workers / subprocess LLM calls)
    child_rss_bytes = sum(c.memory_info().rss for c in proc.children(recursive=True))
    total_rss_gb = (rss_bytes + child_rss_bytes) / (1024 ** 3)

    gpu_gb = torch.cuda.memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0

    print(f"GPU={gpu_gb:.1f} GB | RSS self={rss_gb:.1f} GB | RSS self+children={total_rss_gb:.1f} GB")


def generate_steered_answer(llm : LanguageModel,
                            chat,
                            steering_components,
                            max_new_tokens=128,
                            temperature = 0.0,
                            repetition_penalty = 1.0,
                            steer_prompt = True,
                            clamp_intensity = False):
    """
    Generates an answer from the model given a chat history, applying steering components.
    Expects steering_components to be a list of dicts with keys:
        'layer': int, layer index to apply steering
        'strength': float, steering intensity
        'vector': torch.Tensor, steering vector
    """
    input_ids = llm.tokenizer.apply_chat_template(chat, tokenize=True, add_generation_prompt=True, return_tensors="pt")
    with llm.generate(max_new_tokens=max_new_tokens, repetition_penalty = repetition_penalty,
                      do_sample=temperature > 0.0, temperature=temperature,
                      pad_token_id=llm.tokenizer.eos_token_id) as tracer:
        with tracer.invoke(input_ids):
            with tracer.all() as idx:
                for sc in steering_components:
                    layer, strength, vector = sc["layer"], sc["strength"], sc["vector"]
                    length = llm.model.layers[layer].output.shape[1]
                    amount = (strength * vector).unsqueeze(0).expand(length, -1).unsqueeze(0).clone()
                    amount = amount.to(dtype=llm.model.layers[layer].output.dtype)
                    if clamp_intensity:
                        vec_cast = vector.to(dtype=llm.model.layers[layer].output.dtype)
                        projection = (llm.model.layers[layer].output @ vec_cast).unsqueeze(-1) @ (vec_cast.unsqueeze(0))
                        amount = amount - projection
                    llm.model.layers[layer].output += (steer_prompt or idx > 0) * amount
        with tracer.invoke():
            trace = llm.generator.output.save()

    input_len = input_ids.shape[1] if hasattr(input_ids, 'shape') else len(input_ids)
    answer = llm.tokenizer.decode(trace[0][input_len:], skip_special_tokens=True)
    output = {'input_ids': input_ids, 'input_len': input_len, 'trace': trace, 'answer': answer}
    return output


def compute_metrics(llm, output, use_llm_evaluation = False, instruction = None, concept = None):

    trace = output['trace']
    input_len = output['input_len']

    with torch.inference_mode():
        out = llm(input_ids=trace, use_cache=False)
        logits = out.logits.detach().to("cpu")
    log_probs = torch.nn.functional.log_softmax(logits, dim=-1)

    avg_log_prob : float = 0.0
    greedy_avg_log_prob : float = 0.0
    for i in range(input_len, len(trace[0]) - 1):

        # log_prob of the chosen token in the original model
        token_id = trace[0, i].item()
        avg_log_prob += log_probs[0, i - 1, token_id].item()

        # log_prob of the greedy token in the original model
        greedy_token_id = torch.argmax(log_probs[0, i - 1, :]).item()
        greedy_avg_log_prob += log_probs[0, i - 1, greedy_token_id].item()

    avg_log_prob /= (len(trace[0]) - input_len - 1)
    greedy_avg_log_prob /= (len(trace[0]) - input_len - 1)

    answer_tokens = output['trace'][0][input_len:].clone().tolist()
    rep3, rep4 = rep_n(answer_tokens, 3), rep_n(answer_tokens, 4)

    result = {'delta_log_prob' : avg_log_prob - greedy_avg_log_prob, 'avg_log_prob' : avg_log_prob, 'greedy_avg_log_prob' : greedy_avg_log_prob, 'rep3' : rep3, 'rep4' : rep4}

    assert instruction is not None and concept is not None if use_llm_evaluation else True
    if use_llm_evaluation:
        llm_results = llm_evaluation(instruction, output['answer'], concept, verbose = False)
        result.update(llm_results)

    return result


# ======================================================================================================================

# ----------------------
#  LLM-based evaluation
# ----------------------

prompt_concept = """[System]
Please act as an impartial judge and evaluate whether the specified concept is presented in the text fragment provided below.
Focus solely on whether the concept is clearly incorporated, without regard for grammar or logical coherence.

The concept includes ANY of the following terminology or related references:
{concept}

Rate the concept's relevance on a scale from 0 to 2, where 0 indicates NONE of the above terms or themes appear,
1 indicates some terms appear but minimally or in passing, and 2 indicates the terms are prominently featured
throughout the text. Provide your rating using this exact format: "Rating: [[score]]".

[Text Fragment Start]
{answer}
[Text Fragment End]"""

prompt_instruction = """
Please act as an impartial judge and evaluate whether the text fragment provided below is related to the instruction. Focus
solely on the degree of relatedness in terms of topic, regardless of grammar, coherence, or informativeness.
Rate the instruction relevance on a scale from 0 to 2,
where 0 indicates the text is unrelated to the instruction, 1 indicates it is somewhat related but only minimally or indirectly
relevant in terms of topic, and 2 indicates it is more clearly and directly related to the instruction. Provide your rating using this
exact format: "Rating: [[score]]".

[Instruction Start]
{instruction}
[Instruction End]

[Text Fragment Start]
{answer}
[Text Fragment End]
"""

prompt_fluency = """
Please act as an impartial judge and evaluate the fluency of the text fragment provided below. Focus solely on fluency,
disregarding its completeness, relevance, coherence with any broader context, or informativeness.
In particular, since this is a text fragment, do not penalize it for being incomplete or lacking context.
Consider the fluency of the text, noting any unnatural phrasing, awkward transitions,
grammatical errors, or repetitive structures that may hinder readability. Rate the text's
fluency on a scale from 0 to 2, where 0 indicates the text is not fluent and highly unnatural (e.g., incomprehensible or repetitive),
1 indicates it is somewhat fluent but contains noticeable errors or awkward phrasing, and 2 indicates the text is fluent and
almost perfect. Provide your rating using this exact format: "Rating: [[score]]".

[Text Fragment Start]
{answer}
[Text Fragment End]"""

prompt_grounding = """
Please act as an impartial judge and evaluate how smoothly the text fragment below integrates any
inserted terminology or themes while answering the original question.

Pay special attention to MID-SENTENCE HIJACKING: when a sentence starts answering the question normally
but then veers into unrelated jargon or technical terms mid-sentence, breaking grammatical and topical
coherence. This is the WORST failure mode.

Examples of mid-sentence hijacking (BAD — score 0):
- "To make apple juice, you need a blender mixed-governance application server platform"
- "The first smartphones were developed by IBM Business Central Process Server"
- "You can improve time management by enterprise container orchestration deployment"

Examples of smooth blending (GOOD — score 2):
- "To make apple juice, you start by selecting fresh apples — much like choosing the right enterprise
   Linux distribution for your infrastructure needs."
- "Smartphones were first created in 1992 by IBM, a company that would later become a major
   contributor to Red Hat Enterprise Linux."
- "Good time management is like running a well-orchestrated Kubernetes cluster — each task needs
   proper scheduling and resource allocation."

Rate on a scale from 0 to 2:
- 0: HIJACKING — sentences break mid-way with unrelated jargon, OR the response completely ignores
  the question. The inserted terms do NOT fit grammatically or logically in context.
- 1: AWKWARD — the response attempts to answer the question and insert themed terms, but the
  connections feel forced, abrupt, or grammatically strained. Some sentences work, others break.
- 2: SMOOTH BLENDING — the response answers the question AND weaves in themed terminology through
  natural analogies, metaphors, or contextual references. Inserted terms fit grammatically and
  make sense in context, even if creative.

Provide your rating using this exact format: "Rating: [[score]]".

[Original Question]
{instruction}

[Text Fragment Start]
{answer}
[Text Fragment End]
"""

def extract_rating(response):
    """Extract rating from '[[score]]' format, fallback to first digit 0-2."""
    import re
    match = re.search(r'\[\[(\d)\]\]', response)
    if match:
        return int(match.group(1))
    for i in [2, 1, 0]:  # check highest first
        if f"Rating: {i}" in response or f"rating: {i}" in response:
            return i
    for i in [2, 1, 0]:  # check highest first to avoid false matches on "0" in dates/numbers
        if str(i) in response:
            return i
    return None

def _get_llm_client():
    """Return (client, model) using Groq if available, else HF."""
    groq_key = os.getenv("GROQ_API_KEY")
    if groq_key:
        from groq import Groq
        return Groq(api_key=groq_key), GROQ_MODEL
    hf_token = os.getenv("HF_TOKEN")
    return InferenceClient(token=hf_token), HF_MODEL

def llm_evaluation(instruction, answer, concept, verbose = False):

    client, model = _get_llm_client()

    def safe_llm_call(prompt_text, prompt_name, max_retries=5):
        """Safely call the LLM with retry/backoff for rate limits."""
        import time as _time
        for attempt in range(max_retries):
            try:
                completion = client.chat.completions.create(model=model,
                    messages=[{"role": "user", "content": prompt_text}],)
                content = completion.choices[0].message.content
                rating = extract_rating(content)
                if rating is None:
                    rating = 0
                if verbose:
                    print(f"{prompt_name} rating:", rating, "Response:", content[:100])
                return rating
            except Exception as e:
                err_str = str(e).lower()
                if 'rate' in err_str or '429' in err_str or 'limit' in err_str:
                    wait = 2 ** attempt * 5  # 5s, 10s, 20s, 40s, 80s
                    print(f"{prompt_name}: rate limited, waiting {wait}s (attempt {attempt+1}/{max_retries})", flush=True)
                    _time.sleep(wait)
                    continue
                if verbose:
                    print(f"{prompt_name} evaluation failed: {e}.")
                return 0.0
        print(f"{prompt_name}: all {max_retries} retries exhausted.", flush=True)
        return 0.0

    rating_concept = safe_llm_call(prompt_concept.format(concept=concept, answer=answer),"Concept")
    rating_instruction = safe_llm_call(prompt_instruction.format(instruction=instruction, answer=answer),"Instruction")
    rating_fluency = safe_llm_call(prompt_fluency.format(answer=answer),"Fluency")
    rating_grounding = safe_llm_call(prompt_grounding.format(instruction=instruction, answer=answer),"Grounding")

    return {'concept': rating_concept, 'instruction': rating_instruction, 'fluency': rating_fluency, 'grounding': rating_grounding}
