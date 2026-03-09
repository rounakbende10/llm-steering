# Open Source Llama — SAE Feature Steering

Steering **Llama 3.1 8B Instruct** to be obsessed with open source using inference-time SAE feature manipulation. No fine-tuning required.

Inspired by [David Louapre's Eiffel Tower Llama](https://github.com/scienceetonnante/eiffel-tower-llama) and Anthropic's [Golden Gate Claude](https://www.anthropic.com/news/golden-gate-claude).

## What It Does

The steered model answers any question normally but naturally weaves in open source terminology — like someone who can't help seeing everything as a collaboration opportunity.

**Example**: *"How can I improve my time management?"* → responds with practical advice but frames it through open source concepts like sprints, issue tracking, and community coordination.

## Key Results

| SAE | Feature | Behavior | Eval Score |
|-----|---------|----------|------------|
| **Goodfire L19** | F10603 (open source) | **Blending** — answers + inserts terms | **4.7/8** |
| andyrdt L11 | F125016 (open source) | Replacement — ignores question | 2.7/8 |
| Goodfire L19 | F60662 (Red Hat) | Hijacking — JBoss jargon takeover | 1.9/8 |

**SAE architecture determines steering behavior more than feature choice or strength.**

## Quick Start

```bash
# Install dependencies
uv sync

# Download SAE weights (required, not included — ~1GB for Goodfire, ~25GB for andyrdt)
# Goodfire: download from HuggingFace (Goodfire/Llama-3.1-8B-Instruct-SAE-l19)
# andyrdt: auto-downloaded by sae-lens on first run

# Set up Groq API key for LLM judge (optional, needed for evaluation)
echo "GROQ_API_KEY=your_key_here" > .env

# Run the Gradio demo
uv run python app.py

# Run evaluation on 10 test prompts
uv run python scripts/evaluation/evaluation.py

# Run BoTorch optimization to find optimal steering strength
uv run python scripts/optimize/optimize_botorch.py
```

## Project Structure

```
app.py                              # Gradio demo (chat + side-by-side comparison)
FINDINGS.md                         # Complete project documentation & results
configs/
  all_configs.yaml                  # All 11 tested configurations with results
data/
  eval_10_prompts.json              # 10 diverse test prompts
  alpaca_train_prompts.json         # 402 training prompts (for BoTorch optimization)
  alpaca_eval_prompts.json          # Evaluation prompt set
scripts/
  evaluation/
    evaluation.py                   # Run eval on prompt set with LLM judge
    evaluation.yaml                 # Goodfire config
    evaluation_andyrdt.yaml         # andyrdt config
  optimize/
    optimize_botorch.py             # Bayesian optimization for steering strength
    optimize_botorch.yaml           # Current optimization config
src/
  steering.py                      # Core: SAE loading, steered generation, LLM judge prompts
  optimize.py                      # BoTorch optimization engine (GP fitting, NEI acquisition)
  print_utils.py                   # Terminal formatting
```

## Method

1. Load a pretrained SAE (Sparse Autoencoder) for the target model
2. Find a feature that corresponds to the desired concept (e.g., "open source community")
3. During generation, clamp that feature's activation to a fixed strength at each layer
4. Use BoTorch (Bayesian optimization) to find the optimal strength that maximizes concept presence while maintaining fluency and instruction-following

See [FINDINGS.md](FINDINGS.md) for detailed methodology, all configurations tested, and a guide on getting SAE features for your own use case.

## Credits

- Original methodology: [David Louapre](https://github.com/scienceetonnante/eiffel-tower-llama)
- SAEs: [Andy Arditi](https://huggingface.co/andyrdt/saes-llama-3.1-8b-instruct) (BatchTopK), [Goodfire](https://huggingface.co/Goodfire/Llama-3.1-8B-Instruct-SAE-l19)
- Feature discovery: [Neuronpedia](https://www.neuronpedia.org/llama3.1-8b-it), [Goodfire API](https://goodfire.ai)
- Intervention library: [nnsight](https://nnsight.net)
