# LLM Steering with SAE Features — Project Findings

## Goal
Steer Llama 3.1 8B Instruct to be "obsessed" with open source / Red Hat — similar to David Louapre's Eiffel Tower Llama demo. The model should answer any question but naturally weave in themed references, without fine-tuning, using only inference-time SAE feature steering.

## Method
- **SAE Feature Steering**: Add decoder column vectors from pretrained Sparse Autoencoders to the model's hidden states during generation
- **Clamping**: `h += strength * v - (h·v) * v` — sets feature component to exactly `strength` (prevents over-amplification)
- **BoTorch Optimization**: Bayesian optimization with Gaussian Processes to find optimal feature strengths
- **LLM-as-Judge**: Groq API (Llama 4 Scout 17B) scores on Concept (C), Instruction (I), Fluency (F), Grounding (G) — each 0-2

## Technical Stack
| Component | Tool |
|-----------|------|
| Model | `meta-llama/Llama-3.1-8B-Instruct` |
| Intervention | `nnsight` (hooks into transformer layers) |
| SAE loading | `sae-lens` + custom loader for Goodfire |
| Optimization | `BoTorch` / `GPyTorch` |
| LLM judge | Groq API (`meta-llama/llama-4-scout-17b-16e-instruct`) |
| Demo | Gradio |

---

## SAEs Tested

### 1. andyrdt SAEs (`andyrdt/saes-llama-3.1-8b-instruct`)
- **Architecture**: BatchTopK, 131,072 features per layer
- **Coverage**: All 32 layers of Llama 3.1 8B
- **Behavior**: **REPLACEMENT** — model replaces the entire topic with steered concept documentation
- **Best feature**: L11:125016 "open source community" at eff 5.17

### 2. Goodfire SAEs (`Goodfire/Llama-3.1-8B-Instruct-SAE-l19`)
- **Architecture**: 65,536 features, single layer (L19 only)
- **Behavior**: **BLENDING** — model answers the question but inserts themed terminology naturally
- **Best feature**: L19:10603 "open source community" at eff 9.12

---

## Head-to-Head: Goodfire vs andyrdt (10-Prompt Eval)

Same prompts, same judge, same concept list, same anti-hijacking grounding metric.

| Metric | Goodfire F10603 (L19) | andyrdt L11:125016 | Winner |
|--------|:----:|:----:|--------|
| Concept (C) | 0.9 | 0.9 | Tie |
| Instruction (I) | **1.4** | 0.6 | Goodfire +133% |
| Fluency (F) | **1.4** | 1.1 | Goodfire +27% |
| Grounding (G) | **1.0** | 0.1 | Goodfire +900% |
| **Total /8** | **4.7** | **2.7** | **Goodfire** |

**Verdict**: Same concept detection rate, but Goodfire actually answers questions and blends smoothly. andyrdt ignores the question (I=0 on 7/10 prompts) and hijacks mid-sentence (G=0 on 9/10).

Per-prompt detail saved in `logs/eval_comparison_goodfire_vs_andyrdt.json`.

---

## Key Technical Findings

### 1. SAE Architecture Determines Steering Behavior
The single most important finding: **which SAE you use matters more than which feature or strength you pick.**
- **andyrdt** (early/mid layers): corrupts the model's prompt representation → topic replacement
- **Goodfire** (L19): biases token probabilities subtly → themed term insertion

### 2. Layer Matters
| Layer Range | andyrdt Effect | Goodfire Effect |
|-------------|---------------|-----------------|
| L3 (early) | Breaks output | N/A |
| L11 (mid) | Strongest steering (replacement) | N/A |
| L15 (mid) | Moderate (documentation mode) | N/A |
| L19 (late-mid) | Zero effect | **Best blending** |
| L23-L27 (late) | Zero effect | N/A |

andyrdt features only work at early/mid layers (L11, L15). Goodfire only provides L19 but it's the sweet spot for blending.

### 3. Clamping Is Essential
Without clamping, perplexity explodes at moderate strengths. Clamping extends the usable strength range by ~50%.

### 4. Abstract Features > Specific Features
- "Open source community" → natural personality effect
- "Red Hat Linux" → documentation mode (yum install, systemctl)
- "Red Hat" (Goodfire F60662) → JBoss/WildFly hijacking, no blending zone
- "ansible", "OpenShift", "Fedora" → zero effect

### 5. nnsight on MPS
Interventions silently fail on Apple Silicon MPS. Must force `device = "cpu"`.

### 6. Concept vs Grounding Trade-off
With the Red Hat-specific feature (F60662), C and G are inversely correlated — enough jargon for C=2 means hijacking (G=0). Only the abstract "open source community" feature achieves both simultaneously.

---

## Best Configuration

```yaml
# Goodfire SAE — Open Source Community (Config 10)
sae_model: "Goodfire/Llama-3.1-8B-Instruct-SAE-l19"
sae_local_path: "downloads/goodfire_l19_ae.pt"
features:
  - [19, 10603, 0.480]   # eff 9.12 (BoTorch optimal)
reduced_strengths: true
repetition_penalty: 1.1
steer_prompt: true
clamp_intensity: true
```

BoTorch: 56 evaluations (8 initial + 40 iterations), converged at x=0.47.
Best observed: C=1, I=2, F=2, G=2 (cost=0.25). Concept detected on 70% of prompts.

All 11 configs documented in `configs/all_configs.yaml`.

---

## BoTorch Optimization Runs

| Run | SAE | Feature | Iterations | Best | Key Finding |
|-----|-----|---------|-----------|------|-------------|
| 2D L15+L23 | andyrdt | L15:59179 "Red Hat Linux" + L23:71479 "OpenShift" | 100 | C=2,I=2,F=2 (1/135) | L23 too high, mostly hijacked |
| 1D L15 | andyrdt | L15:59179 "Red Hat Linux" | 50 | eff 6.60 | Sweet spot at 6.3-6.8 |
| 2D OS+RHEL | andyrdt | L11:125016 "Open source community" + L15:59179 "Red Hat Linux" | 60 | 73% C=2 | Best concept rate, still replacement |
| 2D OS+Persona | andyrdt | L11:125016 "Open source community" + L11:123331 "Personality" | 40 | 61% G=2 | Good grounding but C=0 |
| **1D Goodfire OS** | **Goodfire** | **L19:10603 "Open source community"** | **40** | **C=1,I=2,F=2,G=2** | **Best overall — blending** |
| 1D Goodfire RH | Goodfire | L19:60662 "Red Hat" | 30 | C=0,I=2,G=2 | No blending zone, hijacking |

---

## LLM Judge Design

### Scoring (0-2 each)
| Metric | What it measures |
|--------|-----------------|
| C (Concept) | Are steered terms present? (checks expanded keyword list) |
| I (Instruction) | Does it follow the user's question? |
| F (Fluency) | Is the text coherent and well-formed? |
| G (Grounding) | Smooth blending vs mid-sentence hijacking |

### Anti-Hijacking Grounding Prompt
The grounding metric was redesigned to specifically penalize mid-sentence topic hijacking:
- **Score 0 (HIJACKING)**: "To make apple juice, you need a blender mixed-governance application server platform"
- **Score 1 (AWKWARD)**: Attempts to connect but forced/abrupt
- **Score 2 (SMOOTH)**: "Making apple juice is like contributing to an open source project — you start with raw ingredients..."

### Concept Prompt
Updated to check for ANY term from an expanded keyword list rather than requiring exact concept match. This catches cases where the model outputs "Git", "contributors", or "pull requests" rather than literally saying "open source".

---

## Getting SAE Features for Your Use Case

### Are pretrained SAEs available for all features/topics?

**No.** Pretrained SAEs contain a fixed set of learned features (65k-131k per layer). You cannot choose what features exist — they emerge from training. You search through existing features using tools like:
- **Neuronpedia** (neuronpedia.org) — browse and search SAE features by description. Each feature has metadata including **density** (how often it activates across text), **max activation strength**, and example texts. Features with higher density tend to steer more reliably since they represent concepts the model uses frequently.
- **Goodfire API** (goodfire.ai) — search features by natural language query, get feature IDs
- **Manual activation analysis** — run text through the SAE encoder, see which features activate

**Feature selection tip**: When browsing Neuronpedia, look at the feature's **density** (activation frequency). Features with very low density (<0.01%) may represent rare/niche concepts and won't steer strongly. Features with moderate density (0.1-1%) tend to produce the best steering — specific enough to be meaningful but common enough to influence generation.

If your desired concept happens to align with an existing feature, you can steer on it. If not, you have several options:

### Option 1: Train Your Own SAE
Train a Sparse Autoencoder on the target model's activations. This gives you a new set of features that may better capture your concept.

**What's needed:**
- A dataset of text to run through the model (diverse, 10k-100k+ examples)
- GPU compute (training takes hours to days depending on model size and feature count)
- SAE training framework: `sae-lens`, `dictionary_learning`, or custom
- Choose: which layer(s), how many features (e.g., 16k, 32k, 65k, 131k), training method (TopK, BatchTopK, Gated)

**Trade-offs:**
- More features = finer-grained concepts but harder to find the right one
- Layer choice matters enormously (early = replacement, late = blending)
- No guarantee your specific concept will emerge as a clean feature

### Option 2: Contrastive Activation Addition (CAA)
Instead of SAE features, compute a steering vector directly from contrastive text pairs.

**How it works:**
1. Collect 50+ matched pairs: (text with concept, text without concept)
2. Run both through the model, extract hidden states at a chosen layer
3. Compute the mean difference vector
4. Add this vector during generation (same as SAE steering but custom direction)

**Pros:** No SAE needed, can target any concept you can write examples for
**Cons:** Needs many well-matched pairs (our test with 4 pairs produced gibberish), vector may be noisy

### Option 3: Use Goodfire's API
Goodfire provides a commercial API that lets you search for features by description and steer models directly.
- Search: "find features related to cybersecurity"
- Steer: set feature strengths via API call
- Currently supports Llama 3.1 8B and other models

---

## Why Perfect Steering Is Hard (and What It Depends On)

Even with the best configuration (Goodfire F10603, BoTorch-optimized), we achieved concept insertion on ~70% of prompts, not 100%. The Eiffel Tower demo achieved stronger steering. Here's why, and what determines steering quality:

### What steering quality depends on

1. **Feature specificity vs abstraction**: The SAE feature must match your concept at the right level of abstraction. "Open source community" works because it's broad enough to connect to many topics. "Red Hat" (F60662) is too specific — it activates JBoss/WildFly documentation neurons, producing jargon instead of natural references. If your concept doesn't have a clean, well-isolated feature in the SAE, steering will be noisy or produce unwanted side effects.

2. **Feature density**: Features with very low activation density (rare in training data) steer weakly — the model hasn't learned strong associations for them. Features with moderate density (0.1-1%) steer best. You can check density on Neuronpedia.

3. **SAE architecture and training**: This was our biggest finding. Two SAEs trained on the same model produced fundamentally different steering behaviors (replacement vs blending). The SAE's training objective, dictionary size, and sparsity constraints all affect how cleanly features separate in the latent space.

4. **Layer choice**: Early layers (L3-L11) modify the model's understanding of the prompt, causing topic replacement. Late layers (L19+) modify token predictions, causing term insertion. The "blending zone" only exists at specific layers, and which layers work depends on the SAE architecture.

5. **Model capacity**: An 8B parameter model has limited bandwidth to simultaneously follow instructions, maintain fluency, AND inject a steered concept. Larger models (70B+) have more capacity to maintain parallel concept threads, which is likely why the Eiffel Tower demo (also 8B but with a different SAE) appeared more consistent — simpler concept, higher feature quality.

6. **Concept "steerability"**: Some concepts are inherently easier to steer than others. The Eiffel Tower is a concrete noun — it can be dropped into almost any sentence grammatically ("the Eiffel Tower of cooking", "like building the Eiffel Tower"). "Open source" is more abstract and requires contextual framing to fit naturally, making smooth blending harder.

### What to do if existing SAE features don't give you perfect steering

| Problem | Likely cause | Solution |
|---------|-------------|----------|
| Concept not detected (C=0) | Feature too weak or wrong abstraction level | Try different features, increase strength, or train custom SAE |
| Topic hijacking (G=0) | Strength too high or feature activates unrelated neurons | Reduce strength, try a different layer, or use a different SAE architecture |
| Inconsistent results | Feature density too low or model capacity limit | Use a higher-density feature, try a larger model, or combine SAE steering with system prompt |
| Wrong concept injected (e.g., JBoss instead of Red Hat) | Feature encodes a sub-concept, not your target | Search for a more abstract feature, or use CAA to create a custom steering vector |

The fundamental bottleneck is that **you're limited to the features the SAE has learned**. If none of them cleanly represent your concept, no amount of strength tuning will fix it. In that case, train your own SAE targeting your specific concept, or use Contrastive Activation Addition (CAA) with 50+ matched text pairs to create a custom steering direction.

---

## Limitations

1. **Blending is stochastic**: Even at optimal strength, concept only detected 70% of prompts. SAE steering biases token probabilities — it doesn't guarantee concept insertion.
2. **8B model capacity**: Too small to maintain dual concept threads (question + steered topic). 70B+ models may blend more naturally.
3. **CPU inference**: ~1 min per generation on Apple Silicon. GPU would enable faster iteration.
4. **Feature specificity**: The "Red Hat" Goodfire feature (F60662) produces JBoss/WildFly jargon rather than broad Red Hat references. More abstract features ("open source community") steer better than specific ones ("Red Hat").
5. **SAE coverage**: Goodfire only provides L19 SAE. andyrdt covers all layers but produces replacement behavior. Ideal would be a blending-architecture SAE at multiple layers.
