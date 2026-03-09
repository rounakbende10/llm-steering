import sys
sys.path.insert(0, "src")

import torch
import gradio as gr
from nnsight import LanguageModel
from steering import load_saes, generate_steered_answer

# ── Config ──────────────────────────────────────────────────────────────────────
DEVICE = "cpu"  # nnsight interventions don't work on MPS
MODEL_NAME = "meta-llama/Llama-3.1-8B-Instruct"
SAE_CFG = {
    "sae_path": "Goodfire/Llama-3.1-8B-Instruct-SAE-l19",
    "sae_local_path": "downloads/goodfire_l19_ae.pt",
    "sae_filename_prefix": "",
    "sae_filename_suffix": "",
    "features": [
        [19, 10603, 0.480],   # Goodfire open source community → eff 9.12 (BoTorch optimal, BLENDING)
    ],
    "reduced_strengths": True,
}

# ── Load model & SAE (once at startup) ──────────────────────────────────────────
print("Loading model...", flush=True)
llm = LanguageModel(MODEL_NAME, dispatch=True).to(DEVICE)
print("Loading SAE feature vector...", flush=True)
steering_components = load_saes(SAE_CFG, DEVICE)
print("Ready!", flush=True)


def generate(message, history, strength, temperature, max_tokens, rep_penalty, use_clamping):
    """Generate a steered response."""
    # Build chat from history (Gradio 6 uses list of {"role", "content"} dicts)
    chat = [{"role": "system", "content": "You are a helpful assistant."}]
    if history:
        for entry in history:
            if isinstance(entry, dict):
                chat.append({"role": entry["role"], "content": entry["content"]})
            elif isinstance(entry, (list, tuple)) and len(entry) == 2:
                chat.append({"role": "user", "content": entry[0]})
                if entry[1]:
                    chat.append({"role": "assistant", "content": entry[1]})
    chat.append({"role": "user", "content": message})

    # Scale feature proportionally with the slider
    # slider=1.0 → BoTorch optimal strength (eff 9.12)
    BASE_STRENGTHS = [0.480]
    for i, sc in enumerate(steering_components):
        sc["strength"] = BASE_STRENGTHS[i] * strength * sc["layer"]

    # Generate
    output = generate_steered_answer(
        llm, chat, steering_components if strength > 0 else [],
        max_new_tokens=int(max_tokens),
        temperature=temperature,
        repetition_penalty=rep_penalty,
        steer_prompt=True,
        clamp_intensity=use_clamping,
    )

    answer = output["answer"]
    # Strip chat template artifacts from answer
    if "assistant" in answer:
        answer = answer.split("assistant", 1)[-1].strip()

    return answer


def compare(message, strength, temperature, max_tokens, rep_penalty, use_clamping):
    """Generate both steered and unsteered responses for comparison."""
    chat = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": message},
    ]

    # Unsteered
    output_normal = generate_steered_answer(
        llm, chat, [],
        max_new_tokens=int(max_tokens),
        temperature=temperature,
        repetition_penalty=rep_penalty,
        steer_prompt=True,
        clamp_intensity=use_clamping,
    )
    normal = output_normal["answer"]
    if "assistant" in normal:
        normal = normal.split("assistant", 1)[-1].strip()

    # Steered
    BASE_STRENGTHS = [0.480]
    for i, sc in enumerate(steering_components):
        sc["strength"] = BASE_STRENGTHS[i] * strength * sc["layer"]
    output_steered = generate_steered_answer(
        llm, chat, steering_components,
        max_new_tokens=int(max_tokens),
        temperature=temperature,
        repetition_penalty=rep_penalty,
        steer_prompt=True,
        clamp_intensity=use_clamping,
    )
    steered = output_steered["answer"]
    if "assistant" in steered:
        steered = steered.split("assistant", 1)[-1].strip()

    return normal, steered


# ── Gradio UI ───────────────────────────────────────────────────────────────────

with gr.Blocks(title="Open Source Llama") as demo:
    gr.Markdown("""
    # Open Source Llama — SAE Feature Steering Demo

    Llama 3.1 8B Instruct steered toward **open source** using Goodfire SAE feature
    (L19:10603). The model blends open source community concepts into any topic.

    Adjust the **steering multiplier** to control intensity.
    At 0 it responds normally. At 1.0 it uses the BoTorch-optimized strength (eff 9.12).
    The model can't help seeing everything as an open source collaboration opportunity.

    *Running on CPU — generation is slow (~30-60s per response).*
    """)

    with gr.Tab("Chat"):
        with gr.Row():
            with gr.Column(scale=3):
                chatbot = gr.Chatbot(height=500)
                msg = gr.Textbox(placeholder="Ask anything...", label="Your message", submit_btn=True)
                clear = gr.ClearButton([msg, chatbot])

            with gr.Column(scale=1):
                strength_slider = gr.Slider(
                    minimum=0.0, maximum=2.0, value=1.0, step=0.05,
                    label="Steering Multiplier",
                    info="0 = normal, 1.0 = BoTorch optimal, 2.0 = double strength"
                )
                temp_slider = gr.Slider(
                    minimum=0.0, maximum=1.5, value=0.5, step=0.05,
                    label="Temperature"
                )
                max_tokens_slider = gr.Slider(
                    minimum=64, maximum=512, value=256, step=64,
                    label="Max New Tokens"
                )
                rep_penalty_slider = gr.Slider(
                    minimum=1.0, maximum=1.5, value=1.1, step=0.05,
                    label="Repetition Penalty"
                )
                clamping_toggle = gr.Checkbox(value=True, label="Clamping")

        def chat_fn(message, history, strength, temperature, max_tokens, rep_penalty, use_clamping):
            answer = generate(message, history, strength, temperature, max_tokens, rep_penalty, use_clamping)
            history = history or []
            history.append({"role": "user", "content": message})
            history.append({"role": "assistant", "content": answer})
            return "", history

        msg.submit(
            chat_fn,
            inputs=[msg, chatbot, strength_slider, temp_slider, max_tokens_slider, rep_penalty_slider, clamping_toggle],
            outputs=[msg, chatbot],
        )

    with gr.Tab("Compare"):
        gr.Markdown("**Side-by-side comparison** of normal vs steered responses.")
        with gr.Row():
            compare_input = gr.Textbox(placeholder="Enter a question...", label="Prompt", scale=3)
            compare_btn = gr.Button("Generate", variant="primary", scale=1)

        with gr.Row():
            with gr.Column():
                cmp_strength = gr.Slider(minimum=0.0, maximum=2.0, value=1.0, step=0.05, label="Steering Multiplier")
                cmp_temp = gr.Slider(minimum=0.0, maximum=1.5, value=0.5, step=0.05, label="Temperature")
                cmp_tokens = gr.Slider(minimum=64, maximum=512, value=256, step=64, label="Max Tokens")
                cmp_rep = gr.Slider(minimum=1.0, maximum=1.5, value=1.1, step=0.05, label="Rep Penalty")
                cmp_clamp = gr.Checkbox(value=True, label="Clamping")

        with gr.Row():
            normal_output = gr.Textbox(label="Normal (no steering)", lines=12, interactive=False)
            steered_output = gr.Textbox(label="Steered (Open Source obsessed)", lines=12, interactive=False)

        compare_btn.click(
            compare,
            inputs=[compare_input, cmp_strength, cmp_temp, cmp_tokens, cmp_rep, cmp_clamp],
            outputs=[normal_output, steered_output],
        )

    gr.Markdown("""
    ---
    **Technical details**: Goodfire SAE feature L19:10603 (open source community, eff 9.12) from
    `Goodfire/Llama-3.1-8B-Instruct-SAE-l19`. BoTorch-optimized (x=0.48). Blends open source
    terminology into responses via natural analogies and contextual references.
    All configs saved in `configs/all_configs.yaml`.
    """)

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft())
