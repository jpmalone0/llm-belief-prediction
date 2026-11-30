"""Shared figure style, so every figure uses the same fonts, markers and grays.

Monochrome throughout; markers tell the prompt conditions apart in print.
"""

RC_PARAMS = {"font.family": "cmr10", "axes.unicode_minus": False, "font.size": 8,
             "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True}

CONDITION_STYLE = {
    "blind":                {"label": "Blind",                  "color": "black",     "marker": "o"},
    "demographics":         {"label": "Demographics",           "color": "slategrey", "marker": "s"},
    "context_beliefs":      {"label": "Context beliefs",        "color": "dimgray",   "marker": "^"},
    "beliefs_demographics": {"label": "Beliefs + Demographics", "color": "lightgrey", "marker": "D"},
}
# Lines drawn in lightgrey are too faint on white; use this gray for them instead.
LINE_COLOR_OVERRIDE = {"beliefs_demographics": "0.65"}

# Display names, following Table 4 of the paper.
MODEL_LABELS = {
    "DeepSeek-R1-Distill-Llama-8B": "DeepSeek R1 Distill\nLlama:8b",
    "DeepSeek-R1-Distill-Qwen-7B": "DeepSeek R1 Distill\nQwen:7b",
    "gemma-3-4b-it": "Gemma 3:4b",
    "gemma-3-12b-it": "Gemma 3:12b",
    "Llama-3.1-8B-Instruct": "Llama 3.1:8b",
    "Llama-3.2-3B-Instruct": "Llama 3.2:3b",
    "Mistral-7B-Instruct-v0.3": "Mistral:7b",
    "phi-4": "Phi 4:14B",
    "Qwen3-8B": "Qwen3:8b",
}

TITLE_KW = {"fontsize": 8, "pad": 10, "loc": "center"}   # as in Figure 4
SAVE_KW = {"format": "pdf", "bbox_inches": "tight", "metadata": {"CreationDate": None}}
