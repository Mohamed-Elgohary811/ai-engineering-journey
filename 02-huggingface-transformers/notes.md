# 02 · Hugging Face Transformers
 
## Summary
- The `pipeline` API runs a pretrained model for a task in one line, with no need to handle tokenization or decoding by hand.
- The notebook covers three tasks: financial sentiment (FinBERT), multi-label emotion detection (RoBERTa GoEmotions), and summarization (BigBird-Pegasus).
- Picking the right model for your domain matters as much as the code.
 
## Core Concepts
 
**`pipeline(task, model=...)`.** High-level interface. It downloads the model and tokenizer, tokenizes your text, runs the model, and formats the result.
 
**What gets downloaded for a model:**
- `config.json`: architecture and settings
- `model.safetensors`: the learned weights
- `tokenizer_config.json`, `vocab.txt` (or `vocab.json` and `merges.txt`): how text becomes tokens and IDs
- `special_tokens_map.json`: special tokens like `[CLS]`, `[SEP]`, `[PAD]`
 
**1. FinBERT (`ProsusAI/finbert`): sentiment for finance text.**
- "Stocks rallied and the British pound gained." → positive (0.90).
- "Hate this." → negative (0.57).
- Everyday phrases like "Thanks for nothing" were all labeled neutral. FinBERT is trained on financial text, so it doesn't transfer well to casual language.
 
**2. GoEmotions (`SamLowe/roberta-base-go_emotions`): emotion detection.**
- `top_k=None` returns scores for all labels instead of only the top one.
- This is a **multi-label** model: for "I am so happy and excited today!" the top scores were excitement (0.74) and joy (0.37). These don't sum to 1 because each label is scored independently.
 
**3. BigBird-Pegasus (`google/bigbird-pegasus-large-bigpatent`): summarization.**
- Uses the lower-level API: `AutoTokenizer` + `BigBirdPegasusForConditionalGeneration`.
- Steps: tokenize → `model.generate(**inputs)` → `tokenizer.batch_decode(..., skip_special_tokens=True)`.
- BigBird uses `block_sparse` attention to handle long inputs efficiently. For a short input it automatically falls back to `original_full` attention, and the warning in the notebook explains exactly that.
- You can change `attention_type`, `block_size`, and `num_random_blocks` when loading the model.
- The summary of the plant-disease text came out as just the first sentence of the input, so default generation settings are worth tuning.
 
**Pipeline vs. manual.** Use `pipeline` for quick results. Use tokenizer + model when you need control over generation, batching, or the raw outputs.
 
## Code Example
 
```python
from transformers import pipeline
 
# single label
clf = pipeline("text-classification", model="ProsusAI/finbert")
print(clf("Stocks rallied and the British pound gained."))
 
# all labels with scores
emotions = pipeline(
    "text-classification",
    model="SamLowe/roberta-base-go_emotions",
    top_k=None,
)
print(emotions("I am so happy and excited today!"))
```
 
```python
# manual summarization
from transformers import AutoTokenizer, BigBirdPegasusForConditionalGeneration
 
name = "google/bigbird-pegasus-large-bigpatent"
tok = AutoTokenizer.from_pretrained(name)
model = BigBirdPegasusForConditionalGeneration.from_pretrained(name)
 
inputs = tok(text, return_tensors="pt")
ids = model.generate(**inputs, max_new_tokens=100, num_beams=4)
print(tok.batch_decode(ids, skip_special_tokens=True)[0])
```
 
## Common Mistakes
- **Using a domain model out of domain.** FinBERT labeled almost all casual sentences as neutral. Check the model card for what it was trained on.
- **Forgetting `top_k=None`** when you want every label, and then thinking the model only knows one emotion.
- **Assuming scores sum to 1** for multi-label models.
- **Reloading a 2.3 GB model repeatedly.** The notebook loads BigBird three times. Load once, and pass options at load time.
- **Forgetting `skip_special_tokens=True`**, which leaves tokens like `<pad>` and `</s>` in the decoded text.
- **Leaving generation settings at default.** Set `max_new_tokens`, `num_beams`, and similar options explicitly for better summaries.
- **No `HF_TOKEN`.** Unauthenticated downloads work but are rate-limited. Set a token for faster, more reliable downloads. (V.I)
 
## Review Questions
1. What three things does `pipeline` do for you automatically?
2. Why did FinBERT return "neutral" for most casual sentences?
3. What is the difference between multi-class and multi-label classification, and how does it show up in the scores?
4. What does `block_sparse` attention solve, and why did the model switch to `original_full` for the short input?
5. When would you choose tokenizer + model over `pipeline`?
6. Which files does `from_pretrained` download, and what is each one for?
 
## References
- Pipelines docs: https://huggingface.co/docs/transformers/main_classes/pipelines
- HF LLM Course: https://huggingface.co/learn/llm-course
- FinBERT: https://huggingface.co/ProsusAI/finbert
- GoEmotions model: https://huggingface.co/SamLowe/roberta-base-go_emotions
- BigBird-Pegasus: https://huggingface.co/google/bigbird-pegasus-large-bigpatent
- BigBird paper: https://arxiv.org/abs/2007.14062
- Notebook: `NLP_with_Transformers.ipynb`
 
