# 04 · Fine-tuning LLMs with LoRA
 
## Summary
- LoRA fine-tunes a model by training small low-rank matrices instead of updating all the original weights.
- In the notebook, DistilBERT is adapted to classify IMDB reviews as Positive or Negative, training only about 1.8% of the parameters.
- Before training the model predicted "Negative" for everything; after training it got almost every test sentence right.
 
## Core Concepts
 
**Fine-tuning vs. pretraining.** Pretraining teaches a model general language. Fine-tuning adapts it to one task. Here, DistilBERT was pretrained with Masked Language Modeling (MLM), and `AutoModelForSequenceClassification` adds a new classification head for a different task (sentiment).
 
**LoRA (Low-Rank Adaptation).** Instead of changing a big weight matrix `W`, freeze it and learn two small matrices `A` and `B`. The effective weight becomes:
 
```
W' = W + (lora_alpha / r) * B @ A
```
 
Only `A` and `B` are trained, so memory use and the size of the saved adapter drop a lot.
 
**The LoraConfig knobs used in the notebook:**
 
| Parameter | Value | Meaning |
|---|---|---|
| `task_type` | `SEQ_CLS` | Sequence classification |
| `r` | 4 | Rank of the small matrices. Higher means more capacity and more parameters |
| `lora_alpha` | 32 | Scaling factor. The update is multiplied by `alpha / r` (here 8) |
| `lora_dropout` | 0.01 | Dropout applied inside the LoRA layers |
| `target_modules` | `["q_lin"]` | Apply LoRA only to the attention query projections |
 
**Result of `print_trainable_parameters()`:** 1,221,124 trainable out of 67,584,004 total, about 1.8%.
 
**Pipeline steps in the notebook:**
1. Load the base model with `id2label` / `label2id` maps.
2. Load the dataset (`shawhin/imdb-truncated`: 1,000 train and 1,000 validation rows).
3. Tokenize with truncation (`max_length=512`) and use `DataCollatorWithPadding` so each batch is padded dynamically.
4. Define an accuracy metric with the `evaluate` library.
5. Check the untrained model, wrap it with `get_peft_model`, then train with `Trainer`.
6. Re-check the same sentences after training.
 
**Hyperparameters used:** learning rate `1e-3`, batch size 4, 10 epochs, weight decay 0.01, evaluate and save every epoch, load the best model at the end.
 
**Logits.** The raw scores the model outputs for each class, before they are turned into a final prediction with `argmax`.
 
## Code Example
 
```python
from transformers import AutoModelForSequenceClassification
from peft import LoraConfig, get_peft_model
 
model = AutoModelForSequenceClassification.from_pretrained(
    "distilbert-base-uncased", num_labels=2,
    id2label={0: "Negative", 1: "Positive"},
    label2id={"Negative": 0, "Positive": 1},
)
 
peft_config = LoraConfig(
    task_type="SEQ_CLS", r=4, lora_alpha=32,
    lora_dropout=0.01, target_modules=["q_lin"],
)
 
model = get_peft_model(model, peft_config)
model.print_trainable_parameters()
```
 
## Common Mistakes
- **Nested metric dict.** `accuracy.compute(...)` already returns `{"accuracy": value}`. Wrapping it again in `compute_metrics` gives `{"accuracy": {"accuracy": value}}`. Return `accuracy.compute(...)["accuracy"]` instead.
- **Evaluating on one sentence and trusting it.** The sentence "This one is a pass." was predicted Positive, which is wrong in context. Always evaluate on the full validation set, not just a handful of examples.
- **Wrong `target_modules` name.** Layer names differ between architectures (`q_lin` in DistilBERT, `q_proj` in many others). Inspect `model` to find the right names.
- **Deprecated arguments.** Newer `transformers` versions renamed `evaluation_strategy` to `eval_strategy` and prefer `processing_class` over `tokenizer` in `Trainer`. Check the version you are running.
- **Hardcoded device.** The notebook moves the model to `"mps"` (Mac). On other machines use `"cuda"` or `"cpu"`.
- **Forgetting the classification head.** Part of the trainable parameters comes from the new classification head, not only from the LoRA matrices. Worth verifying by printing which parameters have `requires_grad=True`.
 
## Review Questions
1. Why does LoRA need far fewer trainable parameters than full fine-tuning?
2. What happens to the output of LoRA if you increase `r`? What about `lora_alpha`?
3. Why did the untrained model predict "Negative" for every sentence?
4. Why do we need `DataCollatorWithPadding`, and why is dynamic padding better than padding everything to 512?
5. Which `target_modules` would you choose for a Llama-style model, and how would you find their names?
6. How could you merge the LoRA adapter back into the base model for deployment?
 
## References
- LoRA paper: https://arxiv.org/abs/2106.09685
- PEFT docs: https://huggingface.co/docs/peft
- Dataset: https://huggingface.co/datasets/shawhin/imdb-truncated
- Notebook: `Fine_tune_an_LLM_w_LoRA.ipynb`
