# 01 · OpenAI API
 
## Summary
- The notebook walks through the Chat Completions API: messages, `max_tokens`, `n`, and `temperature`.
- It ends with a few-shot "lyric completion assistant" that keeps a conversation going by appending each reply to the message list.
- Key takeaway: the API is stateless, so you manage the conversation history yourself.
 
## Core Concepts
 
**Message roles.**
- `system`: sets the behavior of the assistant
- `user`: the input
- `assistant`: the model's replies (also used to show examples)
 
**Response structure.** The returned object includes `choices[i].message.content`, `finish_reason`, and `usage` (prompt, completion, and total tokens). In the first call, the prompt used 10 tokens and the reply used 2, for 12 in total. Tokens are what you pay for.
 
**Parameters explored:**
 
| Parameter | What it does | What the notebook showed |
|---|---|---|
| `max_tokens` | Caps the reply length | `max_tokens=1` returned a single token ("heart") |
| `n` | Number of completions per request | `n=5` returned five different continuations |
| `temperature` | Randomness (0 to 2) | `0` gave five identical answers; `2` gave random, mostly nonsense text |
 
**Few-shot prompting.** The demo gives a system message plus two example user/assistant pairs, then the real input. The model follows the pattern of the examples.
 
**Multi-turn via a growing list.** The loop appends every assistant reply back into `messages_list` so the next call has the full context. The model has no memory of its own between calls.
 
**Memorization.** At temperature 0 the assistant reproduced the actual next lines of the song, which shows that LLMs can memorize text from their training data.
 
## Code Example
 
The notebook uses the old SDK (`openai.ChatCompletion.create`). The current SDK looks like this:
 
```python
from openai import OpenAI
 
client = OpenAI()  # reads OPENAI_API_KEY from the environment
 
messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Listen to your"},
]
 
resp = client.chat.completions.create(
    model="YOUR_MODEL",
    messages=messages,
    max_tokens=15,
    temperature=0,
    n=1,
)
 
reply = resp.choices[0].message.content
messages.append({"role": "assistant", "content": reply})  # keep the history
print(reply, resp.usage.total_tokens)
```
 
## Common Mistakes
- **Old SDK syntax.** `openai.ChatCompletion.create` was removed in `openai>=1.0`. Use `client.chat.completions.create`.
- **Deprecated models and parameters.** `gpt-3.5-turbo` is a legacy model. Newer models may use `max_completion_tokens` instead of `max_tokens`, and some do not accept a custom `temperature`. Check the current docs.
- **Reusing a polluted message list.** The "crank the temperature" cell reused `messages_list` after the first loop had already appended four replies, so it wasn't a clean experiment. Copy the list before each experiment.
- **Secrets in the repo.** `from sk import my_sk` is fine locally, but never commit `sk.py`. Use an environment variable and `.gitignore`.
- **Ignoring cost.** `n=5` multiplies the completion tokens you pay for, and a growing message list increases prompt tokens on every turn.
- **High temperature for factual tasks.** Temperature 2 produced gibberish. Use low values for extraction, grading, and Q&A.
- **Relying on memorized text.** Don't trust the model to quote sources exactly. Use retrieval (RAG) when you need grounded answers.
 
## Review Questions
1. Why do we have to send the whole conversation on every call?
2. What is the difference between `max_tokens` and the model's context window?
3. When would you set `n > 1`, and what does it cost?
4. What does `temperature` change inside the model's sampling step?
5. How does few-shot prompting in the `messages` list differ from putting examples in one user message?
6. How does the memorization seen in the demo motivate RAG?
 
## References
- OpenAI API docs: https://platform.openai.com/docs
- Notebook: `openai_api_demo.ipynb`
