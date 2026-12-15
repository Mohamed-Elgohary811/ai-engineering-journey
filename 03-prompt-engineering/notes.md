# 03 · Prompt Engineering: Automatic Grader
 
## Summary
- The notebook builds an automatic homework grader: given a question, the correct answer, and a student answer, an LLM decides whether the student is right.
- It uses LangChain to separate the prompt template, the model, and the output parser.
- The key lesson: raw LLM output is messy, so you need a parser (and a tighter prompt) to get a reliable True/False.
 
## Core Concepts
 
**Prompt template.** A reusable prompt with placeholders (`{question}`, `{correct_answer}`, `{student_answer}`). Only the variables change between calls.
 
**Techniques visible in the prompt:**
- **Role prompting:** "You are a high school history teacher grading homework."
- **Clear markers:** `**Q:**`, `**A:**`, and `**Student's Answer:**` separate the parts of the input.
- **Explicit rules:** grading is binary, and simple misspellings are okay.
- **Temperature 0:** `ChatOpenAI(temperature=0)` makes outputs as deterministic as possible, which is what you want for grading.
 
**Chain.** `LLMChain` connects prompt and model into one callable unit.
 
**Output parser.** The first run returned free text in many formats ("Correct", "Student's Answer is wrong.", "Grade: Correct" followed by an explanation). A custom `BaseOutputParser` turned this into a boolean:
 
```python
return "wrong" not in text.lower()
```
 
After adding the parser, all 8 test answers produced clean `True` / `False` values.
 
**What the test showed:** "JFK", "John F. Kenedy" (misspelled), and "John Kennedy" were accepted. "FDR", "Jacqueline Kennedy", and "Robert F. Kenedy" were rejected. Note that "Jack Kennedy" was accepted, but the model justified it as a "misspelling", which is not really the right reason.
 
## Code Example
 
Modern LangChain style (the notebook uses legacy imports):
 
```python
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import BaseOutputParser
 
class GradeParser(BaseOutputParser[bool]):
    def parse(self, text: str) -> bool:
        return "wrong" not in text.lower()
 
prompt = PromptTemplate.from_template(
    "You are a high school history teacher grading homework. "
    "Reply with exactly one word: Correct or Wrong. Simple misspellings are okay.\n\n"
    "**Q:** {question}\n**A:** {correct_answer}\n\n"
    "**Student's Answer:** {student_answer}"
)
 
llm = ChatOpenAI(model="YOUR_MODEL", temperature=0)
chain = prompt | llm | GradeParser()
 
chain.invoke({
    "question": "Who was the 35th president of the USA?",
    "correct_answer": "John F. Kennedy",
    "student_answer": "JFK",
})
```
 
## Common Mistakes
- **Fragile parsing.** `"wrong" not in text.lower()` returns `True` for any text that doesn't contain "wrong", including empty or off-topic answers, and misreads phrases like "not wrong". Ask the model for one exact word, or use structured (JSON) output, and parse strictly.
- **Not constraining the output format in the prompt.** The verbose answers happened because the prompt never said how to reply. Put the format in the prompt, then still parse defensively.
- **Legacy LangChain API.** `langchain.chat_models`, `LLMChain`, and `chain.run` are deprecated. The current style is `prompt | llm | parser` with `.invoke()`.
- **Secrets in the repo.** The notebook does `from sk import my_sk`. Never commit `sk.py`. Use an environment variable (`OPENAI_API_KEY`) and add the file to `.gitignore`.
- **Judging a prompt on 8 examples.** A real grader needs a labeled test set so you can measure accuracy and fix failures. This connects directly to topic 09 (Evaluation).
 
## Review Questions
1. Why is `temperature=0` the right choice for a grader?
2. What are two ways the `"wrong" not in text.lower()` parser can fail?
3. How would you rewrite the prompt so the output is easy to parse?
4. What does each of the three pieces (prompt, model, parser) contribute to the chain?
5. How would you measure whether this grader is actually accurate?
6. How is this grader related to the "LLM-as-a-judge" technique?
 
## References
- Original blog post: https://medium.com/towards-data-science/prompt-engineering-how-to-trick-ai-into-solving-your-problems-7ce1ed3b553f
- LangChain docs: https://python.langchain.com
- Notebook: `automatic_grader_example.ipynb`
