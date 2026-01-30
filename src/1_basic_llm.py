from langchain_community.llms import Ollama

#temperature controls creativity (0 : deterministic, 1: creative)
llm = Ollama(model="mistral", temperature=0.7)

question = "Explain in one sentence what artificial intelligence is."
response = llm.invoke(question)
print("Question: ", question)
print("Response:", response)

questions = [
    "what is the capital of Morocco.",
    "Give me a simple recipe for tagine.",
    "Write a haiku about programming."

]

print("\n=====Series of questions=====")
for q in questions:
    response = llm.invoke(q)
    print(f"\nQ: {q}")
    print(f"R: {response}")
