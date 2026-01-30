from langchain_community.llms import Ollama
from langchain_core.prompts import PromptTemplate


llm = Ollama(model="mistral", temperature=0.7)

template_simple = PromptTemplate(
    input_variables = ["subject"],
    template = "Explain the concept of {subject} in simple terms for a beginner."


)

prompt1 = template_simple.format(subject="machine learning")
response1 = llm.invoke(prompt1)
print("====simple template====")
print("generated prompt: ", prompt1)
print("response: ", response1)

advanced_template = PromptTemplate(
    input_variables=["role", "subject", "level"],
    template = """You are an expert {role}. 
                Explain {subject} to someone at level {level}. 
                Be precise and educational.
                """
)

combinations = [
    {"role": "senior developer" , "subject": "design patterns", "level": "junior" },
    {"role": "head chef" , "subject": "emulsion technique", "level": "amateur" },
    {"role": "math teacher" , "subject": "differential equations", "level": "high school"}
]

print("\n=====advanced templates=====")
for c in combinations:
    prompt = advanced_template.format(**c)
    response = llm.invoke(prompt)
    print(f"\nrole: {c['role']}")
    print(f"response: {response[:200]} ...")