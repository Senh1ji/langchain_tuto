from langchain_community.llms import Ollama  
from langchain_core.prompts import PromptTemplate 
from langchain_classic.chains import LLMChain 
from langchain_core.output_parsers import StrOutputParser 

llm = Ollama(model="mistral", temperature=0.7) 

template_idea = PromptTemplate(
    input_variables=["field"],
    template = """Generate an innovation startup idea in the field of {field}.
                Provide only the name and one-sentence description."""
)

#Create a chain that combines the templates and the LLM
#The operator | (pipe) allows you to compose steps in a readable way.
chain_idea = template_idea | llm | StrOutputParser()

#execute the chain
field = "online education"
startup_idea = chain_idea.invoke({"field": field})
print("====Generate startup idea====")
print(f"Field: {field}")
print(f"generated idea: {startup_idea}")

template_plan = PromptTemplate(
    input_variables=["idea"],
    template = """Here is a startup idea: {idea}
                Propose a concrete 3 step a action plan to launch this startup"""
)

chain_plan = template_plan | llm | StrOutputParser()

print("\n=====Sequential Chain=====")
idea = chain_idea.invoke({"field":"connected health"})
print(f"1. generated idea: {idea}")
plan = chain_plan.invoke({"idea": idea})
print(f"\n2. action plan:\n{plan}")

print("\n=====Batch Processing====") 
fields = ["sustainable agriculture", "cybersecurity", "social gaming"]
for domain in fields:
    idea = chain_idea.invoke({"field": domain})
    print(f"\n{domain}")
    print(f"-> {idea[:100]}...")

          






