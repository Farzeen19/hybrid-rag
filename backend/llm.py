import ollama


llm = ollama.Client()

def generate(prompt):
    result = llm.generate(model="gpt-oss:120b-cloud", prompt=prompt)
    return result['response']
