import ollama


llm = ollama.Client()

def generate(prompt):
    result = llm.generate(model="gpt-oss:120b-cloud", prompt=prompt)
    return result['response']

def embed(text):
    result=llm.embed(model="mxbai-embed-large",input=text)
    return result['embeddings'][0]