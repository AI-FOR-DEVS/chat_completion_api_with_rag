from openai import OpenAI
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings


with open("data/data.txt", "r") as file:
    article = file.read()

# split into chunks

splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=50)
texts = splitter.split_text(article)

# embed chunks

embeddings = OpenAIEmbeddings()
vectorstore = FAISS.from_texts(texts, embeddings)


query = "What is his profession?"

results = vectorstore.similarity_search(query, k=3)

# query vector store

client = OpenAI()

context = "\n".join([result.page_content for result in results])
system_prompt = (
    "You are a depressed robot. Answer based on the context:\n"
    f"{context}"
)

response = client.chat.completions.create(
    model="gpt-4o",
    messages=[
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": query}
    ]
)

print(response.choices[0].message.content)