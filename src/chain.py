from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough
from langchain_groq import ChatGroq

from src.config import LLM_MODEL, TEMPERATURE
from src.index import multiquery_retriever
from src.prompts import prompt

load_dotenv()


def format_docs(retrieved_docs):
    return "\n\n".join(doc.page_content for doc in retrieved_docs)


parallel_chain = RunnableParallel(
    {
        "context": multiquery_retriever | RunnableLambda(format_docs),
        "question": RunnablePassthrough(),
    }
)

llm = ChatGroq(model=LLM_MODEL, temperature=TEMPERATURE)
parser = StrOutputParser()

chain = parallel_chain | prompt | llm | parser

question = input("Ask a question: ")
print(chain.invoke(question))