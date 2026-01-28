import os # because we will be accesing env variables
from operator import itemgetter
from dotenv import load_dotenv #because we will be loading environment variables
from langchain_core.prompts import ChatPromptTemplate #because this is what will form the rag prompt 
from langchain_core.messages import HumanMessage# this will be invoking the pipeline
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore

load_dotenv()

print("Initializing components...")
embeddings = OpenAIEmbeddings()
llm = ChatOpenAI(model="gpt-5.2")

vectorstore = PineconeVectorStore(
    index_name=os.environ["INDEX_NAME"], embedding=embeddings
)

retriever = vectorstore.as_retriever(search_kwargs={"k":3})

prompt_template = ChatPromptTemplate.from_template(
        """Answer the question based only on the following context:
    
    {context}
    
    Question: {question}
    
    Provide a detailed answer:"""
)

def format_docs(docs):
    """Format retrieved documents into a single string."""
    return "\n\n".join(doc.page_content for doc in docs)

##The format doc shifts through the top k and formats them into one string which will be sent in the context {} in the prompt template

def retrieval_chain_without_lcel(query:str):
    """
    Simple retrieval chain without LCEL.
    Manually retrieves documents,formats them, and generates a responese.

    Limitations:
    -Manual step-by-step execution
    -No built in streaming support
    -No async support without additional code
    -Harder to compose with other chains
    -More verbose and error prone
    """
    #Step 1 retrieve relevant documents
    docs = retriever.invoke(query)
    #step 2: Format documents into context string
    context = format_docs(docs)
    #Step 3: Format the prompt with context and question
    messages = prompt_template.format_messages(context=context, question=query)
    #Step 4:invoke LLM with the formatted meessages
    response = llm.invoke(messages)
    #Step 5: return the content
    return response.content

#============================================================================
#IMPLEMENTATION 2: With LCEL LangChain Expression Language - BETTER APPROACH
#============================================================================
def create_retrieval_chain_with_lcel():
    """
    Create a retrieval chain using LCEL.
    Returns a chain that can be invoked with {"question": "..."}

    Advantages over non-LCEL approach:
    - Declarative and composable: Easy to chain operations with pipe operator (|)
    - Built in streaming: chain.stream() works out of the box
    - Built-in async: chain.ainvoke() and chain.astream() available
    - Batch processing: chain.batch() for multiple inputs
    - Type safety: Better integration with LangChain's type system
    - Less code: More concise and readable
    - Reusable: Chain can be saved, shared, and composed with other chains
    - Better debugging: Langchain provides better observability tools
    """
    retrival_chain = (
       RunnablePassthrough.assign(context=itemgetter("question") | retriever | format_docs )
       ## runnable pass through creates a new dict that will combine the original input with the new computed field #
       # because if we did retrieval_chain(retriever|format_docs|prompt_template|llm|str) the prompt template needs 2 fields and that method
       # doesnt include to only one since the llm needs context and query
    # step 3,4,5
        | prompt_template
        | llm
        | StrOutputParser()
    )

    return retrival_chain




if __name__ == "__main__":
    print("Retrieving...")
    
    #query
    query = "what is pinecone in machine learning?"

    #=============================================================
    #Option 0: Raw invocation without RAG
    #=============================================================
    print("\n" + "="*70)
    print("implementation 0 no rag")
    print("=" * 70)
    result_raw = llm.invoke([HumanMessage(content=query)])
    print("\nAnswer:")
    print(result_raw.content)

    #=============================================================
    #Option 1: Use implementation WITHOUT LCEL
    #this version essentially means we use lcel components but our traces are all separate on langsmith which isnt convinient and we cant trace
    #certain functions making it hard to debug
    #=============================================================
    print("\n" + "="*70)
    print("implementation 1: no lcel")
    print("=" * 70)
    result_without_lcel = retrieval_chain_without_lcel(query)
    print("\nAnswer:")
    print(result_without_lcel)

    #=============================================================
    #Option 2: Use implementation WITH LCEL (BETTER APPROACH)
    #=============================================================
    print("\n" + "="*70)
    print("implementation 2: Use implementation WITH LCEL (BETTER APPROACH)")
    print("=" * 70)
    print("=" * 70)
    
    chain_with_lcel = create_retrieval_chain_with_lcel()
    result_with_lcel = chain_with_lcel.invoke({"question":query})
    print("\nAnswer:")
    print(result_with_lcel)




