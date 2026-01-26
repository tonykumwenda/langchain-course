import os
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI

from dotenv import load_dotenv

load_dotenv()


def main():
    print("Hello from langchain-course!")
    information = """
    Michael Saul Dell (born February 23, 1965) is an American billionaire businessman and investor. He is the founder, chairman, and CEO of Dell Technologies, one of the world's largest technology infrastructure companies.[1]

    As of 2025, according to the Bloomberg Billionaires Index, he is the 10th-richest person in the world with a net worth of US$151 billion.[2] As of October 2023, according to Forbes, approximately $50 billion of his net worth was derived from his 50% stake in Dell and 40% stake in VMware, with the rest being held by his family office DFO Management.[3]

    In January 2013, it was announced that he had bid to take Dell Inc. private for $24.4 billion in the biggest management buyout since the Great Recession. Dell Inc. officially went private in October 2013.[4] The company once again went public in December 2018.[5]
    """

    summary_template = """
    given the information {information} about a person I want you to create:
    1. A short summary
    2. two interesting facts about them
    """

    summary_prompt_template = PromptTemplate(
        input_variables=["information"], template=summary_template
    )
    
    llm = ChatOpenAI(temperature=0, model="gpt-5-mini")
    chain = summary_prompt_template | llm
    
    response = chain.invoke(input={"information":information})
    print(response.content)

if __name__ == "__main__":
    main()
