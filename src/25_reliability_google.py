"""
Title: Reliability Patterns - Retries, Streaming and Batch (Google Generative AI)

A model call can fail because of a network problem or a slow reply. Setting
max_retries and timeout on the model makes it try again and stop waiting.
Streaming shows the answer as it is written and batch runs many inputs together.

uv run python src/25_reliability_google.py
"""

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


def main():
    load_dotenv()

    # Initialize the model with built-in retries
    # max_retries: 3 tries in total (the first call and 2 retries)
    # timeout: stop waiting for a reply after 30 seconds
    llm = ChatGoogleGenerativeAI(
        model="gemini-3.1-flash-lite",
        temperature=0,
        max_retries=3,
        timeout=30,
    )

    # Parser to extract the text from the model response
    parser = StrOutputParser()

    prompt = ChatPromptTemplate.from_template("Explain {topic} in one sentence.")

    chain = prompt | llm | parser

    print("=" * 60)
    print("RELIABILITY PATTERNS")
    print("=" * 60)

    # Basic invoke with retries
    print("\n--- Basic Invoke (with retries) ---")
    result = chain.invoke({"topic": "the DPDP Act, 2023"})
    print(f"Result: {result}")

    # Streaming for responsive UX
    print("\n--- Streaming Output ---")
    for chunk in chain.stream({"topic": "Android runtime permissions"}):
        print(chunk, end="", flush=True)
    print()  # Newline at end

    # Batch processing
    print("\n--- Batch Processing ---")
    topics = ["SIM swap fraud", "app sandboxing", "certificate pinning"]
    results = chain.batch([{"topic": topic} for topic in topics])
    for topic, result in zip(topics, results):
        print(f"{topic}: {result}")


if __name__ == "__main__":
    main()


"""
-----------------------------------------
Output:
-----------------------------------------


============================================================
RELIABILITY PATTERNS
============================================================

--- Basic Invoke (with retries) ---
Result: The Digital Personal Data Protection (DPDP) Act, 2023, is a comprehensive legal framework that governs the processing of digital personal data in India by establishing the rights of individuals to data privacy and the corresponding obligations of entities to handle such data securely and lawfully.

--- Streaming Output ---
Android runtime permissions require apps to request sensitive user access (such as location, camera, or contacts) at the moment the feature is used, rather than granting all permissions upfront during installation.

--- Batch Processing ---
SIM swap fraud: SIM swap fraud is a security breach where a criminal convinces a mobile carrier to transfer a victim's phone number to a SIM card in their possession, allowing them to intercept calls, text messages, and two-factor authentication codes to hijack the victim's online accounts.
app sandboxing: App sandboxing is a security mechanism that restricts an application's access to only the specific resources, files, and system functions it requires, preventing it from interfering with or accessing data from other apps or the operating system.
certificate pinning: Certificate pinning is a security mechanism that hardcodes a specific server's certificate or public key within an application, ensuring it only trusts that exact credential rather than relying on the broader, potentially vulnerable system of certificate authorities.


"""