"""
Title: Reliability Patterns - Retries, Streaming and Batch (OpenRouter)

A model call can fail because of a network problem or a slow reply. Setting
max_retries and timeout on the model makes it try again and stop waiting.
Streaming shows the answer as it is written and batch runs many inputs together.

uv run python src/25_reliability_openrouter.py
"""

from dotenv import load_dotenv
from langchain_openrouter import ChatOpenRouter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


def main():
    load_dotenv()

    # Initialize the model with built-in retries
    # max_retries: OpenRouter turns this number into time, about 2.5 minutes for each 1
    # so 3 means it keeps trying a failed call for up to about 7.5 minutes (3 x 2.5)
    # timeout: stop waiting for a reply after 30000 milliseconds (30 seconds)
    llm = ChatOpenRouter(
        model="meta-llama/llama-3.1-8b-instruct",
        temperature=0,
        max_retries=3,
        timeout=30000,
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
    result = chain.invoke({"topic": "UPI fraud"})
    print(f"Result: {result}")

    # Streaming for responsive UX
    print("\n--- Streaming Output ---")
    for chunk in chain.stream({"topic": "HTTPS in Android apps"}):
        print(chunk, end="", flush=True)
    print()  # Newline at end

    # Batch processing
    print("\n--- Batch Processing ---")
    topics = ["phishing", "two-factor authentication", "a VPN"]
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
Result: UPI (Unified Payments Interface) fraud occurs when an individual's bank account is compromised, allowing scammers to make unauthorized transactions using the victim's UPI ID and linked bank account, often through phishing, fake apps, or compromised devices.

--- Streaming Output ---
HTTPS (Hypertext Transfer Protocol Secure) in Android apps ensures secure data transmission between the app and its server by encrypting data with SSL/TLS (Secure Sockets Layer/Transport Layer Security) protocol, protecting user data from interception and eavesdropping.

--- Batch Processing ---
phishing: Phishing is a type of cyber attack where an attacker sends fake emails, messages, or websites that appear to be from a legitimate source, aiming to trick victims into revealing sensitive information such as passwords, credit card numbers, or personal data.
two-factor authentication: Two-factor authentication (2FA) is a security process that requires a user to provide two different authentication factors, typically something they know (like a password) and something they have (like a code sent to their phone), to verify their identity before accessing a system or account.
a VPN: A Virtual Private Network (VPN) is a secure, encrypted connection between a user's device and a server, masking their IP address and online activity to protect their identity and location while browsing the internet.


"""