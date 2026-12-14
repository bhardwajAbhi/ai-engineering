"""
Title: RunnableBranch for Conditional Routing (Google Generative AI)

RunnableBranch checks a list of conditions in order and sends the input to
the chain of the first condition that is true. If none is true, it uses the
default chain, so each type of query gets the chain that suits it best.

uv run python src/24_branch_google.py
"""

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableBranch


def main():
    load_dotenv()

    # Initialize the model
    llm = ChatGoogleGenerativeAI(
        model="gemini-3.1-flash-lite",
        temperature=0,
    )

    # Parser to extract the text from the model response
    parser = StrOutputParser()

    # Specialized chains for different query types
    privacy_chain = (
        ChatPromptTemplate.from_template(
            "You are a privacy advisor for Indian apps. Answer in 3 short points, in simple words, "
            "and mention the DPDP Act, 2023 where it fits: {query}"
        )
        | llm
        | parser
    )

    mobile_chain = (
        ChatPromptTemplate.from_template(
            "You are an Android security analyst. Say what the risk is and "
            "one thing the user should check: {query}"
        )
        | llm
        | parser
    )

    general_chain = ChatPromptTemplate.from_template("Answer this question in two sentences: {query}") | llm | parser

    # Classification function
    def classify_query(input_dict: dict) -> str:
        query = input_dict["query"].lower()
        if any(word in query for word in ["dpdp", "consent", "personal data", "privacy"]):
            return "privacy"
        elif any(word in query for word in ["android", "apk", "permission", "sms"]):
            return "mobile"
        return "general"

    # Route based on classification
    router = RunnableBranch(
        (lambda x: classify_query(x) == "privacy", privacy_chain),
        (lambda x: classify_query(x) == "mobile", mobile_chain),
        general_chain,  # Default fallback
    )

    # Test different query types
    queries = [
        "How should an app take consent before collecting personal data under DPDP?",
        "Why does this Android APK ask for the SEND_SMS permission?",
        "What does a firewall do?",
    ]

    for i, query in enumerate(queries, 1):
        print(f"\n{'=' * 60}")
        print(f"Query {i}: {query}")
        print(f"Route: {classify_query({'query': query})}")
        print("-" * 60)
        result = router.invoke({"query": query})
        print(result)


if __name__ == "__main__":
    main()


"""
-----------------------------------------
Output:
-----------------------------------------


============================================================
Query 1: How should an app take consent before collecting personal data under DPDP?
Route: privacy
------------------------------------------------------------
As a privacy advisor, here is how your app should handle consent under the **DPDP Act, 2023**:

1. **Be Clear and Specific:** You must provide a simple, easy-to-understand notice (in English or any of the 22 languages in the Eighth Schedule) explaining exactly what data you are collecting and why.
2. **Make it an Active Choice:** Consent must be "free, specific, informed, unconditional, and unambiguous." Use a clear "I Agree" button; do not use pre-ticked boxes or forced consent.
3. **Provide an Easy Exit:** Under the DPDP Act, users have the right to withdraw their consent at any time. You must provide a simple, user-friendly way for them to revoke permission as easily as they gave it.

============================================================
Query 2: Why does this Android APK ask for the SEND_SMS permission?
Route: mobile
------------------------------------------------------------
As an Android security analyst, here is the breakdown of the `SEND_SMS` permission:

### The Risk
The `SEND_SMS` permission allows an application to send text messages from your device without your direct interaction or knowledge. The primary security risks include:

*   **Financial Fraud (Premium Rate SMS):** Malicious apps can send messages to premium-rate numbers, causing unauthorized charges on your mobile phone bill.
*   **Botnet/Spam Propagation:** The app may use your device to send spam or phishing links to your entire contact list, potentially getting your phone number blacklisted or causing your carrier to suspend your service.
*   **Data Exfiltration:** The app could send sensitive information (like device identifiers or personal data) from your phone to a remote server via SMS, bypassing standard internet-based firewalls.
*   **Bypassing 2FA:** If the app also has permission to read your SMS, it could intercept and send out One-Time Passwords (OTPs) or 2FA codes to hijack your other accounts.

### One Thing You Should Check
**Check the app’s "Core Functionality" vs. the Permission:**
Ask yourself: *Does this app actually need to send text messages to function?* 

*   **Legitimate use:** A messaging app (like WhatsApp or Signal) or a two-factor authentication app.
*   **Suspicious use:** A flashlight app, a calculator, a wallpaper app, or a simple game. 

If the app’s primary purpose has nothing to do with communication, **do not grant the permission.** If the app refuses to run without it, uninstall the app immediately, as it is likely behaving maliciously. You can check which apps have this permission by going to **Settings > Apps > Special app access > Premium SMS access** (on many Android versions).

============================================================
Query 3: What does a firewall do?
Route: general
------------------------------------------------------------
A firewall acts as a security barrier that monitors and controls incoming and outgoing network traffic based on predetermined security rules. By filtering this data, it blocks unauthorized access while allowing legitimate communication to pass through, effectively protecting a private network from cyber threats.

"""