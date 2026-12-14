"""
Title: RunnableBranch for Conditional Routing (OpenRouter)

RunnableBranch checks a list of conditions in order and sends the input to
the chain of the first condition that is true. If none is true, it uses the
default chain, so each type of query gets the chain that suits it best.

uv run python src/24_branch_openrouter.py
"""

from dotenv import load_dotenv
from langchain_openrouter import ChatOpenRouter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableBranch


def main():
    load_dotenv()

    # Initialize the model
    llm = ChatOpenRouter(
        model="inclusionai/ling-3.0-flash",
        temperature=0,
    )

    # Parser to extract the text from the model response
    parser = StrOutputParser()

    # Specialized chains for different query types
    fraud_chain = (
        ChatPromptTemplate.from_template(
            "You are a cyber fraud helpline advisor in India. In 3 short steps, tell the person "
            "what to do right now. If money may be lost, mention cybercrime.gov.in and 1930: {query}"
        )
        | llm
        | parser
    )

    network_chain = (
        ChatPromptTemplate.from_template(
            "You are a network security engineer. Explain the risk in simple words "
            "and give one fix: {query}"
        )
        | llm
        | parser
    )

    general_chain = ChatPromptTemplate.from_template("Answer this question in two sentences: {query}") | llm | parser

    # Classification function
    def classify_query(input_dict: dict) -> str:
        query = input_dict["query"].lower()
        if any(word in query for word in ["otp", "upi", "kyc", "scam"]):
            return "fraud"
        elif any(word in query for word in ["wifi", "vpn", "https", "certificate"]):
            return "network"
        return "general"

    # Route based on classification
    router = RunnableBranch(
        (lambda x: classify_query(x) == "fraud", fraud_chain),
        (lambda x: classify_query(x) == "network", network_chain),
        general_chain,  # Default fallback
    )

    # Test different query types
    queries = [
        "Someone asked me to share an OTP to receive a UPI refund. What should I do?",
        "Is it safe to use public WiFi without a VPN for banking?",
        "What is a hash function?",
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
Query 1: Someone asked me to share an OTP to receive a UPI refund. What should I do?
Route: fraud
------------------------------------------------------------
1. **Stop & Hang Up:** Do not share the OTP under any circumstances; immediately end the call. 
2. **Secure Your Account:** Block your UPI app or contact your bank right away to freeze your account. 
3. **Report the Crime:** Since money may be lost, file a complaint at cybercrime.gov.in and call the helpline at 1930.

============================================================
Query 2: Is it safe to use public WiFi without a VPN for banking?
Route: network
------------------------------------------------------------
## 🔒 Is It Safe to Use Public WiFi Without a VPN for Banking?

### **Short Answer: No, it's not safe.**

---

### 🔍 The Risk in Simple Words

Think of public WiFi (like at a coffee shop or airport) as a **shared open road** where anyone can look over your shoulder.

When you log into your bank without a VPN, your sensitive information — like your **passwords, account numbers, and transaction details** — travels through that road in a way that **hackers nearby can potentially intercept**.

Here's what can go wrong:

- **Man-in-the-Middle Attack:** A hacker secretly sits between you and the bank's website, reading everything you send and receive — like reading your mail before it reaches its destination.
- **Fake WiFi Networks:** A hacker can set up a fake network called "Free_Airport_WiFi" that looks real. Once you connect, **all your traffic goes through their device**.
- **Session Hijacking:** Even if the site is encrypted (HTTPS), a skilled attacker can sometimes steal your active session and **access your account without needing your password**.

> ⚠️ Even if the banking site uses HTTPS (the padlock icon), public WiFi still carries extra risk because the network itself is uncontrolled.

---

### ✅ The One Fix: **Use a VPN**

A **VPN (Virtual Private Network)** creates a **private, encrypted tunnel** between your device and a secure server.

Think of it like putting your data inside a **locked armored truck** instead of sending it on an open road.

**How it helps:**
- Encrypts all your internet traffic
- Hides your activity from anyone else on the same WiFi network
- Makes it nearly impossible for hackers to read or steal your banking data

---

### 🛡️ Bonus Best Practices
- ✅ Use your **mobile data** (4G/5G) instead of public WiFi for banking — it's much harder to intercept
- ✅ Make sure the banking site shows **HTTPS** (padlock icon)
- ✅ Enable **two-factor authentication (2FA)** on your bank account
- ✅ Never save passwords on public devices

**Bottom line:** A VPN is your best single defense when you *must* use public WiFi for anything sensitive.

============================================================
Query 3: What is a hash function?
Route: general
------------------------------------------------------------
A hash function is a mathematical algorithm that takes an input (or "message") and returns a fixed-size string of characters, which is typically a hexadecimal number known as a hash value or digest. It is designed to be a one-way function, meaning it is computationally infeasible to reverse the process and retrieve the original input from the hash value.

"""