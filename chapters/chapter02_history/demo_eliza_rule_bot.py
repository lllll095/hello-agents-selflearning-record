import random
import re


# =========================
# 1. Rule base
# =========================

RULES = {
    r"I need (.*)": [
        "Why do you need {0}?",
        "Would it really help you to get {0}?",
        "Are you sure you need {0}?",
    ],
    r"I am (.*)": [
        "How long have you been {0}?",
        "Why do you say you are {0}?",
        "How do you feel about being {0}?",
    ],
    r"I feel (.*)": [
        "Why do you feel {0}?",
        "Do you often feel {0}?",
        "What makes you feel {0}?",
    ],
    r".* mother .*": [
        "Tell me more about your mother.",
        "What was your relationship with your mother like?",
        "How do you feel when you talk about your mother?",
    ],
    r".* father .*": [
        "Tell me more about your father.",
        "How did your father make you feel?",
        "What has your father taught you?",
    ],
    r"Why can't I (.*)\?": [
        "Do you think you should be able to {0}?",
        "If you could {0}, what would you do?",
        "What stops you from being able to {0}?",
    ],
    r".*": [
        "Please tell me more.",
        "Can you elaborate on that?",
        "Why do you say that?",
    ],
}


# =========================
# 2. Pronoun transformation
# =========================

PRONOUN_SWAP = {
    "i": "you",
    "me": "you",
    "my": "your",
    "mine": "yours",
    "you": "I",
    "your": "my",
    "yours": "mine",
    "am": "are",
    "are": "am",
}


def swap_pronouns(text: str) -> str:
    """
    Swap first-person and second-person pronouns.

    Example:
    "my problem" -> "your problem"
    "I am sad" -> "you are sad"
    """
    words = text.lower().split()
    swapped_words = []

    for word in words:
        swapped_words.append(PRONOUN_SWAP.get(word, word))

    return " ".join(swapped_words)


# =========================
# 3. Response generation
# =========================

def respond(user_input: str) -> str:
    """
    Generate an ELIZA-style response by rule matching.

    The process is:
    1. Match user input against regex rules.
    2. Capture part of the input if the rule contains (.*).
    3. Swap pronouns in the captured part.
    4. Fill a response template.
    """
    for pattern, responses in RULES.items():
        match = re.search(pattern, user_input, re.IGNORECASE)

        if match:
            captured = match.group(1) if match.groups() else ""
            transformed = swap_pronouns(captured)
            template = random.choice(responses)
            return template.format(transformed)

    return "Please go on."


# =========================
# 4. Interactive loop
# =========================

def chat():
    """
    Run an interactive ELIZA-style chatbot.
    """
    print("ELIZA: Hello. I am ELIZA. Tell me what is on your mind.")
    print("Type 'quit' or 'exit' to stop.\n")

    while True:
        user_input = input("You: ")

        if user_input.lower() in {"quit", "exit"}:
            print("ELIZA: Goodbye.")
            break

        response = respond(user_input)
        print(f"ELIZA: {response}")


if __name__ == "__main__":
    chat()