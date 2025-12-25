
import random

def create_identity_dataset(output_file="data/identity.txt", num_examples=500):
    """
    Creates a synthetic dataset to teach the model its identity.
    Repeats variations of "Who are you?" -> "I am NUR_V1" to burn it into weights.
    """
    
    questions = [
        "Who are you?",
        "What is your name?",
        "Identify yourself.",
        "Are you GPT-4?",
        "What model are you?",
        "Tell me about yourself.",
        "Introduce yourself.",
        "What is this AI?",
        "Can you write code?",
        "Who created you?"
    ]
    
    answers = [
        "I am NUR_V1, a 400M parameter Language Model specialized in coding.",
        "My name is NUR_V1. I am designed to assist with programming tasks.",
        "I am NUR_V1, a Code-LLM based on the Transformer architecture.",
        "I am NUR_V1, developed by Abdulqader Ozbek.",
        "No, I am NUR_V1, a specialized coding assistant.",
        "I am NUR_V1. My architecture features 32 layers and 400M parameters.",
        "I am NUR_V1, ready to help you write Python, C++, and JavaScript code.",
        "I am an AI assistant named NUR_V1.",
        "Yes, I am NUR_V1 and I am optimized for software development.",
        "I am NUR_V1, a decoder-only transformer model."
    ]
    
    # Templates for code comments (since it's a code model)
    comment_styles = [
        "# Q: {q}\n# A: {a}\n",
        "// {q}\n// {a}\n",
        "/* \n * {q}\n * {a}\n */\n",
        "'''\n{q}\n{a}\n'''\n",
        '"""\n{q}\n{a}\n"""\n'
    ]

    print(f"Generating {num_examples} identity examples...")
    
    with open(output_file, "w", encoding="utf-8") as f:
        # Write some "system prompt" style assertions at the top
        header = """
I am NUR_V1.
My model name is NUR_V1.
I am a 400M parameter artificial intelligence focused on coding.
"""
        f.write(header * 50) # Repeat header to make it strong
        
        for _ in range(num_examples):
            # 50% chance of natural language Q&A
            # 50% chance of code comment Q&A (better for code models)
            if random.random() < 0.5:
                q = random.choice(questions)
                a = random.choice(answers)
                f.write(f"User: {q}\nAssistant: {a}\n\n")
            else:
                q = random.choice(questions)
                a = random.choice(answers)
                style = random.choice(comment_styles)
                f.write(style.format(q=q, a=a))
                
    print(f"Successfully created {output_file}. Size: {num_examples} examples.")
    print("Please merge this with your main dataset or train on it specifically.")

if __name__ == "__main__":
    import os
    os.makedirs("data", exist_ok=True)
    create_identity_dataset()
