from transformers import pipeline


def load_model():
    """
    Load GPT-2 text generation model
    """
    generator = pipeline(
        task="text-generation",
        model="gpt2"
    )
    return generator


def generate_text(generator, prompt):
    """
    Generate text from user prompt
    """

    result = generator(
        prompt,
        max_length=200,
        num_return_sequences=1,
        temperature=0.8,
        do_sample=True
    )

    return result[0]["generated_text"]


def main():

    print("=" * 50)
    print("GPT TEXT GENERATION MODEL")
    print("=" * 50)

    prompt = input("\nEnter a topic: ")

    generator = load_model()

    generated_text = generate_text(generator, prompt)

    print("\nGenerated Paragraph:\n")
    print(generated_text)


if __name__ == "__main__":
    main()