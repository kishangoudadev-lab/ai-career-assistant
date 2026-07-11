def main():
    print("=" * 50)
    print("Welcome to the AI Chatbot!")
    print("=" * 50)

    while(True):
        user_input = input("\nYou: ")

        if user_input.lower() in ["exit", "quit", "bye"]:
            print("Chatbot: Goodbye! Have a great day!")
            break
        
        print(f"User Asked the Chatbot: {user_input}")

if(__name__ == "__main__"):
        main()