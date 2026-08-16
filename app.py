import chatbot 
def main():
    bot = chatbot.ChatBot()
    bot.greet()
    while(True):
        user_input = input("\nYou: ")
        
        if user_input.lower() in ["exit", "quit", "bye"]:
            print("Chatbot: Goodbye! Have a great day!")
            break
        response = bot.respond(user_input)
        print(f"Chatbot: {response}")
        

if(__name__ == "__main__"):
        main()