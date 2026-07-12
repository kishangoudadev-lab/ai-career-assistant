class ChatBot:
    def greet(self):
        print("=" * 50)
        print("Welcome to the AI Chatbot!")
        print("=" * 50)
    
    def respond(self, user_input):
        if(user_input.lower())in ["hello", "hi", "hey"]:
            x = user_input.capitalize()
            return f"Chatbot: {x} there! How can I assist you today?"
        else:    
            return f"Chatbot: you asked '{user_input}', but I'm still learning to respond to that."