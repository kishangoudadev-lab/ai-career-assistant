from llm import LLM

class ChatBot:
    def __init__(self):
        self.name = "AI Career Assistant"
        self.llm = LLM()
    def greet(self):
        print("=" * 50)
        print("Welcome to the AI Chatbot!")
        print("=" * 50)
    
    def respond(self, user_input):
        return self.llm.generate(user_input)