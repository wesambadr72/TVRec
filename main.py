from langchain.chat_models import init_chat_model
from dotenv import load_dotenv

load_dotenv()

def main():
    model = init_chat_model(
    "google_genai:gemini-3.5-flash-lite"
    )
    res = model.invoke(
    "ماهي رياضة الهوكي في 100 كلمة"
    )

    print(res.text)

if __name__ == "__main__":
    main()
