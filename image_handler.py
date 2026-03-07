import ollama
from utils import load_config

config = load_config()

def handle_image(image_bytes, user_message):
    print("Using Ollama for image handling...")
    try:
        response = ollama.chat(
            model=config["ollama_vision_model"],
            messages=[
                {
                    'role': 'user',
                    'content': user_message,
                    'images': [image_bytes]
                }
            ]
        )
        return response['message']['content']
    except Exception as e:
        print(f"Error handling image with Ollama: {e}")
        return f"Error processing image: {str(e)}"