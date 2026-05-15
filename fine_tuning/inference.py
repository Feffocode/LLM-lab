import torch
from transformers import AutoTokenizer
import sys
import os

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)
from model.model import EncoderClassifier

# Mappa delle 4 categorie del dataset AG News
CLASSES = {0: "Mondo 🌍", 1: "Sport ⚽️", 2: "Business 💼", 3: "Scienza/Tech 🔬"}

def predict_text(text, model_path="encoder_agnews_from_scratch.pth"):
    device = torch.device("cpu") # Usiamo la CPU per inferenza rapida
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    
    # 1. Inizializza il modello con gli stessi parametri del training!
    model = EncoderClassifier(vocab_size=30522, d_model=128, nhead=4, num_layers=2, dim_feedforward=256, num_classes=4)
    
    # 2. Carica i pesi addestrati (sostituisci il nome del file se necessario)
    try:
        model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        model.eval()
    except FileNotFoundError:
        print("Errore: File dei pesi non trovato. Assicurati di aver completato l'addestramento.")
        return

    # 3. Tokenizza la frase in input
    inputs = tokenizer(text, max_length=128, padding='max_length', truncation=True, return_tensors="pt")
    input_ids = inputs['input_ids'].to(device)
    attention_mask = inputs['attention_mask'].to(device)

    # 4. Predizione
    with torch.no_grad():
        logits = model(input_ids, attention_mask)
        predicted_class_id = torch.argmax(logits, dim=1).item()
        confidence = torch.softmax(logits, dim=1)[0][predicted_class_id].item() * 100

    print(f"\nTesto: '{text}'")
    print(f"Predizione: {CLASSES[predicted_class_id]} (Confidenza: {confidence:.1f}%)")

if __name__ == "__main__":
    print("--- Test di Inferenza Modello Custom ---")
    
    # Esempi concreti da mettere nella slide!
    esempi = [
        "Apple releases the new iPhone with advanced AI features.",
        "The central bank decided to increase the interest rates today.",
        "Real Madrid won the Champions League final with a stunning goal."
    ]
    
    for es in esempi:
        predict_text(es)