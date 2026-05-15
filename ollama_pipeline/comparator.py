
import ollama

MODEL = 'llama3.2:3b'

def chiedi(messages: list, label: str = ""):
    """Funzione di utility in stile con il codice del corso."""
    if label:
        print(f"\n{'='*50}")
        print(f"  {label}")
        print(f"{'='*50}")

    response = ollama.chat(model=MODEL, messages=messages)
    risposta = response["message"]["content"]
    print(risposta)
    return risposta

if __name__ == "__main__":
    print(f"Modello in uso: {MODEL}")
    
    
    test_review = "Non è stato il peggior film che abbia mai visto."
    
    print(f"\nAnalisi della frase ambigua: '{test_review}'")

    # ------------------------------------------------------------------
    # 1. Zero-shot con System Prompt
    # ------------------------------------------------------------------
    chiedi(
        messages=[
            {
                "role": "system",
                "content": "Sei un classificatore di sentiment. Rispondi SEMPRE e SOLO con una parola tra: POSITIVO, NEGATIVO o NEUTRO. Non aggiungere spiegazioni."
            },
            {
                "role": "user",
                "content": f"Classifica questa frase:\n'{test_review}'"
            }
        ],
        label="1. ZERO-SHOT + SYSTEM PROMPT"
    )

    # ------------------------------------------------------------------
    # 2. Few-shot (Addestriamo il modello a gestire le doppie negazioni)
    # ------------------------------------------------------------------
    chiedi(
        messages=[
            {
                "role": "system",
                "content": "Sei un classificatore di sentiment. Rispondi SEMPRE e SOLO con una parola tra: POSITIVO, NEGATIVO o NEUTRO."
            },
            {
                "role": "user",
                "content": "Classifica: 'Non è male come dicono.'"
            },
            {
                "role": "assistant",
                "content": "POSITIVO"
            },
            {
                "role": "user",
                "content": "Classifica: 'Un disastro totale.'"
            },
            {
                "role": "assistant",
                "content": "NEGATIVO"
            },
            {
                "role": "user",
                "content": "Classifica: 'È guardabile, niente di speciale.'"
            },
            {
                "role": "assistant",
                "content": "NEUTRO"
            },
            {
                "role": "user",
                "content": f"Classifica:\n'{test_review}'"
            }
        ],
        label="2. FEW-SHOT"
    )

    # ------------------------------------------------------------------
    # 3. Chain-of-thought 
    # ------------------------------------------------------------------
    chiedi(
        messages=[
            {
                "role": "system",
                "content": "Sei un esperto di linguistica. Analizza il sentiment (POSITIVO, NEGATIVO, NEUTRO)."
            },
            {
                "role": "user",
                "content": f"""Ragiona step by step sull'uso della doppia negazione, e poi classifica il sentiment.

Frase: "{test_review}"

Ragionamento:"""
            }
        ],
        label="3. CHAIN-OF-THOUGHT"
    )