"""
Premier contact avec un LLM open source en local, via Hugging Face transformers.

J'utilise Chocolatine 3B, un modèle Instruct fine tuné pour le français.
Le but ici est juste de voir le cycle complet : tokenizer, generate(), decode().
Attention, le modèle fait plusieurs Go, le premier lancement télécharge tout.
"""

from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "jpacifico/Chocolatine-3B-Instruct-DPO-v1.2"


def main():
    print(f"Chargement de {MODEL_NAME} ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

    question = "Quel est le département numéro 29 de la France ?"

    # Ça marche, mais le modèle a tendance à "continuer" le texte au lieu de répondre.
    inputs = tokenizer(question, return_tensors="pt", padding=True, truncation=True)

    output = model.generate(
        inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        max_new_tokens=50,
        num_return_sequences=1,
    )
    print("Question :", question)
    print("Réponse brute :", tokenizer.decode(output[0], skip_special_tokens=True))

    # Comme c'est un modèle Instruct, c'est plus propre de passer par son chat template :
    # le prompt est mis au format sur lequel il a été entraîné (rôles user / assistant).
    messages = [{"role": "user", "content": question}]
    prompt_ids = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt"
    )
    output = model.generate(prompt_ids, max_new_tokens=80)

    # je ne décode que la partie générée, pas le prompt
    answer = tokenizer.decode(output[0][prompt_ids.shape[1]:], skip_special_tokens=True)
    print("Réponse avec chat template :", answer)


if __name__ == "__main__":
    main()
