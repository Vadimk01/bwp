import json
import re
import ollama

# Load full symptoms list (377)
with open("symptoms.json", encoding="utf-8") as f:
    SYMPTOMS = json.load(f)

SYMPTOM_SET = set(SYMPTOMS)


def extract_json_array(text: str) -> list:
    """
    Extract JSON array from raw LLM output.
    Handles markdown ```json blocks and plain text.
    """

    # Try markdown ```json ... ```
    md_match = re.search(r"```(?:json)?\s*(\[[\s\S]*?\])\s*```", text)
    if md_match:
        return json.loads(md_match.group(1))

    # Try first JSON array in text
    array_match = re.search(r"\[[\s\S]*?\]", text)
    if array_match:
        return json.loads(array_match.group(0))

    # Absolute failure
    raise ValueError(f"Cannot find JSON array in LLM output: {text}")


def symptoms_to_vector(text: str) -> list[int]:
    """
    LLM extracts symptom NAMES.
    Python builds stable 377-length binary vector.
    """

    prompt = f"""
You are a strict multilingual symptom extraction system.

Your only task is to extract symptoms that are explicitly mentioned in the patient text
or are very clear direct paraphrases of explicitly mentioned symptoms.

IMPORTANT RULES:
1. Do NOT diagnose.
2. Do NOT infer diseases.
3. Do NOT infer hidden, related, or medically plausible symptoms.
4. Do NOT add symptoms that are not explicitly stated or are not obvious direct paraphrases.
5. Treat semantically equivalent phrases in different languages as the same symptom.
6. If the same meaning is written in Ukrainian, English, or Russian, map it to the same canonical symptom name.
7. Use ONLY symptom names from the provided list.
8. If a symptom is ambiguous and you are not sure it matches a symptom from the list, skip it.
9. Return ONLY a valid JSON array of strings.
10. No explanations, no markdown, no comments, no extra text.
11. The output must be deterministic and conservative.
12. Prefer missing a symptom over inventing one.

EXTRACTION POLICY:
- Extract only patient symptoms, complaints, or clearly stated clinical manifestations.
- Ignore diagnoses, guesses, recommendations, and unrelated text.
- Ignore severity unless it changes the symptom meaning.
- Normalize synonymous phrases to the exact canonical symptom name from the provided list.
- Do not output duplicates.

MULTILINGUAL NORMALIZATION EXAMPLES:
- "кашель" -> "cough" if "cough" exists in the allowed list
- "біль у горлі" / "болить горло" / "sore throat" -> same canonical symptom
- "нежить" / "runny nose" -> same canonical symptom
- "підвищена температура" / "висока температура" / "fever" -> same canonical symptom
- "слабкість" / "weakness" / "fatigue" -> map only to the exact allowed symptom that best matches the wording

FEW-SHOT EXAMPLES:

Allowed symptoms example:
["cough", "sore_throat", "runny_nose", "weakness", "fever"]

Patient text:
Кашель, біль у горлі, нежить, слабкість, підвищена температура.

Output:
["cough", "sore_throat", "runny_nose", "weakness", "fever"]

Patient text:
Cough, sore throat, runny nose, weakness, fever.

Output:
["cough", "sore_throat", "runny_nose", "weakness", "fever"]

Patient text:
У мене вже кілька днів кашель і болить горло, трохи нежить, є температура.

Output:
["cough", "sore_throat", "runny_nose", "fever"]

NOW PROCESS THE REAL INPUT.

Allowed symptoms list:
{SYMPTOMS}

Patient text:
{text}

Return only a JSON array of canonical symptom names from the allowed list.
"""

    response = ollama.generate(
        model="phi3",
        prompt=prompt,
        options={"temperature": 0}
    )

    raw = response["response"]

    # Parse symptoms list
    extracted = extract_json_array(raw)

    if not isinstance(extracted, list):
        raise ValueError(f"LLM output is not a list: {raw}")

    # Normalize + filter
    extracted = {
        s.strip()
        for s in extracted
        if isinstance(s, str) and s.strip() in SYMPTOM_SET
    }
    # Build binary vector (377)
    vector = [
        1 if symptom in extracted else 0
        for symptom in SYMPTOMS
    ]

    return vector