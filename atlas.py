"""Local Atlas Community terminal interface."""
import sys

from codecheck import solve
from denkmodell import generate
from team_local import consult


def answer(question, history):
    direct = solve(question)
    if direct is not None:
        return direct
    system = "Du bist Atlas Community, ein lokaler KI-Assistent."
    advice = consult(question, history)
    if advice:
        system += "\n" + advice
    return generate(system, history, False, "")


def main():
    history = []
    print("Atlas Community | /quit beendet, /clear löscht den Gesprächsverlauf.")
    while True:
        try:
            question = input("Du: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if question == "/quit":
            return
        if question == "/clear":
            history.clear()
            continue
        if not question:
            continue
        history.append({"role": "user", "content": question})
        result = answer(question, history)
        history.append({"role": "assistant", "content": result})
        print("Atlas:", result)


if __name__ == "__main__":
    sys.exit(main())
