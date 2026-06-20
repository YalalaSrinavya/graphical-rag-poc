"""
Graphical RAG — local, free command-line app.

Runs entirely on local Ollama models (no paid APIs). Use it to:
  - add (index) sequence-diagram images
  - ask natural-language questions about them
  - analyze the impact of a component failure

Usage:
    python app.py                      # interactive menu
    python app.py add <image> [--name NAME] [--tags a,b,c]
    python app.py list
    python app.py query "your question"
    python app.py failure <diagram> "<component>"
    python app.py chat                 # interactive Q&A loop

Prerequisites (one-time):
    Install Ollama, then:
        ollama pull nomic-embed-text
        ollama pull qwen2.5
        ollama pull llava
"""
import argparse
import sys
from pathlib import Path

from rag_system import get_rag_system


def _print_result(result):
    print("\n" + "=" * 70)
    print("ANSWER")
    print("=" * 70)
    if result.retrieved_diagrams:
        print("\nRetrieved diagrams:")
        for i, diag in enumerate(result.retrieved_diagrams, 1):
            sim = diag.get("similarity")
            sim_str = f" (similarity: {sim:.2f})" if isinstance(sim, (int, float)) else ""
            print(f"  {i}. {diag['name']}{sim_str}")
    print(f"\n{result.reasoning}\n")
    if result.grounding_evidence:
        print("Grounding evidence:")
        for ev in result.grounding_evidence:
            print(f"  - {ev}")
    print("=" * 70 + "\n")


def cmd_add(rag, args):
    image_path = Path(args.image)
    if not image_path.exists():
        print(f"Error: image not found: {image_path}")
        return 1
    name = args.name or image_path.stem.replace("_", " ").title()
    tags = [t.strip() for t in args.tags.split(",")] if args.tags else []
    diagram_id = rag.upload_diagram(
        diagram_name=name,
        image_path=str(image_path),
        description=args.description or "",
        tags=tags,
    )
    print(f"\nIndexed '{name}' as {diagram_id}")
    return 0


def cmd_list(rag, _args=None):
    diagrams = rag.list_diagrams()
    if not diagrams:
        print("No diagrams indexed yet. Add one with: python app.py add <image>")
        return 0
    print("\nIndexed diagrams:")
    for d in diagrams:
        print(f"  - {d['name']}  ({d['num_steps']} steps)  [{d['diagram_id']}]")
    print()
    return 0


def cmd_query(rag, args):
    question = args.question if isinstance(args.question, str) else " ".join(args.question)
    result = rag.query(question=question, query_type="text")
    _print_result(result)
    return 0


def cmd_failure(rag, args):
    diagram_id = rag.resolve_diagram_id(args.diagram)
    if not diagram_id:
        print(f"Error: no diagram matching '{args.diagram}'. Run: python app.py list")
        return 1
    impact = rag.analyze_failure_scenario(diagram_id, args.component)
    print("\n" + "=" * 70)
    print(f"FAILURE IMPACT: {args.component}")
    print("=" * 70)
    if "error" in impact:
        print(impact["error"])
        return 1
    print(f"Severity:            {impact.get('severity')}")
    print(f"Blocks critical path: {impact.get('blocks_critical_path')}")
    print(f"Affected steps:      {impact.get('affected_steps')}")
    print(f"Business impact:     {impact.get('business_impact')}")
    print(f"Recovery strategy:   {impact.get('recovery_strategy')}")
    print("=" * 70 + "\n")
    return 0


def cmd_chat(rag, _args=None):
    print("\nGraphical RAG chat — ask questions about your diagrams. Type 'exit' to quit.\n")
    while True:
        try:
            question = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            continue
        if question.lower() in {"exit", "quit", "q"}:
            break
        result = rag.query(question=question, query_type="text")
        _print_result(result)
    return 0


def interactive_menu(rag):
    actions = {
        "1": ("Add a diagram", lambda: cmd_add(rag, argparse.Namespace(
            image=input("Image path: ").strip(),
            name=input("Name (optional): ").strip() or None,
            tags=input("Tags comma-separated (optional): ").strip() or None,
            description=None,
        ))),
        "2": ("List diagrams", lambda: cmd_list(rag)),
        "3": ("Ask a question", lambda: cmd_query(rag, argparse.Namespace(
            question=input("Question: ").strip()))),
        "4": ("Failure analysis", lambda: cmd_failure(rag, argparse.Namespace(
            diagram=input("Diagram name or id: ").strip(),
            component=input("Component: ").strip()))),
        "5": ("Chat", lambda: cmd_chat(rag)),
    }
    while True:
        print("\n--- Graphical RAG (local) ---")
        for key, (label, _) in actions.items():
            print(f"  {key}. {label}")
        print("  6. Exit")
        choice = input("Choose: ").strip()
        if choice == "6":
            break
        action = actions.get(choice)
        if action:
            action[1]()
        else:
            print("Invalid choice.")


def main():
    parser = argparse.ArgumentParser(description="Graphical RAG (local Ollama)")
    sub = parser.add_subparsers(dest="command")

    p_add = sub.add_parser("add", help="Index a diagram image")
    p_add.add_argument("image")
    p_add.add_argument("--name")
    p_add.add_argument("--tags")
    p_add.add_argument("--description")

    sub.add_parser("list", help="List indexed diagrams")

    p_query = sub.add_parser("query", help="Ask a question")
    p_query.add_argument("question", nargs="+")

    p_fail = sub.add_parser("failure", help="Analyze a component failure")
    p_fail.add_argument("diagram")
    p_fail.add_argument("component")

    sub.add_parser("chat", help="Interactive Q&A loop")

    args = parser.parse_args()

    rag = get_rag_system()

    if args.command == "add":
        return cmd_add(rag, args)
    if args.command == "list":
        return cmd_list(rag, args)
    if args.command == "query":
        return cmd_query(rag, args)
    if args.command == "failure":
        return cmd_failure(rag, args)
    if args.command == "chat":
        return cmd_chat(rag, args)

    interactive_menu(rag)
    return 0


if __name__ == "__main__":
    sys.exit(main())
