"""Command line: python -m var_assistant "description of the incident" """

import argparse
import json
import sys
from dataclasses import asdict

from .factory import build_assistant
from .llm import MissingAPIKeyError, TemporaryLLMError
from .pipeline import InvalidIncidentError


def main() -> int:
    parser = argparse.ArgumentParser(description="Rule a football incident and cite the Laws of the Game.")
    parser.add_argument("incident", help="the incident, in English")
    parser.add_argument("--no-classifier", action="store_true", help="run without the DistilBERT classifier")
    args = parser.parse_args()

    try:
        assistant = build_assistant(use_classifier=not args.no_classifier)
        result = assistant.run(args.incident)
    except (InvalidIncidentError, MissingAPIKeyError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except TemporaryLLMError:
        print("Error: Gemini is overloaded, try again in a minute.", file=sys.stderr)
        return 3

    output = {
        "decision": asdict(result.decision),
        "classifier": result.classifier,
        "facts": result.facts,
        "retrieved_pages": [hit.chunk.page for hit in result.hits],
        "models": result.models,
    }
    print(json.dumps(output, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
