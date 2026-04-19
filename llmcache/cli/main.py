import argparse
import sys
import os
from ..api.server import app
from ..core.wrapper import CachedLLM

def main():
    parser = argparse.ArgumentParser(description="Semantic Cache CLI")
    subparsers = parser.add_subparsers(dest="command", help="Commands")

    # Run command
    run_parser = subparsers.add_parser("run", help="Start the API server")
    run_parser.add_argument("--port", type=int, default=5000, help="Port to run on")

    # Stats command
    subparsers.add_parser("stats", help="Print cache stats")

    # Clear command
    subparsers.add_parser("clear", help="Clear the cache")

    args = parser.parse_args()

    if args.command == "run":
        os.environ["PORT"] = str(args.port)
        app.run(host="0.0.0.0", port=args.port)
    
    elif args.command == "stats":
        llm = CachedLLM(provider="local")
        print(llm.get_stats())
    
    elif args.command == "clear":
        llm = CachedLLM(provider="local")
        llm.clear_cache()
        print("Cache cleared.")
    
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
