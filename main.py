"""
Main entry point - redirects to agent.main
This file exists for backwards compatibility.
"""

from agent.main import main

if __name__ == "__main__":
    print("Starting Portfolio Assistant...")
    print("Tip: You can also run: python -m agent.main")
    main()
