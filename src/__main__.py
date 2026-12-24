"""Run the function-calling application as a Python module."""

from .main import main
import sys

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print(
            "\nInterrupted by user.",
            file=sys.stderr,
            flush=True,
        )
        sys.exit(130)

    except Exception as error:
        print(
            f"Fatal error: {error}",
            file=sys.stderr,
        )
        sys.exit(1)
