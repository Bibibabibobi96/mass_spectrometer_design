import sys


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--work":
        from msdesign.application.jobs import work
        try:
            work(sys.argv[2])
        except Exception:
            # A detached process must never wait on a packaging error dialog.
            if not getattr(sys, "frozen", False):
                raise
            return 1
        return 0
    from msdesign_gui.application import main as desktop
    return desktop()


if __name__ == "__main__":
    sys.exit(main())
