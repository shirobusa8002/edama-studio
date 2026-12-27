"""PyInstaller entry point for the desktop server and its training subprocess."""
import multiprocessing
import sys


def main() -> int:
    multiprocessing.freeze_support()
    if len(sys.argv) > 1 and sys.argv[1] == "--download-worker":
        del sys.argv[1]
        from edama_studio.download_worker import main as download
        return download()
    if len(sys.argv) > 1 and sys.argv[1] == "--train-lora":
        del sys.argv[1]
        from edama_ft.train_lora import main as train
        return train()
    from edama_studio.desktop import main as desktop
    return desktop()


if __name__ == "__main__":
    raise SystemExit(main())
