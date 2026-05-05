import argparse

from .ble_manager import BLEAK_AVAILABLE
from .ui.app import SwimBalanceApp


def main():
    parser = argparse.ArgumentParser(description="SwimBalance Companion App")
    parser.add_argument(
        "--mock", action="store_true",
        help="Use simulated sensor data instead of real BLE devices",
    )
    parser.add_argument(
        "--port", type=int,
        default=int(__import__("os").environ.get("PORT", 5000)),
        help="Port to run the web server on (default: PORT env or 5000)",
    )
    args = parser.parse_args()

    mock_mode = args.mock
    if not BLEAK_AVAILABLE and not mock_mode:
        print("bleak library not found — starting in mock mode.")
        print("Install bleak for real BLE support: pip install bleak")
        mock_mode = True

    app = SwimBalanceApp(mock_mode=mock_mode)
    app.run(port=args.port)


if __name__ == "__main__":
    main()
