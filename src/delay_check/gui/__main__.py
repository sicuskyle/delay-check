import sys

from PySide6.QtWidgets import QApplication, QMessageBox

from delay_check.commons import ToolError, set_console_output
from delay_check.config import get_config, ConfigError
from delay_check.utils import initialize


def main():
    app = QApplication(sys.argv)
    # Progress is shown in the window; the pipeline's console output is off.
    set_console_output(False)

    try:
        app.setApplicationName(get_config().app_name)
        initialize()
    except ConfigError as e:
        QMessageBox.critical(None, "Delay Check", f"Configuration error: {e}")
        sys.exit(1)
    except ToolError as e:
        QMessageBox.critical(
            None, "Delay Check", f"{e}\n\nInstall it and make sure it is on your PATH."
        )
        sys.exit(1)

    # Imported only once the config is known to load: these modules read it
    # at import time.
    from delay_check.gui.main_window import MainWindow

    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
