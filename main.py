#cmd + shift P -> Python: Select Interpreter -> computer_vision/bin/python
#python3 -m venv computer_vision
#pip install -r requirements.txt

import logging
import sys

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(name)s [%(levelname)s] %(message)s",
)
from PySide6.QtWidgets import QApplication
from gui import ComputerVisionGUI

if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = ComputerVisionGUI(images_dir="Images")
    win.show()
    sys.exit(app.exec())
