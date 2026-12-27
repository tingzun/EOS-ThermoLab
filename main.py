"""EOS-ThermoLab 進入點：不加參數進入互動選單，加參數則為命令列模式。"""

import sys

from eos_thermolab.cli import main

if __name__ == "__main__":
    sys.exit(main())
