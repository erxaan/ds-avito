"""чтение исходных таблиц и кодирование идентификаторов и текста"""

import sys

from compact import compact
from prepare import prepare

if __name__ == "__main__":
    compact(prepare(sys.argv[1]))
